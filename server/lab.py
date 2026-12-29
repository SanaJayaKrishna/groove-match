"""
Pose-engine lab: compare engines on the same camera, live and on a recorded clip (the "Pose engines" UI page).

Live:   POST /lab {"action": "live", "camera": 0, "engines": ["mediapipe", "rtmw3d", "nlf", "yolo11"]}  | stop
        one thread per engine takes the camera's newest frame, so each runs at its own speed (they share the GPU);
        GET /lab/stream/<engine> (MJPEG, read-only ports) shows its skeleton, GET /lab/status its live numbers.
Clip:   POST /lab {"action": "record", "camera": 0, "seconds": 10}   keep the next 10 s of frames (data/lab/clips)
        POST /lab {"action": "bench", "clip": "<name>" | "last", "engines": [...]}   run every engine on every frame
        of the clip (a fresh tracker each), then GET /lab/status -> "bench" for the table and /lab/replay (MJPEG grid of
        all engines on the same frames, looping) or /lab/replay/<engine>.

Numbers (no ground truth needed):
    ms        inference time per frame (median and 95th percentile; the GPU is shared by the engines that run)
    found     share of frames with a person
    conf      mean confidence of the 12 body joints (each engine scales this differently; compare within an engine)
    jitter    frame-to-frame wobble of the body joints: median |p[t+1] - 2 p[t] + p[t-1]| in % of the torso length
    bones     how much the 3D limb lengths change over the clip (coefficient of variation, %); a person's bones do
              not change, so a high value means unstable depth or limbs that collapse when hidden
    agree     median distance of the body joints to the consensus (per-frame median of all engines), % of torso;
              an engine that guesses a hidden limb differently from the rest stands out
"""
import io
import json
import os
import threading
import time

import cv2
import numpy as np

import engines as eng_mod
from engines import common as C

COLORS = {"mediapipe": (255, 200, 0), "rtmw3d": (60, 220, 60), "nlf": (255, 80, 255), "vitpose": (0, 170, 255),
          "yolo11": (60, 60, 255), "yolo26": (0, 220, 220)}
MP_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
            (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (15, 19), (16, 20),
            (0, 7), (0, 8)]
LIMB_BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]


def _torso(img):
    sh = (img[C.L_SH] + img[C.R_SH]) / 2
    hp = (img[C.L_HIP] + img[C.R_HIP]) / 2
    return float(np.linalg.norm(sh - hp)) or 1e-6


def draw(bgr, pose, key, lines, width=640):
    """Annotated copy of a frame: the engine's own points (small), the 33-point body (thick) and a depth inset."""
    h, w = bgr.shape[:2]
    s = width / w
    out = cv2.resize(bgr, (width, round(h * s)), interpolation=cv2.INTER_AREA)
    H, W = out.shape[:2]
    col = COLORS.get(key, (255, 255, 255))
    if pose:
        nat = pose.get("native")
        if nat:
            for x, y, c in nat["kp"]:
                if c >= 0.3:
                    cv2.circle(out, (int(x * W), int(y * H)), 2, (230, 230, 230), -1, cv2.LINE_AA)
        img = pose["image"]
        pts = [(int(p[0] * W), int(p[1] * H), p[3]) for p in img]
        for a, b in MP_LINES:
            if pts[a][2] >= 0.3 and pts[b][2] >= 0.3:
                cv2.line(out, pts[a][:2], pts[b][:2], col, 3, cv2.LINE_AA)
        for i in C.BODY:
            if pts[i][2] >= 0.3:
                cv2.circle(out, pts[i][:2], 4, col, -1, cv2.LINE_AA)
                cv2.circle(out, pts[i][:2], 4, (20, 20, 20), 1, cv2.LINE_AA)
        wv = np.asarray(pose.get("world") or [], np.float32)
        if len(wv) == 33:                              # side view: depth (z) to the right, height up
            box = 120
            x0, y0 = W - box - 8, H - box - 8
            cv2.rectangle(out, (x0, y0), (x0 + box, y0 + box), (25, 25, 25), -1)
            cv2.putText(out, "side (depth)", (x0 + 4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
            sc = box / 2.2
            q = [(int(x0 + box / 2 + p[2] * sc), int(y0 + box / 2 + p[1] * sc)) for p in wv]
            for a, b in MP_LINES:
                cv2.line(out, q[a], q[b], col, 2, cv2.LINE_AA)
    else:
        cv2.putText(out, "no person", (10, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55 if i else 0.62, 1)[0] for i, t in enumerate(lines)]
    box_w = max((w for w, _ in sizes), default=0) + 14
    panel = out[0:8 + 21 * len(lines), 0:box_w]
    panel[:] = (panel * 0.35).astype(np.uint8)                 # dark backing so the text reads on any picture
    y = 20
    for i, t in enumerate(lines):
        cv2.putText(out, t, (7, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55 if i else 0.62, col if i == 0 else (235, 235, 235),
                    1, cv2.LINE_AA)
        y += 21
    return out


def _where():
    """file:line and function of the innermost frame of the exception being handled (for error messages)."""
    import traceback
    tb = traceback.extract_tb(__import__("sys").exc_info()[2])
    return f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno} {tb[-1].name}" if tb else "?"


class MPInstance:
    """A MediaPipe tracker of the lab's own (VIDEO mode keeps state, so it cannot share the camera's)."""

    def __init__(self, build, extract, cfg):
        self.lm, self.extract = build(cfg), extract
        self.ts = 0

    def infer(self, bgr, rgb, ts_ms, ctx):
        import mediapipe as mp
        self.ts = max(self.ts + 1, int(ts_ms))
        res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.ts)
        return self.extract(res)


def metrics(series, times=None):
    """series: list of poses-or-None (one engine over a clip or a live window) -> the numbers above."""
    n = len(series)
    found = [p for p in series if p]
    out = {"frames": n, "found": round(100.0 * len(found) / n, 1) if n else None}
    if not found:
        return out
    confs = [float(np.mean([p["image"][i][3] for i in C.BODY])) for p in found]
    out["conf"] = round(float(np.mean(confs)), 3)
    jit = []
    for a, b, c in zip(series, series[1:], series[2:]):
        if a and b and c:
            pa, pb, pc = (np.asarray([q["image"][i][:2] for i in C.BODY]) for q in (a, b, c))
            t = _torso(np.asarray([q[:2] for q in b["image"]]))
            jit.append(float(np.median(np.linalg.norm(pa - 2 * pb + pc, axis=1))) / t * 100)
    if jit:
        out["jitter"] = round(float(np.median(jit)), 2)
    lens = []
    for p in found:
        w = np.asarray(p.get("world") or [], np.float32)
        if len(w) == 33:
            lens.append([float(np.linalg.norm(w[a] - w[b])) for a, b in LIMB_BONES])
    if len(lens) >= 5:
        L = np.asarray(lens)
        out["bones"] = round(float(np.mean(L.std(0) / np.maximum(L.mean(0), 1e-6))) * 100, 1)
    return out


class Lab:
    def __init__(self, state, manager, build_landmarker, extract_poses, data_dir, log):
        self.state, self.manager, self.build, self.extract, self.log = state, manager, build_landmarker, extract_poses, log
        self.dir = os.path.join(data_dir, "lab")
        os.makedirs(os.path.join(self.dir, "clips"), exist_ok=True)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.live = None              # {"camera", "engines", "gen"}
        self.frames = {}              # engine -> (seq, jpeg)
        self.images = {}              # engine -> newest annotated image (for the live grid)
        self.grid_seq = 0
        self.live_stats = {}          # engine -> dict
        self.gen = 0
        self.recording = None         # {"camera", "until", "frames": [...]}
        self.clip = None              # name of the last recorded clip
        self.bench = None             # {"state", "progress", "results", "clip", ...}
        self.replay = {}              # engine -> [jpeg, ...] ; "grid" -> [jpeg, ...]
        self.replay_fps = 15.0

    # ------------------------------------------------------------ commands
    def command(self, body):
        a = body.get("action")
        if a == "live":
            cam = int(body.get("camera", 0))
            keys = [k for k in body.get("engines", []) if k in eng_mod.ORDER][:6]
            if not keys:
                raise ValueError("choose at least one engine")
            with self.lock:
                self.gen += 1
                self.live = {"camera": cam, "engines": keys, "gen": self.gen}
                self.live_stats = {k: {"state": "starting"} for k in keys}
                self.frames = {}
                self.images = {}
            for k in keys:
                threading.Thread(target=self._live_loop, args=(k, cam, self.gen), daemon=True, name=f"lab-{k}").start()
            return {"ok": True, "live": self.live}
        if a == "stop":
            with self.lock:
                self.gen += 1
                self.live = None
                self.cond.notify_all()
            return {"ok": True}
        if a == "record":
            cam = int(body.get("camera", 0))
            secs = max(2.0, min(30.0, float(body.get("seconds", 10))))
            slot = self.state.slot(cam, create=False)
            if slot is None or not slot.connected:
                raise ValueError(f"camera {cam + 1} is not connected")
            with self.lock:
                self.recording = {"camera": cam, "seconds": secs, "until": time.time() + secs, "frames": []}
            threading.Thread(target=self._record, args=(slot,), daemon=True, name="lab-record").start()
            return {"ok": True, "seconds": secs}
        if a == "bench":
            name = body.get("clip", "last")
            if name == "last":
                name = self.clip or (self.clips()[0]["name"] if self.clips() else None)
            if not name:
                raise ValueError("record a clip first")
            keys = [k for k in body.get("engines", eng_mod.ORDER) if k in eng_mod.ORDER]
            if self.bench and self.bench.get("state") == "running":
                raise ValueError("a benchmark is already running")
            self.bench = {"state": "running", "clip": name, "engines": keys, "progress": 0.0, "results": {},
                          "started": time.time()}
            threading.Thread(target=self._bench, args=(name, keys), daemon=True, name="lab-bench").start()
            return {"ok": True, "clip": name}
        raise ValueError("action must be live, stop, record or bench")

    def clips(self):
        d = os.path.join(self.dir, "clips")
        out = []
        for f in sorted(os.listdir(d), reverse=True):
            if f.endswith(".npz"):
                st = os.stat(os.path.join(d, f))
                out.append({"name": f[:-4], "mb": round(st.st_size / 1e6, 1), "time": st.st_mtime})
        return out

    def status(self):
        with self.lock:
            rec = None
            if self.recording:
                rec = {"camera": self.recording["camera"], "left_s": round(max(0, self.recording["until"] - time.time()), 1),
                       "frames": len(self.recording["frames"])}
            return {"live": self.live, "live_stats": self.live_stats, "recording": rec, "clip": self.clip,
                    "clips": self.clips()[:10], "bench": self.bench, "engines": self.manager.status(),
                    "replay": sorted(k for k in self.replay)}

    # ------------------------------------------------------------ live comparison
    def _engine(self, key):
        if key == "mediapipe":
            cfg = dict(self.state.config.get())
            return MPInstance(self.build, self.extract, cfg)
        return self.manager.wait(key, timeout=600)

    def _live_loop(self, key, cam, gen):
        try:
            with self.lock:
                self.live_stats[key] = {"state": "loading"}
            eng = self._engine(key)
        except Exception as e:
            with self.lock:
                self.live_stats[key] = {"state": f"error: {e}"}
            return
        ctx, seen, window = {}, 0, []
        t_ms = []
        while True:
            with self.lock:
                if self.gen != gen:
                    return
            slot = self.state.slot(cam, create=False)
            if slot is None:
                time.sleep(0.5)
                continue
            with slot.lock:
                slot.new_frame.wait_for(lambda: slot.frame_seq != seen, timeout=1.0)
                if slot.frame_seq == seen:
                    continue
                seen = slot.frame_seq
                jpeg, header, _ = slot.frame
            bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            try:
                poses = eng.infer(bgr, rgb, time.monotonic() * 1000, ctx)
            except Exception as e:
                where = _where()
                self.log(f"lab {key}: {type(e).__name__}: {e} ({where})")
                with self.lock:
                    self.live_stats[key] = {"state": f"error: {type(e).__name__}: {str(e)[:160]} at {where}"}
                time.sleep(1.0)
                continue
            ms = (time.perf_counter() - t0) * 1000
            now = time.time()
            t_ms.append(ms)
            window.append((now, poses[0] if poses else None))
            window = [x for x in window if now - x[0] < 4.0]
            t_ms = t_ms[-60:]
            m = metrics([p for _, p in window])
            m.update(state="running", ms=round(float(np.median(t_ms)), 1),
                     fps=round(len(window) / max(0.5, now - window[0][0]), 1) if len(window) > 1 else None,
                     age_ms=round((now - header["capture_time"]) * 1000))
            lines = [f"{eng_mod.INFO[key]['label']}", f"{m['ms']:.0f} ms  {m.get('fps') or 0:.0f} fps  "
                     f"jitter {m.get('jitter', 0):.1f}%"]
            out = draw(bgr, poses[0] if poses else None, key, lines)
            ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.lock:
                if self.gen != gen:
                    return
                seq = self.frames.get(key, (0, None))[0] + 1
                self.frames[key] = (seq, enc.tobytes())
                self.images[key] = out
                self.grid_seq += 1
                self.live_stats[key] = m
                self.cond.notify_all()

    def next_grid(self, seen, timeout=2.0):
        """All live engines tiled into one picture (one MJPEG connection instead of one per engine)."""
        with self.lock:
            self.cond.wait_for(lambda: self.grid_seq != seen, timeout=timeout)
            seq = self.grid_seq
            keys = list((self.live or {}).get("engines", []))
            tiles = [self.images.get(k) for k in keys]
        if seq == seen or not keys:
            return seq, None
        th, tw = next((t.shape[:2] for t in tiles if t is not None), (360, 640))
        cols = 3 if len(keys) > 4 else 2 if len(keys) > 1 else 1
        rows = (len(keys) + cols - 1) // cols
        canvas = np.full((rows * th, cols * tw, 3), 18, np.uint8)
        for i, (k, im) in enumerate(zip(keys, tiles)):
            y, x = (i // cols) * th, (i % cols) * tw
            if im is None:
                cv2.putText(canvas, f"{eng_mod.INFO[k]['label']}: loading...", (x + 12, y + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
            else:
                canvas[y:y + min(th, im.shape[0]), x:x + min(tw, im.shape[1])] = im[:th, :tw]
        return seq, cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()

    def next_frame(self, key, seen, timeout=2.0):
        with self.lock:
            self.cond.wait_for(lambda: self.frames.get(key, (0, None))[0] != seen, timeout=timeout)
            return self.frames.get(key, (0, None))

    # ------------------------------------------------------------ recording and benchmark
    def _record(self, slot):
        rec, seen = self.recording, 0
        while time.time() < rec["until"]:
            with slot.lock:
                slot.new_frame.wait_for(lambda: slot.frame_seq != seen, timeout=1.0)
                if slot.frame_seq == seen:
                    continue
                seen = slot.frame_seq
                jpeg, header, _ = slot.frame
            rec["frames"].append((header["capture_time"], jpeg))
        name = time.strftime("clip_%Y%m%d_%H%M%S") + f"_cam{rec['camera'] + 1}"
        t = np.array([f[0] for f in rec["frames"]], np.float64)
        blob = np.empty(len(rec["frames"]), dtype=object)     # one array per frame (equal sizes must not stack)
        for i, f in enumerate(rec["frames"]):
            blob[i] = np.frombuffer(f[1], np.uint8)
        np.savez(os.path.join(self.dir, "clips", name + ".npz"), t=t, jpeg=blob)
        with self.lock:
            self.clip = name
            self.recording = None
        self.log(f"lab: recorded {len(t)} frames to {name}")

    def _load_clip(self, name):
        z = np.load(os.path.join(self.dir, "clips", name + ".npz"), allow_pickle=True)
        return z["t"], [bytes(b) for b in z["jpeg"]]

    def _bench(self, name, keys):
        try:
            times, jpegs = self._load_clip(name)
            frames = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in jpegs]
            n = len(frames)
            dt = float(np.median(np.diff(times))) if n > 1 else 1 / 30
            self.replay_fps = max(5.0, min(30.0, 1.0 / max(dt, 1e-3)))
            series, timing = {}, {}
            for ki, key in enumerate(keys):
                self.bench["current"] = key
                try:
                    eng = self._engine(key)
                except Exception as e:
                    self.bench["results"][key] = {"error": str(e)[:300]}
                    continue
                ctx, out, ms, failed, first_err = {}, [], [], 0, None
                for fi, (bgr, t) in enumerate(zip(frames, times)):
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    t0 = time.perf_counter()
                    try:
                        poses = eng.infer(bgr, rgb, t * 1000, ctx)
                    except Exception as e:                  # one bad frame must not end the benchmark
                        failed += 1
                        if first_err is None:
                            first_err = f"{type(e).__name__}: {str(e)[:160]} at {_where()}"
                            self.log(f"lab bench {key} frame {fi}: {first_err}")
                        poses = []
                    ms.append((time.perf_counter() - t0) * 1000)
                    out.append(poses[0] if poses else None)
                    self.bench["progress"] = round((ki + (fi + 1) / n) / len(keys), 3)
                series[key], timing[key] = out, ms
                m = metrics(out)
                m.update(ms=round(float(np.median(ms[3:] or ms)), 1), ms95=round(float(np.percentile(ms[3:] or ms, 95)), 1))
                if failed:
                    m.update(failed=failed, error=first_err)
                self.bench["results"][key] = m
            # agreement with the consensus (per-frame median of the engines that found the person)
            for key in series:
                d = []
                for fi in range(n):
                    pts = [np.asarray([series[k][fi]["image"][i][:2] for i in C.BODY]) for k in series if series[k][fi]]
                    mine = series[key][fi]
                    if mine and len(pts) >= 3:
                        cons = np.median(np.stack(pts), 0)
                        t = _torso(np.asarray([q[:2] for q in mine["image"]]))
                        d.append(float(np.median(np.linalg.norm(np.asarray([mine["image"][i][:2] for i in C.BODY]) - cons, axis=1))) / t * 100)
                if d:
                    self.bench["results"][key]["agree"] = round(float(np.median(d)), 1)
            # replay: each engine's frames, and a grid of all of them
            replay = {}
            for key in series:
                r = self.bench["results"][key]
                frames_k = []
                for fi in range(n):
                    lines = [eng_mod.INFO[key]["label"], f"{timing[key][fi]:.0f} ms   frame {fi + 1}/{n}"]
                    im = draw(frames[fi], series[key][fi], key, lines, width=480)
                    frames_k.append(im)
                replay[key] = frames_k
                del r
            grid = []
            ks = list(replay)
            cols = 3 if len(ks) > 4 else 2 if len(ks) > 1 else 1
            rows = (len(ks) + cols - 1) // cols
            for fi in range(n):
                tiles = [replay[k][fi] for k in ks]
                th, tw = tiles[0].shape[:2]
                canvas = np.zeros((rows * th, cols * tw, 3), np.uint8)
                for i, im in enumerate(tiles):
                    canvas[(i // cols) * th:(i // cols) * th + th, (i % cols) * tw:(i % cols) * tw + tw] = im[:th, :tw]
                grid.append(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes())
            enc = {k: [cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes() for im in v]
                   for k, v in replay.items()}
            enc["grid"] = grid
            self.replay = enc
            self.bench.update(state="done", progress=1.0, frames=n, finished=time.time(), current=None)
            with open(os.path.join(self.dir, f"bench_{name}.json"), "w") as f:
                json.dump(self.bench, f, indent=1)
            self.log(f"lab: benchmark of {name} done: " + ", ".join(
                f"{k} {v.get('ms')} ms" for k, v in self.bench["results"].items()))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.bench.update(state=f"error: {type(e).__name__}: {e}")

    def replay_frames(self, key):
        return self.replay.get(key) or []


del io
