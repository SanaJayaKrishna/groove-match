"""
Multi-camera rig of the pose server: lens and room calibration jobs, time alignment of the cameras' poses, and
live 3D triangulation (the geometry is in server/multiview.py).

Data (under --data-dir, default <repo>/data, not in git):
    lens/<serial>.json        lens of one camera (stays valid until its focus or zoom is touched)
    room/active.json          the room calibration in use; room/room_<time>.json older ones
    room/rec_<time>.npz       raw 2D landmarks of each calibration walk (to solve again later)
    takes/<time>_<name>.jsonl recorded 3D poses, one JSON line per moment

Time alignment: every camera's pose results carry the capture time (server clock). For each new moment the rig
takes the newest time that all cameras have reached and interpolates each camera's landmarks to it (cameras
started with the client's software trigger are within about 2 ms of each other anyway).
"""
import collections
import glob
import json
import os
import threading
import time

import cv2
import numpy as np

import multiview as mv

LIVE_S = 0.6          # a camera whose newest pose is older than this is left out
MAX_GAP_S = 0.1       # interpolate between two poses of one camera at most this far apart
NEAREST_S = 0.025     # otherwise use the nearest pose if it is this close to the target time
PREV_S = 0.3          # the previous 3D pose helps with left/right if it is this recent
HISTORY = 12          # pose results kept per camera
ROOM_MIN_SAMPLES = 150


class Entry:
    __slots__ = ("t", "lm", "w", "h", "serial", "seq")

    def __init__(self, t, lm, w, h, serial, seq):
        self.t, self.lm, self.w, self.h, self.serial, self.seq = t, lm, w, h, serial, seq


def _now_tag():
    return time.strftime("%Y%m%d_%H%M%S")


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class Rig:
    def __init__(self, state, data_dir, log):
        self.state, self.data_dir, self.log = state, data_dir, log
        self.lock = threading.Lock()
        self.new_pose = threading.Condition(self.lock)
        self.new_3d = threading.Condition()
        self.hist = {}
        self.n_new = 0
        self.lenses = self._load_lenses()
        self.room = self._load_room()
        self.result3d = None
        self.seq3d = 0
        self.last_t = 0.0
        self.prev = None
        self.done_times = collections.deque(maxlen=120)
        self.spreads = collections.deque(maxlen=120)
        self.lens_job = None
        self.room_job = None
        self.take = None
        self.error = ""
        threading.Thread(target=self._loop, daemon=True, name="rig").start()

    # ------------------------------------------------------------ storage
    def _load_lenses(self):
        out = {}
        for p in glob.glob(os.path.join(self.data_dir, "lens", "*.json")):
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
                out[str(d.get("serial") or os.path.splitext(os.path.basename(p))[0])] = mv.Lens.from_dict(d)
            except (OSError, ValueError, KeyError) as e:
                self.log(f"rig: cannot read {p}: {e}")
        return out

    def _load_room(self):
        p = os.path.join(self.data_dir, "room", "active.json")
        if not os.path.exists(p):
            return None
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            return self._room_from_dict(d)
        except (OSError, ValueError, KeyError) as e:
            self.log(f"rig: cannot read {p}: {e}")
            return None

    @staticmethod
    def _room_from_dict(d):
        cams = {k: mv.Camera.from_dict(v) for k, v in d["cameras"].items()}
        return {"cameras": cams, "order": d.get("order") or list(cams), "report": d.get("report", {}),
                "created": d.get("created", ""), "inputs": d.get("inputs", {})}

    @staticmethod
    def _room_to_dict(room):
        return {"version": 1, "created": room["created"], "order": room["order"], "inputs": room["inputs"],
                "cameras": {k: c.to_dict() for k, c in room["cameras"].items()}, "report": room["report"]}

    def save_lens(self, serial, lens):
        d = lens.to_dict()
        d["serial"] = serial
        _write_json(os.path.join(self.data_dir, "lens", f"{serial}.json"), d)
        self.lenses[serial] = lens

    def delete_lens(self, serial):
        p = os.path.join(self.data_dir, "lens", f"{serial}.json")
        if os.path.exists(p):
            os.replace(p, p + f".removed_{_now_tag()}")
        self.lenses.pop(serial, None)

    def set_room(self, room):
        d = self._room_to_dict(room)
        _write_json(os.path.join(self.data_dir, "room", f"room_{_now_tag()}.json"), d)
        _write_json(os.path.join(self.data_dir, "room", "active.json"), d)
        self.room = room
        self.prev = None

    def clear_room(self):
        p = os.path.join(self.data_dir, "room", "active.json")
        if os.path.exists(p):
            os.replace(p, p + f".removed_{_now_tag()}")
        self.room = None

    # ------------------------------------------------------------ input: every camera's pose results
    def on_result(self, slot, result):
        poses = result.get("poses") or []
        lm = np.asarray(poses[0]["image"], float) if poses and len(poses[0].get("image", [])) == 33 else None
        e = Entry(float(result["capture_time"]), lm, int(result["width"]), int(result["height"]),
                  str(slot.serial), int(result.get("seq", 0)))
        with self.new_pose:
            d = self.hist.get(slot.index)
            if d is None:
                d = self.hist[slot.index] = collections.deque(maxlen=HISTORY)
            if d and e.t <= d[-1].t:                # out of order (a restarted client): start again
                d.clear()
            d.append(e)
            self.n_new += 1
            self.new_pose.notify_all()

    def _loop(self):
        seen = 0
        while True:
            with self.new_pose:
                self.new_pose.wait_for(lambda: self.n_new != seen, timeout=1.0)
                if self.n_new == seen:
                    continue
                seen = self.n_new
                snap = {i: list(d) for i, d in self.hist.items()}
            try:
                self._fuse(snap)
                self.error = ""
            except Exception as e:                  # keep running; show the error in the status
                self.error = f"{type(e).__name__}: {str(e)[:200]}"
                self.log(f"rig: {self.error}")
                time.sleep(0.2)

    @staticmethod
    def _at(entries, t):
        """A camera's landmarks at time t: interpolated between its two nearest poses, or the nearest one."""
        before = after = None
        for e in entries:
            if e.t <= t:
                before = e
            elif after is None:
                after = e
        if before is not None and abs(before.t - t) < 1e-4:
            return before, before.lm, 0.0
        if (before is not None and after is not None and after.t - before.t <= MAX_GAP_S
                and before.lm is not None and after.lm is not None and Rig._same_labels(before.lm, after.lm)):
            a = (t - before.t) / (after.t - before.t)
            lm = before.lm * (1 - a) + after.lm * a
            lm[:, 3] = np.minimum(before.lm[:, 3], after.lm[:, 3])
            return after, lm, 0.0
        near = min((e for e in (before, after) if e is not None), key=lambda e: abs(e.t - t), default=None)
        if near is not None and abs(near.t - t) <= NEAREST_S:
            return near, near.lm, near.t - t
        return None, None, None

    @staticmethod
    def _same_labels(a, b):
        """False if one of two consecutive frames has left and right the other way round (do not blend them)."""
        L, R = [11, 12, 23, 24, 13, 14, 25, 26], [12, 11, 24, 23, 14, 13, 26, 25]
        same = np.abs(a[L, :2] - b[L, :2]).sum()
        swapped = np.abs(a[L, :2] - b[R, :2]).sum()
        return same <= swapped

    def _fuse(self, snap):
        now = time.time()
        room, job = self.room, self.room_job
        recording = job is not None and job.state == "recording"
        live = {i: es for i, es in snap.items() if es and now - es[-1].t < LIVE_S}
        use3d = [i for i in live if room is not None and live[i][-1].serial in room["cameras"]]
        userec = [i for i in live if recording and live[i][-1].serial in job.serials]
        wanted = sorted(set(use3d) | set(userec))
        if len(wanted) < 2:
            return
        t = min(live[i][-1].t for i in wanted)
        # one moment per camera frame: cameras not triggered together would otherwise give a moment per camera
        steps = [es[-1].t - es[-2].t for es in (live[i] for i in wanted) if len(es) >= 2]
        period = float(np.median(steps)) if steps else 0.0
        if t <= self.last_t + max(1e-6, 0.6 * min(period, 0.1)):
            return
        self.last_t = t
        got = {i: self._at(live[i], t) for i in wanted}
        near_t = [live[i][-1].t for i in wanted]
        self.spreads.append((max(near_t) - min(near_t)) * 1000)
        if recording:
            views = {got[i][0].serial: (got[i][1], got[i][0].w, got[i][0].h) for i in userec
                     if got[i][0] is not None and got[i][1] is not None}
            job.add(t, views)
        if use3d:
            views = {i: got[i] for i in use3d if got[i][0] is not None and got[i][1] is not None}
            self._triangulate(t, views, room, len(use3d))

    def _triangulate(self, t, views, room, n_cams):
        now = time.time()
        if len(views) < 2:
            res = {"seq": self.seq3d + 1, "t": t, "lat_ms": round((now - t) * 1000, 1), "person": False,
                   "cams": sorted(i + 1 for i in views), "n_cams": n_cams}
            self._publish(res)
            return
        idx = sorted(views)
        cams = [room["cameras"][views[i][0].serial] for i in idx]
        xs, ws, ss, vs = [], [], [], []
        for i, cam in zip(idx, cams):
            e, lm, _ = views[i]
            xn, w, s = mv.landmarks_to_obs(lm, cam.lens, e.w, e.h)
            xs.append(xn), ws.append(w), ss.append(s), vs.append(np.clip(lm[:, 3], 0, 1))
        P = np.stack([c.P for c in cams])
        prev = self.prev[:2] if self.prev is not None and t - self.prev[2] < PREV_S else None
        fr = mv.solve_frame(P, np.stack(xs), np.stack(ws), np.stack(ss), vis=np.stack(vs), prev=prev)
        self.prev = (fr.X, fr.conf, t)
        res = {"seq": self.seq3d + 1, "t": t, "lat_ms": round((time.time() - t) * 1000, 1), "person": True,
               "cams": [i + 1 for i in idx], "n_cams": n_cams,
               "joints": [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4), round(float(c), 2)]
                          for p, c in zip(fr.X, fr.conf)],
               "views": [int(v) for v in fr.views], "rms_px": None if fr.rms is None else round(fr.rms, 2),
               "swaps": int(fr.swapped.sum())}
        self._publish(res)

    def _publish(self, res):
        with self.new_3d:
            self.seq3d = res["seq"]
            self.result3d = res
            self.done_times.append(time.time())
            self.new_3d.notify_all()
        take = self.take
        if take is not None and res.get("person"):
            take.write(res)

    # ------------------------------------------------------------ outputs
    def latest3d(self):
        with self.new_3d:
            return self.result3d

    def overlay(self, serial, w, h, capture_time):
        """The newest 3D pose projected into one camera's frame: (33, 2) normalised image coords and confidences."""
        room, res = self.room, self.result3d
        if room is None or res is None or not res.get("person") or serial not in room["cameras"]:
            return None
        if abs(res["t"] - capture_time) > 0.15:
            return None
        X = np.array([j[:3] for j in res["joints"]])
        conf = np.array([j[3] for j in res["joints"]])
        uv, front = room["cameras"][serial].at_size(w, h).project(X)
        return np.stack([(uv[:, 0] + 0.5) / w, (uv[:, 1] + 0.5) / h], -1), np.where(front, conf, 0)

    def public(self, size_of=None):
        """Calibration for viewers: camera poses and lenses, world conventions."""
        room = self.room
        if room is None:
            return {"calibrated": False}
        cams = []
        for k in room["order"]:
            c = room["cameras"].get(k)
            if c is None:
                continue
            cams.append({"serial": k, "index": c.index, "camera": c.index + 1, "R": c.R.round(6).tolist(),
                         "t": c.t.round(4).tolist(), "centre": c.centre.round(3).tolist(),
                         "K": c.lens.K.round(3).tolist(), "dist": c.lens.dist[:5].round(6).tolist(),
                         "width": c.lens.width, "height": c.lens.height})
        rep = room["report"]
        return {"calibrated": True, "created": room["created"], "cameras": cams,
                "world": "metres, y up, floor at y = 0, z towards the first camera",
                "rms_px": rep.get("rms_px"), "bone_spread_cm": rep.get("bone_spread_cm"),
                "est_height_cm": rep.get("est_height_cm"), "scale_from": rep.get("scale_from")}

    def status(self):
        now = time.time()
        with self.state._lock:
            slots = sorted(self.state.slots.values(), key=lambda s: s.index)
        room = self.room
        cams = []
        for s in slots:
            live = s.connected and s.last_frame_time and now - s.last_frame_time < 2.0
            cams.append({"index": s.index, "camera": s.index + 1, "serial": s.serial, "live": bool(live),
                         "fps": round(s.done.per_second()[0], 1),
                         "people": len((s.result or {}).get("poses", [])) if s.result else 0,
                         "sync": bool((s.client_info or {}).get("sync")),
                         "lens": s.serial in self.lenses, "in_room": bool(room and s.serial in room["cameras"])})
        res = self.result3d
        dt = [b - a for a, b in zip(list(self.done_times)[:-1], list(self.done_times)[1:])]
        live3d = None
        if res is not None:
            live3d = {"age_s": round(now - res["t"], 2), "person": res.get("person", False), "cams": res.get("cams"),
                      "fps": round(1 / np.mean(dt[-30:]), 1) if len(dt) >= 3 and np.mean(dt[-30:]) > 0 else None,
                      "lat_ms": res.get("lat_ms"), "rms_px": res.get("rms_px"),
                      "views_mean": round(float(np.mean(res["views"])), 2) if res.get("views") else None,
                      "joints_ok": int(sum(1 for j in res.get("joints", []) if j[3] >= 0.5))}
        lens = {k: {"rms_px": v.meta.get("rms_px"), "hfov_deg": v.meta.get("hfov_deg"), "views": v.meta.get("views"),
                    "model": v.meta.get("model"), "created": v.meta.get("created"), "size": [v.width, v.height]}
                for k, v in self.lenses.items()}
        return {"calibrated": room is not None,
                "room": None if room is None else {"created": room["created"], "order": room["order"],
                                                   "inputs": room["inputs"], "report": room["report"]},
                "lenses": lens, "cameras": cams, "live3d": live3d,
                "spread_ms": round(float(np.median(self.spreads)), 1) if self.spreads else None,
                "lens_job": self.lens_job.status() if self.lens_job else None,
                "room_job": self.room_job.status() if self.room_job else None,
                "take": self.take.status() if self.take else None, "error": self.error}

    # ------------------------------------------------------------ commands from the UI
    def lens_command(self, body):
        action = body.get("action")
        job = self.lens_job
        if action == "start":
            index = int(body["camera"])
            slot = self.state.slot(index, create=False)
            if slot is None or not slot.serial:
                raise ValueError(f"camera {index + 1} is not connected")
            if job:
                job.stop()
            self.lens_job = LensJob(self, slot)
        elif action == "stop":
            if job:
                job.stop()
        elif action == "solve":
            if not job:
                raise ValueError("no lens capture")
            job.solve()
        elif action == "save":
            if not job or job.lens is None:
                raise ValueError("nothing to save: solve first")
            self.save_lens(job.serial, job.lens)
            job.state = "saved"
            self.log(f"rig: lens of {job.serial} saved (RMS {job.report['rms_px']} px)")
        elif action == "discard":
            if job:
                job.stop()
            self.lens_job = None
        elif action == "copy":
            src, dst = str(body["from"]), str(body["to"])
            if src not in self.lenses:
                raise ValueError(f"no lens calibration for {src}")
            lens = mv.Lens.from_dict(self.lenses[src].to_dict())
            lens.meta["copied_from"] = src
            self.save_lens(dst, lens)
        elif action == "delete":
            self.delete_lens(str(body["serial"]))
        else:
            raise ValueError("action must be start, stop, solve, save, discard, copy or delete")
        return self.status()

    def room_command(self, body):
        action = body.get("action")
        job = self.room_job
        if action == "record":
            idx = [int(i) for i in body.get("cameras", [])]
            serials = []
            for i in idx:
                slot = self.state.slot(i, create=False)
                if slot is None or not slot.serial:
                    raise ValueError(f"camera {i + 1} is not connected")
                if slot.serial not in self.lenses:
                    raise ValueError(f"camera {i + 1} ({slot.serial}) has no lens calibration yet")
                serials.append(slot.serial)
            if len(serials) < 2:
                raise ValueError("choose at least two cameras")
            self.room_job = RoomJob(self, idx, serials, float(body.get("seconds", 40)))
        elif action == "stop":
            if job and job.state == "recording":
                job.finish()
        elif action == "solve":
            if not job or job.state not in ("recorded", "solved", "failed"):
                raise ValueError("record a walk first")
            h = body.get("height_cm")
            dist = body.get("cam_distance")      # {"a": index, "b": index, "cm": float}
            cd = None
            if dist and dist.get("cm"):
                sa = self.state.slot(int(dist["a"]), create=False)
                sb = self.state.slot(int(dist["b"]), create=False)
                if sa is None or sb is None:
                    raise ValueError("camera for the distance is not connected")
                cd = (sa.serial, sb.serial, float(dist["cm"]) / 100)
            job.solve(float(h) / 100 if h else None, cd)
        elif action == "save":
            if not job or job.result is None:
                raise ValueError("nothing to save: solve first")
            self.set_room(job.room())
            job.state = "saved"
            self.log("rig: room calibration saved and in use")
        elif action == "discard":
            self.room_job = None
        elif action == "clear":
            self.clear_room()
        else:
            raise ValueError("action must be record, stop, solve, save, discard or clear")
        return self.status()

    def take_command(self, body):
        action = body.get("action")
        if action == "start":
            if self.take:
                self.take.close()
            name = "".join(ch for ch in str(body.get("name", "take")) if ch.isalnum() or ch in "-_")[:40] or "take"
            self.take = Take(os.path.join(self.data_dir, "takes", f"{_now_tag()}_{name}.jsonl"), self.public())
        elif action == "stop":
            if self.take:
                self.take.close()
        else:
            raise ValueError("action must be start or stop")
        return self.status()


# ---------------------------------------------------------------- lens capture
class LensJob:
    """Watches one camera for the ChArUco board, keeps varied views, then solves the lens."""
    PERIOD = 0.15

    def __init__(self, rig, slot):
        self.rig, self.slot, self.serial, self.index = rig, slot, slot.serial, slot.index
        self.state, self.message = "capturing", "hold the board in front of the camera"
        self.detector = mv.BoardDetector()
        self.collector = None
        self.size = None
        self.lens, self.report = None, None
        self.last_corners = 0
        self.view_jpeg, self.view_seq = None, 0
        self.cond = threading.Condition()
        self.started = time.time()
        self._halt = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="lens").start()

    def stop(self):
        self._halt.set()
        if self.state == "capturing":
            self.state = "stopped"

    def _run(self):
        seen = -1
        while not self._halt.is_set() and self.state == "capturing":
            with self.slot.lock:
                jpeg, seq = self.slot.raw, self.slot.result_seq
            if jpeg is None or seq == seen:
                self._halt.wait(self.PERIOD)
                continue
            seen = seq
            gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            h, w = gray.shape
            if self.collector is None or self.size != (w, h):
                self.collector, self.size = mv.LensCollector(w, h), (w, h)
            pts, ids, n_markers = self.detector.detect(gray)
            kept, why = self.collector.offer(pts, ids)
            self.last_corners = 0 if ids is None else len(ids)
            self.message = why if pts is not None else ("markers seen but no corners: hold the board flatter or closer"
                                                        if n_markers else "board not found")
            self._draw(gray, pts, kept)
            if len(self.collector.views) >= mv.LensCollector.MAX_VIEWS:
                self.message = "enough views: press Solve"
            self._halt.wait(self.PERIOD)

    def _draw(self, gray, pts, kept):
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        h, w = gray.shape
        gw, gh = mv.LensCollector.GRID
        cover = self.collector.cover
        over = img.copy()
        for gy in range(gh):
            for gx in range(gw):
                if cover[gy, gx]:
                    x0, y0 = gx * w // gw, gy * h // gh
                    cv2.rectangle(over, (x0, y0), ((gx + 1) * w // gw, (gy + 1) * h // gh), (60, 180, 60), -1)
        img = cv2.addWeighted(over, 0.25, img, 0.75, 0)
        for gx in range(1, gw):
            cv2.line(img, (gx * w // gw, 0), (gx * w // gw, h), (90, 90, 90), 1)
        for gy in range(1, gh):
            cv2.line(img, (0, gy * h // gh), (w, gy * h // gh), (90, 90, 90), 1)
        if pts is not None:
            for p in pts:
                cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 255, 0) if kept else (0, 200, 255), -1, cv2.LINE_AA)
        n = len(self.collector.views)
        txt = f"views kept {n}   area covered {self.collector.coverage():.0%}"
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th, cv2.LINE_AA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.view_jpeg, self.view_seq = enc.tobytes(), self.view_seq + 1
                self.cond.notify_all()

    def solve(self):
        if self.collector is None or len(self.collector.views) < 8:
            raise ValueError("need at least 8 board views (better 25 or more)")
        self._halt.set()
        self.state, self.message = "solving", "solving the lens"

        def work():
            try:
                self.lens, self.report = mv.solve_lens(self.collector.views, *self.size, log=self.rig.log)
                self.state = "solved"
                self.message = f"RMS {self.report['rms_px']} px"
            except Exception as e:
                self.state, self.message = "failed", f"{type(e).__name__}: {e}"
        threading.Thread(target=work, daemon=True, name="lens-solve").start()

    def status(self):
        c = self.collector
        return {"camera": self.index + 1, "index": self.index, "serial": self.serial, "state": self.state,
                "message": self.message, "views": len(c.views) if c else 0,
                "coverage": round(c.coverage(), 2) if c else 0.0, "corners_now": self.last_corners,
                "size": self.size, "report": self.report, "elapsed_s": round(time.time() - self.started, 1)}


# ---------------------------------------------------------------- room calibration walk
class RoomJob:
    def __init__(self, rig, indices, serials, seconds):
        self.rig, self.indices, self.serials, self.seconds = rig, list(indices), list(serials), seconds
        self.state, self.message = "recording", "walk around the whole area"
        self.started = time.time()
        self.samples = []
        self.seen = collections.Counter()
        self.moments = 0
        self.result = None
        self.progress = 0.0
        self.file = None

    def add(self, t, views):
        if self.state != "recording":
            return
        self.moments += 1
        for k in views:
            self.seen[k] += 1
        if len(views) >= 2:
            self.samples.append(mv.RoomSample(t, views))
        if time.time() - self.started >= self.seconds:
            self.finish()

    def finish(self):
        self.state = "recorded"
        n = len(self.samples)
        self.message = (f"{n} moments with the person in two or more cameras"
                        + ("" if n >= ROOM_MIN_SAMPLES else " - too few: record again and stay where the cameras overlap"))
        try:
            self.file = self._save_raw()
        except Exception as e:
            self.rig.log(f"rig: could not save the raw walk: {e}")

    def _save_raw(self):
        S, C = len(self.samples), len(self.serials)
        lm = np.full((S, C, 33, 5), np.nan, np.float32)
        size = np.zeros((C, 2), np.int32)
        for i, smp in enumerate(self.samples):
            for c, k in enumerate(self.serials):
                v = smp.views.get(k)
                if v is not None:
                    lm[i, c] = v[0][:, :5]
                    size[c] = v[1], v[2]
        path = os.path.join(self.rig.data_dir, "room", f"rec_{_now_tag()}.npz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, t=np.array([s.t for s in self.samples]), lm=lm, size=size,
                            serials=np.array(self.serials))
        return path

    def solve(self, height_m, cam_distance):
        if len(self.samples) < ROOM_MIN_SAMPLES:
            raise ValueError(f"only {len(self.samples)} usable moments; record again (need {ROOM_MIN_SAMPLES}+)")
        lenses = {k: self.rig.lenses[k] for k in self.serials if k in self.rig.lenses}
        missing = [k for k in self.serials if k not in lenses]
        if missing:
            raise ValueError(f"no lens calibration for {', '.join(missing)}")
        self.state, self.message, self.progress = "solving", "starting", 0.0
        self.inputs = {"height_cm": None if not height_m else round(height_m * 100, 1),
                       "cam_distance": None if not cam_distance else
                       {"a": cam_distance[0], "b": cam_distance[1], "cm": round(cam_distance[2] * 100, 1)}}

        def progress(f, m):
            self.progress, self.message = f, m

        def work():
            try:
                self.result = mv.solve_room(self.samples, self.serials, lenses, height_m=height_m,
                                            cam_distance=cam_distance, ref_key=self.serials[0],
                                            log=self.rig.log, progress=progress)
                rep = self.result["report"]
                self.state = "solved"
                self.message = (f"reprojection {rep['rms_px']} px, bone lengths steady to ±{rep['bone_spread_cm']} cm")
            except Exception as e:
                self.state, self.message = "failed", f"{type(e).__name__}: {e}"
                self.rig.log(f"rig: room calibration failed: {self.message}")
        threading.Thread(target=work, daemon=True, name="room-solve").start()

    def room(self):
        return {"cameras": self.result["cameras"], "order": list(self.serials), "report": self.result["report"],
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "inputs": getattr(self, "inputs", {})}

    def preview(self, n=6):
        """Camera poses and a few skeletons of the solved (not yet saved) calibration, for the UI."""
        if self.result is None:
            return None
        X, conf = self.result["skeletons"], self.result["conf"]
        pick = np.linspace(0, len(X) - 1, min(n, len(X))).round().astype(int)
        return {"cameras": [{"serial": k, "centre": c.centre.round(3).tolist(), "R": c.R.round(5).tolist()}
                            for k, c in self.result["cameras"].items()],
                "skeletons": [[[round(float(v), 3) for v in p] + [round(float(cf), 2)] for p, cf in zip(X[i], conf[i])]
                              for i in pick],
                "hips": np.round(X[:, [23, 24]].mean(1)[:, [0, 2]][(conf[:, [23, 24]] > 0.5).all(1)][::3], 3).tolist()}

    def status(self):
        el = time.time() - self.started
        return {"state": self.state, "message": self.message, "cameras": [i + 1 for i in self.indices],
                "serials": self.serials, "seconds": self.seconds,
                "elapsed_s": round(min(el, self.seconds) if self.state == "recording" else el, 1),
                "samples": len(self.samples), "moments": self.moments,
                "seen": {k: self.seen.get(k, 0) for k in self.serials}, "progress": round(self.progress, 2),
                "report": self.result["report"] if self.result else None, "file": self.file}


# ---------------------------------------------------------------- recorded 3D takes
class Take:
    def __init__(self, path, calibration):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.frames, self.started = path, 0, time.time()
        self.f = open(path, "w", encoding="utf-8")
        self.f.write(json.dumps({"type": "header", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "joints": "MediaPipe pose 33: x, y, z (m), confidence", "calibration": calibration})
                     + "\n")
        self.lock = threading.Lock()
        self.open = True

    def write(self, res):
        with self.lock:
            if self.open:
                self.f.write(json.dumps({"t": res["t"], "joints": res["joints"]}, separators=(",", ":")) + "\n")
                self.frames += 1

    def close(self):
        with self.lock:
            if self.open:
                self.f.close()
                self.open = False

    def status(self):
        return {"file": os.path.basename(self.path), "frames": self.frames, "recording": self.open,
                "seconds": round(time.time() - self.started, 1)}
