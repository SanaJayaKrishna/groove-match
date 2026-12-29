"""
End-to-end test of the multi-camera 3D path through a real pose server (inside the groove-match container, on test
ports, with a temporary data folder; the live server and its calibrations are not touched):

    python tests/rig_test.py

1. lens calibration: rendered ChArUco views streamed as a camera (tests/fake_client.py) -> lens job -> solve, save
2. room calibration: a synthetic person (tests/synth.py) injected as 3 cameras through the test hook at 30 Hz
   -> record, solve (scale from a camera distance), save
3. live 3D: a new sequence, cameras deliberately 0 / 11 / 23 ms apart -> /events3d checked against the truth
4. a 3D take, the read-only endpoints, and the "3D setup" page with Streamlit's AppTest
Prints a JSON summary; exit code 0 only if every check passed.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "server"))
import fake_client  # noqa: E402
import multiview as mv  # noqa: E402
import synth  # noqa: E402

INGEST, API, STREAM = 9980, 8631, 8633
BASE = f"http://127.0.0.1:{API}"
VIDEO = f"http://127.0.0.1:{STREAM}"
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def get(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), ""


def post(path, obj, base=BASE):
    req = urllib.request.Request(base + path, data=json.dumps(obj).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"raw": body[:200]}


def status():
    return json.loads(get(BASE + "/rig/status")[1])


def wait_for(pred, timeout, step=0.25):
    t_end = time.time() + timeout
    while time.time() < t_end:
        st = status()
        if pred(st):
            return st
        time.sleep(step)
    return status()


class Injector:
    """Posts synthetic pose results for several cameras through the server's test hook (keep-alive HTTP)."""

    def __init__(self):
        import http.client
        self.conn = http.client.HTTPConnection("127.0.0.1", API, timeout=5)

    def send(self, index, serial, lm, capture_time):
        body = json.dumps({"camera": index, "serial": serial, "capture_time": capture_time, "width": 640,
                           "height": 480, "image": None if lm is None else np.round(lm, 5).tolist()})
        self.conn.request("POST", "/debug/result", body, {"Content-Type": "application/json"})
        r = self.conn.getresponse()
        r.read()
        return r.status


def play(cams, seconds, seed, offsets_ms=(0, 0, 0), fps=30.0, on_frame=None):
    """Real-time playback of a synthetic person seen by the cameras. Returns {capture time of cam 0: truth}."""
    inj = Injector()
    rng = np.random.default_rng(seed)
    t0 = time.time()
    truth = {}
    for k in range(int(seconds * fps)):
        due = t0 + k / fps
        delay = due - time.time()
        if delay > 0:
            time.sleep(delay)
        now = time.time()
        for i, cam in enumerate(cams):
            tc = now + offsets_ms[i] / 1000
            X = synth.pose_at(tc - t0, seed=seed)
            lm, _ = synth.observe(cam, X, rng)
            inj.send(i, cam.serial, lm, tc)
            truth[round(tc, 4)] = X
        if on_frame:
            on_frame(k)
    return t0, truth


def main():
    data = tempfile.mkdtemp(prefix="rigtest_")
    server = subprocess.Popen([sys.executable, os.path.join(ROOT, "server", "pose_server.py"),
                               "--ingest-port", str(INGEST), "--api-port", str(API), "--stream-port", str(STREAM),
                               "--data-dir", data, "--test-hooks", "--model", "lite"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log_lines = []
    threading.Thread(target=lambda: [log_lines.append(l.rstrip()) for l in server.stdout], daemon=True).start()
    summary = {}
    try:
        for _ in range(60):
            try:
                status()
                break
            except OSError:
                time.sleep(0.25)
        st = status()
        check("rig status served, nothing calibrated yet", st["calibrated"] is False and st["lenses"] == {})

        # ---------------- 1. lens calibration through a streamed camera
        L = synth.lens()
        rng = np.random.default_rng(21)
        frames = []
        import cv2
        for R, t in synth.board_poses(70, rng, L):
            frames.append(cv2.cvtColor(synth.render_board(L, R, t, rng), cv2.COLOR_GRAY2BGR))
        args = SimpleNamespace(server="127.0.0.1", port=INGEST, fps=8, quality=92, usb2=[], no_block_id=False)
        halt, stats = threading.Event(), {}
        th = threading.Thread(target=fake_client.stream_camera, args=(3, frames, args, stats, halt), daemon=True)
        th.start()
        time.sleep(2.0)
        code, res = post("/rig/lens", {"action": "start", "camera": 3})
        check("lens capture starts on a streaming camera", code == 200 and res["lens_job"]["state"] == "capturing",
              str(res.get("error", ""))[:120])
        code, head, ctype = get(VIDEO + "/rig/lens.jpg")
        st = wait_for(lambda s: (s["lens_job"] or {}).get("views", 0) >= 25, 25)
        job = st["lens_job"] or {}
        check("lens capture keeps varied board views", job.get("views", 0) >= 25,
              f"{job.get('views')} views, coverage {job.get('coverage')}, last: {job.get('message')}")
        halt.set()
        code, res = post("/rig/lens", {"action": "solve"})
        st = wait_for(lambda s: (s["lens_job"] or {}).get("state") in ("solved", "failed"), 30)
        rep = (st["lens_job"] or {}).get("report") or {}
        check("lens solved from the streamed views", st["lens_job"]["state"] == "solved" and rep.get("rms_px", 9) < 0.6
              and abs(rep.get("fx", 0) - 290) < 6,
              f"{st['lens_job']['message']}; fx {rep.get('fx')} (true 290), FOV {rep.get('hfov_deg')}")
        code, res = post("/rig/lens", {"action": "save"})
        check("lens saved for the camera's serial", code == 200 and "FAKE0004" in res["lenses"]
              and os.path.exists(os.path.join(data, "lens", "FAKE0004.json")))
        code, mj, ctype = get(VIDEO + "/rig/lens.jpg")
        check("lens view image served on the read-only port", code == 200 and mj[:2] == b"\xff\xd8")
        post("/rig/lens", {"action": "discard"})

        # ---------------- 2. room calibration from an injected walk (lens copied from FAKE0004, like identical lenses)
        cams = synth.rig(3)
        copied = [post("/rig/lens", {"action": "copy", "from": "FAKE0004", "to": c.serial})[0] for c in cams]
        check("lens copied to cameras with the same lens", copied == [200] * 3 and all(
            os.path.exists(os.path.join(data, "lens", f"{c.serial}.json")) for c in cams))
        play(cams, 0.3, seed=1)                              # the cameras appear with their serials
        code, res = post("/rig/room", {"action": "record", "cameras": [0, 1, 2], "seconds": 14})
        check("room recording starts", code == 200 and res["room_job"]["state"] == "recording",
              str(res.get("error", ""))[:160])
        play(cams, 14.6, seed=0)
        st = wait_for(lambda s: s["room_job"]["state"] == "recorded", 5)
        rj = st["room_job"]
        check("room walk recorded (moments seen by 2+ cameras)", rj["state"] == "recorded" and rj["samples"] > 300
              and rj.get("file") and os.path.exists(rj["file"]), f"{rj['samples']} moments, {rj['message']}")
        d01 = float(np.linalg.norm(cams[0].centre - cams[1].centre))
        code, res = post("/rig/room", {"action": "solve", "height_cm": 175,
                                       "cam_distance": {"a": 0, "b": 1, "cm": round(d01 * 100, 1)}})
        st = wait_for(lambda s: s["room_job"]["state"] in ("solved", "failed"), 120, step=0.5)
        rj = st["room_job"]
        rep = rj.get("report") or {}
        ok = rj["state"] == "solved"
        detail = rj["message"]
        if ok:
            # frame-free comparison: distances between cameras and camera heights above the floor
            pos = {k: np.array(v["position_m"]) for k, v in rep["cameras"].items()}
            dist_err = [abs(np.linalg.norm(pos[a.serial] - pos[b.serial]) - np.linalg.norm(a.centre - b.centre))
                        for a, b in ((cams[0], cams[1]), (cams[0], cams[2]), (cams[1], cams[2]))]
            h_err = [abs(pos[c.serial][1] - c.centre[1]) for c in cams]
            detail = (f"camera distances off by {[round(e * 100, 1) for e in dist_err]} cm, heights off by "
                      f"{[round(e * 100, 1) for e in h_err]} cm, RMS {rep['rms_px']} px, bones ±{rep['bone_spread_cm']} "
                      f"cm, height {rep.get('est_height_cm')} cm")
            # the lens is a copy of another calibration (0.8 % focal error) and the walk is short (14 s): the
            # floor tilts about a degree, which moves the heights of cameras 3 m out by a few cm
            ok = max(dist_err) < 0.03 and max(h_err) < 0.10
        check("room calibration solved: camera layout matches the truth", ok, detail)
        code, pv, _ = get(VIDEO + "/rig/preview")
        pvj = json.loads(pv) if code == 200 else {}
        check("solved calibration previewed (cameras and skeletons)", code == 200 and len(pvj.get("cameras", [])) == 3
              and len(pvj.get("skeletons", [])) >= 3)
        code, res = post("/rig/room", {"action": "save"})
        check("room calibration saved and in use", code == 200 and res["calibrated"]
              and os.path.exists(os.path.join(data, "room", "active.json")))
        code, body, _ = get(VIDEO + "/rig")
        pub = json.loads(body)
        check("calibration for viewers on the read-only port", pub.get("calibrated") and len(pub["cameras"]) == 3
              and all(len(c["K"]) == 3 for c in pub["cameras"]))

        # ---------------- 3. live 3D with unsynchronised cameras
        events, stop = [], threading.Event()

        def listen():
            with urllib.request.urlopen(VIDEO + "/events3d", timeout=10) as r:
                buf = b""
                while not stop.is_set():
                    buf += r.read1(65536)
                    while b"\n\n" in buf:
                        chunk, buf = buf.split(b"\n\n", 1)
                        if chunk.startswith(b"data: "):
                            events.append(json.loads(chunk[6:]))
        lt = threading.Thread(target=listen, daemon=True)
        lt.start()
        time.sleep(0.3)
        t0, truth = play(cams, 6.0, seed=5, offsets_ms=(0, 11, 23))
        time.sleep(0.5)
        stop.set()
        got = [e for e in events if e.get("person") and e["t"] >= t0 + 0.5]
        # truth at each result's time; align the found world to the true one once (rotation + translation)
        Xe, Xt = [], []
        for e in got:
            Xe.append(np.array([j[:3] for j in e["joints"]]))
            Xt.append(synth.pose_at(e["t"] - t0, seed=5))
        rate = len(got) / 5.5
        if got:
            Xe, Xt = np.array(Xe), np.array(Xt)
            body = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
            A, B = Xe[:, body].reshape(-1, 3), Xt[:, body].reshape(-1, 3)
            ma, mb = A.mean(0), B.mean(0)
            U, _, Vt = np.linalg.svd((B - mb).T @ (A - ma))
            S = np.eye(3)
            S[2, 2] = np.sign(np.linalg.det(U @ Vt))
            R = U @ S @ Vt
            err = np.linalg.norm((A - ma) @ R.T + mb - B, axis=1) * 100
            lat = [e["lat_ms"] for e in got]
            check("live 3D events at the camera rate", rate >= 25, f"{rate:.1f} poses/s, latency median "
                  f"{np.median(lat):.0f} ms")
            check("live 3D matches the truth with unsynchronised cameras (0/11/23 ms)",
                  np.median(err) < 6 and np.percentile(err, 95) < 18,
                  f"joint error median {np.median(err):.1f} cm, 95% {np.percentile(err, 95):.1f} cm over {len(got)} poses")
            up = R @ np.array([0, 1, 0])
            check("found world is upright (y up, floor at 0)", up[1] > 0.995 and abs(mb[1] - (R @ ma)[1]) < 0.05,
                  f"y axis tilt {math.degrees(math.acos(min(1, up[1]))):.2f} deg")
        else:
            check("live 3D events at the camera rate", False, "no 3D events")
        st = status()
        check("rig status shows live 3D numbers", st["live3d"] and st["live3d"]["rms_px"] is not None
              and st["spread_ms"] is not None, f"{st['live3d']}, spread {st['spread_ms']} ms")

        # ---------------- 4. take, read-only port, UI page
        code, res = post("/rig/take", {"action": "start", "name": "smoke"})
        play(cams, 1.5, seed=6)
        code, res = post("/rig/take", {"action": "stop"})
        tk = res.get("take") or {}
        path = os.path.join(data, "takes", tk.get("file", "?"))
        lines = open(path).read().splitlines() if os.path.exists(path) else []
        check("3D take recorded to a JSON-lines file", len(lines) > 30 and json.loads(lines[0])["type"] == "header"
              and len(json.loads(lines[1])["joints"]) == 33, f"{len(lines)} lines in {tk.get('file')}")
        code, png, ctype = get(VIDEO + "/rig/board.png")
        code2, png2, _ = get(VIDEO + "/rig/board.png?page=screen")
        check("lens pattern served (A4 and screen)", code == 200 and png[:4] == b"\x89PNG" and code2 == 200
              and len(png) > len(png2))
        code, _ = post("/rig/room", {"action": "clear"}, base=VIDEO)
        code_hook, _ = post("/debug/result", {"camera": 0}, base=VIDEO)
        check("read-only port refuses commands", code == 405 and code_hook == 405)
        code, body, ctype = get(VIDEO + "/static/rig/view3d.html")
        check("3D viewer page served", code == 200 and b"view3d.js" in body)

        from streamlit.testing.v1 import AppTest
        os.environ["POSE_API"] = BASE
        os.environ["STREAM_PORT"] = str(STREAM)
        at = AppTest.from_file(os.path.join(ROOT, "app", "rig3d.py"), default_timeout=30)
        at.run()
        frames_ = [str(getattr(e, "proto", "")) for e in at.get("iframe")]
        check("3D setup page runs and embeds the live 3D view", not at.exception
              and any("view3d" in f for f in frames_),
              "; ".join(str(e.value) for e in at.exception)[:300] if at.exception else f"{len(frames_)} iframe(s)")
        at2 = AppTest.from_file(os.path.join(ROOT, "app", "avatar.py"), default_timeout=30)
        at2.session_state["av_source"] = "3D (all cameras)"
        at2.run()
        proto = " ".join(str(getattr(e, "proto", "")) for e in at2.get("iframe"))
        check("Avatar page offers the 3D source and passes it to the view", not at2.exception and '\\"source\\": \\"3d\\"' in proto
              or (not at2.exception and '"source": "3d"' in proto),
              "; ".join(str(e.value) for e in at2.exception)[:300] if at2.exception else "")
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(data, ignore_errors=True)
    summary["server_log_tail"] = [l for l in log_lines if "rig" in l or "error" in l.lower()][-15:]
    summary["passed"] = sum(c["ok"] for c in checks)
    summary["total"] = len(checks)
    print(json.dumps(summary, indent=1))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
