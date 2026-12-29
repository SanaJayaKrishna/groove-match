"""
End-to-end smoke test, run inside the groove-match container (does not touch the live server's ports):

    python tests/smoke_test.py                       # uses /tmp/person.jpg, downloads it if missing

1. starts a pose server on test ports (frames 9970, API 8621, read-only video 8623)
2. streams a photo of a person as 4 cameras at 30 fps with tests/fake_client.py
3. checks /status, /landmarks, /frame, /stream, POST /config (model switch, bad input)
4. runs the Streamlit app once with Streamlit's AppTest against the test server
Prints a JSON summary; exit code 0 only if every check passed.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fake_client  # noqa: E402

IMAGE = "/tmp/person.jpg"
IMAGE_URL = "https://cdn.pixabay.com/photo/2019/03/12/20/39/girl-4051811_960_720.jpg"   # MediaPipe's sample photo
INGEST, API, STREAM = 9970, 8621, 8623
BASE = f"http://127.0.0.1:{API}"
VIDEO = f"http://127.0.0.1:{STREAM}"
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def get(path, timeout=3):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.status, r.read(), r.headers.get("Content-Type", "")


def getv(path, timeout=5):
    with urllib.request.urlopen(VIDEO + path, timeout=timeout) as r:
        return r.status, r.read(), r.headers.get("Content-Type", "")


def getv_any(path, timeout=5):
    """Like getv, but an HTTP error comes back as (code, b"", "") instead of raising."""
    try:
        return getv(path, timeout)
    except urllib.error.HTTPError as e:
        return e.code, b"", ""


def post(path, obj):
    req = urllib.request.Request(BASE + path, data=json.dumps(obj).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    if not os.path.exists(IMAGE):
        # the image host answers 403 to Python's default user agent
        req = urllib.request.Request(IMAGE_URL, headers={"User-Agent": "Mozilla/5.0 (groove-match smoke test)"})
        with urllib.request.urlopen(req, timeout=30) as r, open(IMAGE, "wb") as f:
            f.write(r.read())
    server = subprocess.Popen([sys.executable, os.path.join(ROOT, "server", "pose_server.py"),
                               "--ingest-port", str(INGEST), "--api-port", str(API),
                               "--stream-port", str(STREAM)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log_lines = []
    threading.Thread(target=lambda: [log_lines.append(l.rstrip()) for l in server.stdout], daemon=True).start()
    summary = {}
    try:
        for _ in range(50):
            try:
                get("/status")
                break
            except OSError:
                time.sleep(0.2)
        args = SimpleNamespace(server="127.0.0.1", port=INGEST, image=IMAGE, video=None, max_frames=1,
                               width=640, cams=4, fps=30, quality=85, duration=30, usb2=[4],   # must outlast the checks below
                               no_block_id=True)   # like the real Basler cameras: frame id 2**64-1 on every frame
        sent = {}
        t = threading.Thread(target=lambda: sent.update(fake_client.run(args)), daemon=True)
        t.start()
        time.sleep(8)                                  # model load + rates settle

        _, body, _ = get("/status")
        st = json.loads(body)
        cams = st["cameras"]
        check("4 camera streams connected", len(cams) == 4 and all(c["connected"] for c in cams),
              f"{[c['serial'] for c in cams]}")
        fps_pose = [c["fps_pose"] for c in cams]
        check("pose runs at >= 25 fps on every camera", all(f >= 25 for f in fps_pose), f"{fps_pose}")
        check("one person found in every camera", all(c["people"] == 1 for c in cams), f"{[c['people'] for c in cams]}")
        summary["status"] = [{k: c[k] for k in ("camera", "fps_in", "fps_pose", "dropped", "net_ms", "wait_ms",
                                                 "decode_ms", "infer_ms", "draw_ms", "total_ms", "kb_per_frame")}
                             for c in cams]

        _, body, _ = get("/landmarks")
        lm = json.loads(body)["cameras"]
        p0 = lm["0"]["poses"][0]
        check("server keeps the client's camera health", cams[3]["health"].get("usb") == "USB 2"
              and cams[0]["health"].get("usb") == "USB 3", f"{[c['health'].get('usb') for c in cams]}")
        check("33 image + 33 world landmarks", len(p0["image"]) == 33 and len(p0["world"]) == 33)
        nose_y, hip_y = p0["image"][0][1], (p0["image"][23][1] + p0["image"][24][1]) / 2
        check("nose is above the hips in the image", nose_y < hip_y, f"nose y {nose_y:.2f}, hips y {hip_y:.2f}")
        hips = [(p0["world"][23][k] + p0["world"][24][k]) / 2 for k in range(3)]
        check("world origin is between the hips", all(abs(v) < 0.05 for v in hips), f"{[round(v, 3) for v in hips]}")

        code, body, ctype = get("/frame/0.jpg")
        check("annotated JPEG served", code == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8",
              f"{len(body)} bytes")
        code, body, ctype = get("/frame/0.jpg?raw=1")
        check("raw JPEG served", code == 200 and body[:2] == b"\xff\xd8", f"{len(body)} bytes")

        with urllib.request.urlopen(BASE + "/stream/1", timeout=5) as r:
            head = r.read(4096)
        check("MJPEG stream delivers a frame", b"--frame" in head and b"\xff\xd8" in head)

        # read-only video port: frames at the camera rate, nothing else
        frames, t_end = 0, time.time() + 3.0
        with urllib.request.urlopen(VIDEO + "/stream/2", timeout=5) as r:
            while time.time() < t_end:
                frames += r.read1(65536).count(b"--frame")
        check("video port streams at the camera rate", frames / 3.0 >= 25, f"{frames / 3.0:.1f} frames/s")
        st_now = json.loads(get("/status")[1])
        check("status reports video sent to browsers", st_now["cameras"][2]["stream_fps"] > 20,
              f"{st_now['cameras'][2]['stream_fps']} fps")
        try:
            urllib.request.urlopen(urllib.request.Request(VIDEO + "/config", data=b"{}", method="POST"), timeout=3)
            ro = False
        except urllib.error.HTTPError as e:
            ro = e.code == 405
        try:
            urllib.request.urlopen(VIDEO + "/status", timeout=3)
            ro = False
        except urllib.error.HTTPError as e:
            ro = ro and e.code == 404
        check("video port is read-only (no settings, no status)", ro)

        # avatar phase: landmark events and the browser files on the read-only port
        buf, t_end = b"", time.time() + 2.0
        with urllib.request.urlopen(VIDEO + "/events/0", timeout=5) as r:
            while time.time() < t_end:
                buf += r.read1(65536)
        events = [json.loads(c[6:]) for c in buf.split(b"\n\n") if c.startswith(b"data: ")]
        good = bool(events) and len(events[-1]["poses"][0]["world"]) == 33 and events[-1]["w"] == 640
        check("landmark events stream at the camera rate", len(events) / 2.0 >= 20 and good,
              f"{len(events) / 2.0:.1f} events/s")
        # the same landmarks over a WebSocket (pages use it: it does not count against the browser's 6 connections)
        import base64 as b64
        import socket as sk
        ws = sk.create_connection(("127.0.0.1", STREAM), timeout=5)
        ws.sendall(b"GET /ws/0 HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                   b"Sec-WebSocket-Key: " + b64.b64encode(os.urandom(16)) + b"\r\nSec-WebSocket-Version: 13\r\n\r\n")
        raw, t_end = b"", time.time() + 2.0
        while time.time() < t_end:
            try:
                raw += ws.recv(65536)
            except sk.timeout:
                break
        ws.close()
        head, _, rest = raw.partition(b"\r\n\r\n")
        msgs, k = [], 0
        while k + 2 <= len(rest):
            n, k0 = rest[k + 1] & 0x7F, k + 2
            if n == 126:
                n, k0 = int.from_bytes(rest[k + 2:k + 4], "big"), k + 4
            elif n == 127:
                n, k0 = int.from_bytes(rest[k + 2:k + 10], "big"), k + 10
            if k0 + n > len(rest):
                break
            if rest[k] == 0x81:
                msgs.append(json.loads(rest[k0:k0 + n]))
            k = k0 + n
        check("WebSocket /ws/0 streams the landmarks", head.startswith(b"HTTP/1.1 101") and len(msgs) / 2.0 >= 20
              and len(msgs[-1]["poses"][0]["world"]) == 33, f"{len(msgs) / 2.0:.1f} messages/s")
        with urllib.request.urlopen(f"http://127.0.0.1:{STREAM + 1}/stream/0", timeout=5) as r:
            chunk = r.read(4096)
        check("pictures port (stream port + 1) serves the MJPEG video", b"--frame" in chunk)
        seqs = [e.get("seq") for e in events]
        check("each event has a new result number even when the camera frame id never changes",
              len(events) > 5 and all(isinstance(q, int) for q in seqs)
              and all(b > a for a, b in zip(seqs, seqs[1:])) and len({e["frame_id"] for e in events}) == 1,
              f"seq {seqs[0] if seqs else None}..{seqs[-1] if seqs else None}, "
              f"{len({e['frame_id'] for e in events})} distinct frame id(s)")
        code, body, ctype = getv("/static/vendor/three/three.module.js")
        check("three.js served to the browser", code == 200 and "javascript" in ctype and len(body) > 1_000_000)
        with open(os.path.join(ROOT, "web", "avatars", "catalog.json"), encoding="utf-8") as f:
            catalog = json.load(f)["avatars"]
        bad = []
        for a in catalog:
            code, body, mtype = getv_any("/static/avatars/" + a["file"])
            if code != 200 or body[:4] != b"glTF" or mtype != "model/gltf-binary":
                bad.append(a["file"])
        groups = {g: sum(a["group"] == g for a in catalog) for g in ("Male", "Female", "Other")}
        check("every catalogue avatar served as glTF", len(catalog) >= 9 and not bad and groups["Female"] >= 4,
              f"{len(catalog)} avatars {groups}" + (f", bad: {bad}" if bad else ""))
        loaders = {p: getv_any("/static/vendor/three/addons/" + p) for p in
                   ("loaders/DRACOLoader.js", "loaders/FBXLoader.js", "libs/fflate.module.js",
                    "curves/NURBSCurve.js", "curves/NURBSUtils.js", "libs/draco/draco_wasm_wrapper.js",
                    "libs/draco/draco_decoder.wasm")}
        wasm = loaders["libs/draco/draco_decoder.wasm"]
        check("FBX and Draco loaders served (wasm as application/wasm)",
              all(c == 200 for c, _, _ in loaders.values()) and wasm[1][:4] == b"\0asm" and wasm[2] == "application/wasm",
              f"{[p for p, (c, _, _) in loaders.items() if c != 200]}")
        spaced = os.path.join(ROOT, "web", "avatars", "smoke test copy.glb")
        shutil.copyfile(os.path.join(ROOT, "web", "avatars", "male_soldier.glb"), spaced)
        try:
            code, body, _ = getv_any("/static/avatars/smoke%20test%20copy.glb")
        finally:
            os.remove(spaced)
        check("file names with spaces served (%20)", code == 200 and body[:4] == b"glTF")
        try:
            urllib.request.urlopen(VIDEO + "/static/../server/pose_server.py", timeout=3)
            contained = False
        except urllib.error.HTTPError as e:
            contained = e.code == 404
        check("static files cannot escape web/", contained)

        code, _ = post("/config", {"model": "nonsense"})
        check("bad setting rejected with 400", code == 400)
        code, res = post("/config", {"model": "lite"})
        check("model switch accepted", code == 200 and res["config"]["model"] == "lite")
        ok = False
        for _ in range(40):
            time.sleep(0.25)
            st = json.loads(get("/status")[1])
            if all(c["landmarker"].startswith(("lite", "mediapipe lite")) and c["fps_pose"] > 0 for c in st["cameras"]):
                ok = True
                break
        check("all cameras switched to the lite model", ok, f"{[c['landmarker'] for c in st['cameras']]}")
        time.sleep(2.5)
        st = json.loads(get("/status")[1])
        summary["status_lite"] = [{k: c[k] for k in ("camera", "fps_pose", "infer_ms", "total_ms")}
                                  for c in st["cameras"]]

        from streamlit.testing.v1 import AppTest
        os.environ["POSE_API"] = BASE
        os.environ["STREAM_PORT"] = str(STREAM)
        at0 = AppTest.from_file(os.path.join(ROOT, "app", "app.py"), default_timeout=30)
        at0.run()
        check("UI entry page (navigation) runs", not at0.exception, "; ".join(str(e.value) for e in at0.exception)[:200])
        at_e = AppTest.from_file(os.path.join(ROOT, "app", "engines.py"), default_timeout=30)
        at_e.run()
        check("Pose engines page runs", not at_e.exception and len(at_e.get("selectbox")) >= 1,
              "; ".join(str(e.value) for e in at_e.exception)[:200])
        at = AppTest.from_file(os.path.join(ROOT, "app", "cameras.py"), default_timeout=30)
        at.run()
        errs = [str(e.value) for e in at.exception]
        check("Streamlit app runs without errors", not errs, "; ".join(errs)[:300])
        found = {}

        def walk(node):
            kids = getattr(node, "children", None) or {}
            for c in (kids.values() if isinstance(kids, dict) else kids):
                found[getattr(c, "type", "")] = found.get(getattr(c, "type", ""), 0) + 1
                walk(c)
        walk(at.main)
        frames = [m for m in at.markdown if f":{STREAM + 1}/stream/" in str(m.value)]     # the pictures' port
        waiting = [i.value for i in at.info if "waiting" in str(i.value)]
        check("Streamlit app shows the 4 cameras as live video", len(frames) == 4 and not waiting,
              f"{len(frames)} live video tile(s), {len(waiting)} 'waiting' notice(s)")
        errs_shown = [str(e.value) for e in at.error]
        check("UI names a camera on a USB 2.0 link", any("camera 4 is on a USB 2.0 link" in e for e in errs_shown),
              "; ".join(errs_shown)[:160])
        at3 = AppTest.from_file(os.path.join(ROOT, "app", "avatar.py"), default_timeout=30)
        at3.run()
        kinds = {}

        def walk3(node):
            kids = getattr(node, "children", None) or {}
            for c in (kids.values() if isinstance(kids, dict) else kids):
                kinds[getattr(c, "type", "")] = kinds.get(getattr(c, "type", ""), 0) + 1
                walk3(c)
        walk3(at3.main)
        check("Avatar page runs and embeds the avatar view", not at3.exception and kinds.get("iframe", 0) == 1,
              f"{kinds}" if not at3.exception else "; ".join(str(e.value) for e in at3.exception)[:200])
        if not at3.exception:
            options = at3.selectbox(key="av_model").options
            at3.selectbox(key="av_model").select("female_vroid_sample").run()
            iframe_ok = any("female_vroid_sample.vrm" in str(getattr(e, "proto", "")) for e in at3.get("iframe"))
            check("Avatar picker lists every avatar and passes the chosen file to the view",
                  len(options) >= len(catalog) and not at3.exception and iframe_ok
                  and not any("fan-made" in str(o) for o in options),
                  f"{len(options)} options (no fan-made ones by default), iframe has the VRM file: {iframe_ok}")
        check("Streamlit app shows the stats table and 3D view",
              found.get("dataframe", 0) >= 2 and found.get("plotly_chart", 0) == 1,
              f"{found.get('dataframe', 0)} table(s), {found.get('plotly_chart', 0)} 3D chart(s)")

        t.join(timeout=30)
        summary["frames_sent"] = sent
        time.sleep(3)                                  # streams have ended: the UI must say so
        at2 = AppTest.from_file(os.path.join(ROOT, "app", "cameras.py"), default_timeout=30)
        at2.run()
        warn = [str(w.value) for w in at2.warning]
        grey = [m for m in at2.markdown if "grayscale(1)" in str(m.value)]
        check("after the streams stop, the UI warns and greys the frames",
              any("No camera is streaming" in w for w in warn) and len(grey) == 4,
              f"{len(warn)} warning(s), {len(grey)} grey frame(s)")

        # the engine and lab checks get a camera stream of their own (the first one has ended by now)
        args2 = SimpleNamespace(server="127.0.0.1", port=INGEST, image=IMAGE, video=None, max_frames=1, width=640, cams=1,
                                fps=30, quality=85, duration=420, usb2=[], no_block_id=True)
        threading.Thread(target=lambda: fake_client.run(args2), daemon=True).start()
        time.sleep(4)
        # ---------------------------------------------------------------- pose engines and the comparison lab
        code, body = get("/engines")[:2]
        eng = json.loads(body) if code == 200 else {}
        keys = [e["key"] for e in eng.get("engines", [])]
        check("/engines lists the 6 engines, MediaPipe ready",
              keys == ["mediapipe", "rtmw3d", "nlf", "vitpose", "yolo11", "yolo26"] and eng["engines"][0]["state"] == "ready",
              f"{keys}, current {eng.get('current')}, gpu {eng.get('gpu', {}).get('device')}")
        code, _ = post("/config", {"engine": "nonsense"})
        check("unknown engine rejected with 400", code == 400)
        code, res = post("/lab", {"action": "live", "camera": 0, "engines": ["mediapipe"]})
        grid = b""
        if code == 200:
            try:
                with urllib.request.urlopen(f"{VIDEO}/lab/stream/grid", timeout=15) as r:
                    buf = b""
                    while len(buf) < 4_000_000 and b"\xff\xd9" not in buf[buf.find(b"\xff\xd8") + 2:]:
                        buf += r.read(65536)
                    a = buf.find(b"\xff\xd8")
                    grid = buf[a:buf.find(b"\xff\xd9", a + 2) + 2]
            except OSError:
                pass
        lab = json.loads(get("/lab/status")[1])
        live_ms = (lab.get("live_stats") or {}).get("mediapipe", {})
        check("lab: live comparison streams a tiled picture (read-only port)", len(grid) > 5000,
              f"{len(grid)} bytes, mediapipe {live_ms.get('ms')} ms, found {live_ms.get('found')} %")
        post("/lab", {"action": "stop"})
        code, _ = post("/lab", {"action": "record", "camera": 0, "seconds": 3})
        time.sleep(4.5)
        code2, _ = post("/lab", {"action": "bench", "clip": "last", "engines": ["mediapipe"]})
        bench = {}
        for _ in range(60):
            time.sleep(0.5)
            bench = json.loads(get("/lab/status")[1]).get("bench") or {}
            if bench.get("state") != "running":
                break
        mp_res = (bench.get("results") or {}).get("mediapipe", {})
        check("lab: a recorded clip is benchmarked (MediaPipe finds the person on every frame)",
              code == 200 and code2 == 200 and bench.get("state") == "done" and (mp_res.get("found") or 0) >= 90,
              f"{bench.get('state')}, {bench.get('frames')} frames, {mp_res}")
        try:
            import torch  # noqa: F401
            has_torch = torch.cuda.is_available()
        except Exception:
            has_torch = False
        if has_torch:                       # GPU engines installed (their weights downloaded): switch to one and back
            post("/config", {"engine": "yolo26"})
            ok, st = False, {}
            for _ in range(600):
                time.sleep(0.5)
                st = json.loads(get("/status")[1])
                cs = [c for c in st["cameras"] if c["connected"] and (c["last_frame_age_s"] or 9) < 2]
                if cs and all(c["landmarker"].startswith("yolo26") and c["people"] >= 1 for c in cs):
                    ok = True
                    break
            check("GPU engine: every camera switches to YOLO26 and finds the person", ok,
                  f"{[(c['landmarker'], c['people'], c['infer_ms']) for c in st.get('cameras', [])]}")
            post("/config", {"engine": "mediapipe"})
            time.sleep(1.5)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
    summary["server_log_tail"] = log_lines[-12:]
    summary["passed"] = sum(c["ok"] for c in checks)
    summary["total"] = len(checks)
    print(json.dumps(summary, indent=1))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
