"""
Test of the dance-game mode (pose_server.py --game), run inside the groove-match container on test ports:

    python tests/game_mode_test.py          (uses /tmp/person.jpg like the smoke test)

Starts the server with --game --cam 0, streams the photo as 2 cameras, and checks: /game/status, only camera 1 is
processed (camera 2's frames are dropped), the GPU engine (YOLO26) runs on the GPU path when PyTorch is installed, the
camera picture is passed through untouched, the engine lab is refused, and /play redirects to the page (query kept).
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fake_client  # noqa: E402

INGEST, API, STREAM = 9976, 8641 + 1000, 8646 + 1000     # 9976, 9641, 9646: away from the smoke test and live ports
ENGINE = os.environ.get("GAME_ENGINE", "nlf")            # the game-mode engine under test (nlf is the default)
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok)})
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def get(port, path, timeout=3):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.status, r.read(), r.headers


def main():
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False
    import shutil
    shutil.rmtree("/tmp/game_mode_test_data", ignore_errors=True)     # a fresh data folder (players, videos, songs)
    server = subprocess.Popen([sys.executable, os.path.join(ROOT, "server", "pose_server.py"), "--game", "--cam", "0", "--engine", ENGINE,
                               "--ingest-port", str(INGEST), "--api-port", str(API), "--stream-port", str(STREAM),
                               "--data-dir", "/tmp/game_mode_test_data"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = []
    threading.Thread(target=lambda: [log.append(line.rstrip()) for line in server.stdout], daemon=True).start()
    try:
        for _ in range(50):
            try:
                get(API, "/status")
                break
            except OSError:
                time.sleep(0.2)
        args = SimpleNamespace(server="127.0.0.1", port=INGEST, image="/tmp/person.jpg", video=None, max_frames=1,
                               width=1280, cams=2, fps=30, quality=85, duration=90, usb2=[], no_block_id=True)
        threading.Thread(target=lambda: fake_client.run(args), daemon=True).start()
        want = ENGINE if gpu else "mediapipe"
        g, st = {}, {}
        for _ in range(240):
            time.sleep(0.5)
            g = json.loads(get(API, "/game/status")[1])
            if g.get("connected") and str(g.get("active")).startswith(want) and (g.get("fps_pose") or 0) > 18:
                break
        time.sleep(4)                      # past the switch: the rate counters still hold the stand-in's frames
        g = json.loads(get(API, "/game/status")[1])
        check(f"game status: game mode, camera 1, engine {ENGINE}", g.get("game") and g.get("camera") == 0 and g.get("engine") == ENGINE,
              json.dumps({k: g.get(k) for k in ("game", "camera", "engine", "engine_state", "active")}))
        check(f"camera 1 runs {'on the GPU path' if gpu else '(no PyTorch here: MediaPipe stands in while waiting)'}",
              str(g.get("active")).startswith(want) and (g.get("fps_pose") or 0) > 18 and (not gpu or (g.get("decode_ms") or 0) < 0.5),
              f"{g.get('active')}, {g.get('fps_pose')} poses/s, infer {g.get('infer_ms')} ms, decode {g.get('decode_ms')} ms")
        st = json.loads(get(API, "/status")[1])
        other = next((c for c in st["cameras"] if c["index"] == 1), {})
        check("camera 2's frames are not processed", other and other.get("fps_pose") == 0 and "not used" in other.get("landmarker", ""),
              f"{other.get('landmarker')}, {other.get('fps_pose')} poses/s")
        code, body, hdr = get(STREAM, "/frame/0.jpg")
        _, raw, _ = get(STREAM, "/frame/0.jpg?raw=1")
        check("camera picture passed through as received (no drawing, no re-encode)", code == 200 and body == raw,
              f"{len(body)} bytes")
        # with a viewer on the MJPEG picture, the frames become small GPU-encoded previews (640 px)
        small = 0
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{STREAM}/stream/0", timeout=10) as r:
                t_end = time.time() + 3
                buf = b""
                while time.time() < t_end:
                    buf += r.read(65536)
                time.sleep(0.2)
                code_p, prev, _ = get(STREAM, "/frame/0.jpg")
                small = len(prev)
        except OSError:
            pass
        check("with a viewer, the picture is a small GPU-encoded preview", 0 < small < len(raw) / 2,
              f"{small} bytes (full frame {len(raw)})")
        g2 = json.loads(get(STREAM, "/game/status")[1])
        check("/game/status also on the read-only port", g2.get("game") is True)
        req = urllib.request.Request(f"http://127.0.0.1:{API}/lab", data=b'{"action":"live","camera":0,"engines":["mediapipe"]}',
                                     method="POST")
        try:
            urllib.request.urlopen(req, timeout=3)
            refused = False
        except urllib.error.HTTPError as e:
            refused = e.code == 400 and b"game mode" in e.read()
        check("engine lab refused in game mode", refused)

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        try:
            urllib.request.build_opener(NoRedirect).open(f"http://127.0.0.1:{STREAM}/play?render=browser", timeout=3)
            loc = ""
        except urllib.error.HTTPError as e:
            loc = e.headers.get("Location", "")
        c_p, page, _ = get(STREAM, "/static/play/index.html")
        c_j, js, _ = get(STREAM, "/static/play/play.js")
        check("/play redirects to the page (query kept) and the page is served",
              loc == "/static/play/index.html?render=browser" and c_p == 200 and c_j == 200 and b"gameUrl" in js, loc)

        # v0.16: songs for the steps, the three videos of a round, deleting videos (the score stays)
        steps_dir = "/tmp/game_mode_test_data/audio/steps"
        open(os.path.join(steps_dir, "naatu_naatu - Test Song.wav"), "wb").write(b"RIFF0000WAVEfmt " + b"\0" * 64)
        open(os.path.join(steps_dir, "not_a_step.mp3"), "wb").write(b"x")
        time.sleep(2.2)                                   # the list is cached for 2 s
        a = json.loads(get(STREAM, "/game/audio")[1])
        c = a["clips"].get("naatu_naatu") or {}
        check("songs: a file named by step id is that step's song (title after ' - '); others reported",
              a["count"] == 1 and c.get("title") == "Test Song" and a["unknown"] == ["not_a_step.mp3"]
              and os.path.exists(os.path.join(steps_dir, "README.txt")), json.dumps(c)[:120])
        c_a, body_a, h_a = get(STREAM, c.get("url", "/x"))
        check("songs: the file is served (read-only port)", c_a == 200 and body_a.startswith(b"RIFF"), str(c_a))

        def post(path, body, ctype="application/json"):
            req = urllib.request.Request(f"http://127.0.0.1:{STREAM}{path}", data=body, method="POST",
                                         headers={"Content-Type": ctype})
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                return json.loads(e.read() or b"{}")
        post("/game/record", json.dumps({"action": "start", "player": "Tester", "round_id": "t1"}).encode())
        time.sleep(3)
        stop = post("/game/record", json.dumps({"action": "stop", "round_id": "t1"}).encode())
        post("/game/result", json.dumps({"player": "Tester", "round_id": "t1", "score": 1000, "acc": 0.5}).encode())
        up = post("/game/upload?player=Tester&round_id=t1&kind=avatar", b"\x1aE\xdf\xa3" + b"\0" * 30000, "video/webm")
        v = json.loads(get(STREAM, "/game/videos?player=tester")[1])["videos"]
        kinds = sorted(v[0]["videos"]) if v else []
        check("three videos of a round: camera, camera with the pose (server), avatar (uploaded)",
              stop.get("frames", 0) > 0 and up.get("ok") and kinds == ["avatar", "original", "pose"], f"{kinds} {stop}")
        d1 = post("/game/video/delete", json.dumps({"player": "Tester", "round_id": "t1", "kind": "pose"}).encode())
        d2 = post("/game/video/delete", json.dumps({"player": "Tester", "round_id": "t1"}).encode())
        lb = json.loads(get(STREAM, "/game/leaderboard")[1])["leaderboard"]
        v2 = json.loads(get(STREAM, "/game/videos?player=tester")[1])["videos"]
        check("deleting videos keeps the score on the leaderboard",
              d1.get("removed") == ["pose"] and sorted(d2.get("removed", [])) == ["avatar", "original"] and not v2
              and any(r["name"] == "Tester" and r["total"] == 1000 for r in lb), json.dumps([d1, d2])[:160])

        # v2.0: YouTube songs per step (defaults + the Song sync page's changes), the round's sound and song list
        sg = json.loads(get(STREAM, "/game/songs")[1])
        n0 = len(sg["songs"])
        r1 = post("/game/songs", json.dumps({"id": "twist", "yt": "https://youtu.be/x", "bpm": 120, "beat": 3}).encode())
        r2 = post("/game/songs", json.dumps({"id": "twist", "yt": "AbCdEfGhIjK", "bpm": 138.5, "beat": 12.25,
                                             "title": "Test"}).encode())
        sg2 = json.loads(get(STREAM, "/game/songs")[1])
        post("/game/songs", json.dumps({"id": "nagin", "off": True}).encode())
        sg3 = json.loads(get(STREAM, "/game/songs")[1])
        post("/game/songs", json.dumps({"id": "twist", "reset": True}).encode())
        post("/game/songs", json.dumps({"id": "nagin", "reset": True}).encode())
        sg4 = json.loads(get(STREAM, "/game/songs")[1])
        check("songs: the defaults, a saved sync wins (bad id refused), 'off' removes one, reset restores",
              n0 >= 20 and "error" in r1 and r2.get("ok") and sg2["songs"]["twist"]["yt"] == "AbCdEfGhIjK"
              and sg2["songs"]["twist"]["beat"] == 12.25 and "twist" in sg2["changed"] and "nagin" not in sg3["songs"]
              and sg4["songs"] == sg["songs"], f"{n0} default songs")
        post("/game/record", json.dumps({"action": "start", "player": "Tester", "round_id": "t2"}).encode())
        time.sleep(2)
        post("/game/record", json.dumps({"action": "stop", "round_id": "t2"}).encode())
        line = [{"yt": "9bZkp7q19f0", "title": "x", "at": 1.5, "from": 70.2, "until": 14.0}]
        post("/game/result", json.dumps({"player": "Tester", "round_id": "t2", "score": 10, "acc": 0.5, "songs": line}).encode())
        up = post("/game/upload?player=Tester&round_id=t2&kind=audio", b"\x1aE\xdf\xa3" + b"\0" * 5000, "audio/webm")
        v3 = json.loads(get(STREAM, "/game/videos?player=tester")[1])["videos"]
        c_s = get(STREAM, v3[0]["sound"])[0] if v3 and v3[0].get("sound") else 0
        d3 = post("/game/video/delete", json.dumps({"player": "Tester", "round_id": "t2"}).encode())
        v4 = json.loads(get(STREAM, "/game/videos?player=tester")[1])["videos"]
        snd_left = os.path.exists("/tmp/game_mode_test_data/players/videos/tester/t2.audio.webm")
        check("the round's sound (uploaded) and its YouTube song list come back with its videos; deleted with them",
              up.get("ok") and v3 and v3[0]["songs"] == line and c_s == 200 and d3.get("ok") and not v4 and not snd_left,
              json.dumps(v3[0] if v3 else {})[:160])
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
        import shutil
        shutil.rmtree("/tmp/game_mode_test_data", ignore_errors=True)
    passed = sum(c["ok"] for c in checks)
    print(json.dumps({"passed": passed, "total": len(checks), "log_tail": log[-6:]}, indent=1))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
