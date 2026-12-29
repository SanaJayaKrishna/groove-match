"""
Feed a synthetic person (tests/synth.py) into a pose server started with --test-hooks, as 3 calibrated cameras,
for working on the 3D views and the avatar without cameras or people.

    python tests/synth_feed.py --write-calibration /tmp/rigdemo      write lens + room calibration, then exit
    python server/pose_server.py --test-hooks --data-dir /tmp/rigdemo ...  (start the server on that data)
    python tests/synth_feed.py --api 127.0.0.1:8625 --seconds 600      feed poses at 30 Hz

Never point this at the live server: it only works with --test-hooks, which the live server does not use.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import multiview as mv  # noqa: E402
import synth  # noqa: E402


def write_calibration(data_dir, cams):
    os.makedirs(os.path.join(data_dir, "lens"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "room"), exist_ok=True)
    for c in cams:
        d = c.lens.to_dict()
        d.update(serial=c.serial, rms_px=0.0, model="synthetic", views=0, hfov_deg=c.lens.fov_deg()[0],
                 created="synthetic")
        with open(os.path.join(data_dir, "lens", f"{c.serial}.json"), "w") as f:
            json.dump(d, f, indent=1)
    room = {"version": 1, "created": "synthetic", "order": [c.serial for c in cams], "inputs": {},
            "cameras": {c.serial: c.to_dict() for c in cams},
            "report": {"rms_px": 0.0, "bone_spread_cm": 0.0, "scale_from": "synthetic cameras", "cameras": {},
                       "per_camera": {}, "floor": "synthetic"}}
    with open(os.path.join(data_dir, "room", "active.json"), "w") as f:
        json.dump(room, f, indent=1)


def feed(api, cams, seconds, fps=30.0, seed=3):
    import http.client
    host, port = api.split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=5)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    k = 0
    while time.time() - t0 < seconds:
        due = t0 + k / fps
        if due > time.time():
            time.sleep(due - time.time())
        now = time.time()
        X = synth.pose_at(now - t0, seed=seed, area=0.9, spin=0.3)
        for i, cam in enumerate(cams):
            lm, _ = synth.observe(cam, X, rng, swap_p=0.0, back_swap_p=0.05, outlier_p=0.0)
            body = json.dumps({"camera": i, "serial": cam.serial, "capture_time": now, "width": 640, "height": 480,
                               "image": None if lm is None else np.round(lm, 5).tolist()})
            conn.request("POST", "/debug/result", body, {"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            if r.status != 200:
                raise SystemExit(f"server answered {r.status}: is it running with --test-hooks?")
        k += 1


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--write-calibration", metavar="DATA_DIR")
    p.add_argument("--api", default="127.0.0.1:8625")
    p.add_argument("--seconds", type=float, default=600)
    a = p.parse_args()
    cams = synth.rig(3)
    if a.write_calibration:
        write_calibration(a.write_calibration, cams)
        print("calibration written to", a.write_calibration)
        return
    feed(a.api, cams, a.seconds)


if __name__ == "__main__":
    main()
