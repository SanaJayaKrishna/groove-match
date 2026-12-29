"""
How well does MediaPipe Pose scale over threads in one Python process? (Decides threads vs processes.)

    python tests/bench_threads.py --image /tmp/person.jpg --model full
Prints poses per second for 1, 2, 4 and 8 threads, each thread with its own PoseLandmarker.
"""
import argparse
import os
import sys
import threading
import time

import cv2
import mediapipe as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
from pose_server import DEFAULT_CONFIG, build_landmarker  # noqa: E402


def worker(rgb, cfg, seconds, out, i):
    lm = build_landmarker(cfg)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    n, ts, t_end = 0, 0, time.perf_counter() + seconds
    lm.detect_for_video(img, 0)                      # warm-up
    while time.perf_counter() < t_end:
        ts += 33
        lm.detect_for_video(img, ts)
        n += 1
    out[i] = n
    lm.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--model", default="full")
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--threads", default="1,2,4,8")
    p.add_argument("--width", type=int, default=640)
    args = p.parse_args()
    bgr = cv2.imread(args.image)
    bgr = cv2.resize(bgr, (args.width, round(bgr.shape[0] * args.width / bgr.shape[1])))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cfg = {**DEFAULT_CONFIG, "model": args.model}
    for n in [int(x) for x in args.threads.split(",")]:
        out = {}
        ts = [threading.Thread(target=worker, args=(rgb, cfg, args.seconds, out, i)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        total = sum(out.values()) / args.seconds
        print(f"{args.model}: {n} thread(s): {total:6.1f} poses/s total, {total / n:6.1f} per thread "
              f"({1000 * n / total:5.1f} ms each)", flush=True)


if __name__ == "__main__":
    main()
