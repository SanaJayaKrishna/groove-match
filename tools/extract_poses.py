"""
Run MediaPipe Pose on a video file and save every frame's landmarks (step 1 of making game moves).

    python tools/extract_poses.py VIDEO --out track.npz [--model heavy] [--start S] [--end S]

Saved arrays (one row per decoded frame):
    t       (N,)        seconds from the start of the video
    image   (N, 33, 5)  x, y normalised to the frame, z, visibility, presence (NaN where nobody was found)
    world   (N, 33, 3)  metres, origin between the hips, MediaPipe axes: x right, y down, z away from the camera
    meta    JSON string: source file, frame size, fps, model

Runs on the pose server's image (MediaPipe, OpenCV, the models in /models), for example:
    docker run --rm -v ~/groove_match:/workspace -v ~/videos:/src -w /workspace groove-match:0.1 \
        python tools/extract_poses.py /src/workout.webm --out /src/workout.npz
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_DIR = os.environ.get("POSE_MODEL_DIR", "/models")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="heavy", choices=["lite", "full", "heavy"])
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--end", type=float, default=None, help="seconds")
    p.add_argument("--max-side", type=int, default=1280, help="shrink bigger frames first (faster, same result)")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1 <= fps <= 240:                      # some WebM files report nonsense; decode times are used anyway
        fps = 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.path.join(MODEL_DIR, f"pose_landmarker_{args.model}.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
    lm = vision.PoseLandmarker.create_from_options(opts)
    ts, ims, wos = [], [], []
    last_ms, t0, n = -1, time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if args.end is not None and t > args.end:
            break
        scale = args.max_side / max(frame.shape[:2])
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ms = max(last_ms + 1, int(round(t * 1000)))   # VIDEO mode needs strictly rising time stamps
        last_ms = ms
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = lm.detect_for_video(img, ms)
        im = np.full((33, 5), np.nan, np.float32)
        wo = np.full((33, 3), np.nan, np.float32)
        if res.pose_landmarks:
            im[:] = [[l.x, l.y, l.z, l.visibility or 0.0, l.presence or 0.0] for l in res.pose_landmarks[0]]
            if res.pose_world_landmarks:
                wo[:] = [[l.x, l.y, l.z] for l in res.pose_world_landmarks[0]]
        ts.append(t)
        ims.append(im)
        wos.append(wo)
        n += 1
        if n % 500 == 0:
            print(f"  {n} frames, t={t:.1f} s, {n / (time.time() - t0):.1f} frames/s", flush=True)
    lm.close()
    meta = {"source": os.path.basename(args.video), "width": w, "height": h, "fps": fps, "model": args.model,
            "frames": n, "found": int(np.sum(~np.isnan(np.array(ims)[:, 0, 0]))) if n else 0}
    np.savez_compressed(args.out, t=np.array(ts, np.float64), image=np.array(ims), world=np.array(wos),
                        meta=json.dumps(meta))
    print(f"{args.video}: {n} frames, person found in {meta['found']}, {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
