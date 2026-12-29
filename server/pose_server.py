"""
Pose server for the avatar POC (runs in the groove-match container on the GPU server).

Receives JPEG frames from the Basler capture client (client/basler_stream.py on the Windows PC, one TCP
connection per camera), runs MediaPipe Pose Landmarker on the newest frame of every camera, and serves
the results to the Streamlit UI through a small HTTP API.

    python server/pose_server.py                    frames on 0.0.0.0:9870, API on 127.0.0.1:8521
    python server/pose_server.py --model heavy      start with the heavy model (lite | full | heavy)

HTTP API (JSON unless noted):
    GET  /status            cameras, rates, timings, current settings
    GET  /frame/<i>.jpg     newest annotated frame of camera i (0-based); add ?raw=1 for the frame as received
    GET  /landmarks         newest landmarks of every camera (image and world coordinates)
    GET  /stream/<i>        MJPEG stream of camera i at the camera rate (?raw=1: without skeleton)
    POST /config            change model / confidences / drawing; body = JSON with only the keys to change

Multi-camera 3D (server/rig.py, server/multiview.py), on the API port:
    GET  /rig/status        calibration, cameras, live 3D statistics, running calibration jobs
    POST /rig/lens          lens calibration of one camera: {"action": "start", "camera": i} | stop | solve |
                            save | discard | {"action": "copy", "from": serial, "to": serial} | delete
    POST /rig/room          room calibration: {"action": "record", "cameras": [i, ...], "seconds": 40} | stop |
                            {"action": "solve", "height_cm": 175, "cam_distance": {"a": i, "b": j, "cm": 250}} |
                            save | discard | clear
    POST /rig/take          record 3D poses to data/takes: {"action": "start", "name": "..."} | stop

A second, read-only HTTP server (default 0.0.0.0:8522) serves what the browser needs directly:
    GET /stream/<i>         MJPEG video at the camera rate (?raw=1: without skeleton)
    GET /frame/<i>.jpg      newest frame
    GET /events/<i>         Server-Sent Events: the newest landmarks of camera i, pushed as each pose is ready
    GET /events3d           Server-Sent Events: the newest triangulated 3D pose (world metres, y up)
    GET /rig                calibration for viewers (camera poses and lenses)
    GET /rig/status         as on the API port
    GET /rig/preview        a solved (not yet saved) room calibration: cameras and a few skeletons
    GET /rig/lens.mjpg      the lens-calibration view (board corners, area covered)
    GET /rig/board.png      the ChArUco lens pattern (A4 at 300 dpi; ?page=screen for a screen)
    GET /static/<path>      files under web/ (three.js, avatar models, avatar.js, the 3D viewer)
    GET /ws/<i>             WebSocket: the same landmark messages as /events/<i>. Browsers allow only 6 open HTTP
                            connections to one address, and every MJPEG picture or event stream keeps one open for
                            good, so with a few pages open new pages could not even load; WebSockets do not count.
The UI embeds these. A third port (default: the read-only port + 1, so 8523) serves the same read-only routes; pages put their
endless MJPEG pictures there, so the 6 connections to 8522 stay free for loading pages and files.

Dance-game mode (--game, scripts/game_mode.sh): one camera (--cam), one GPU engine (default NLF-L) loaded at
start, each JPEG decoded on the GPU (nvJPEG) and fed to the engine, the pose published at once, the camera picture
passed on as received (no skeleton drawn, no re-encode), other cameras' frames dropped, the engine lab off.
    GET /game/status        mode, engine, camera rates and delays (also on the read-only ports)
    GET /play               the dance-game page (web/play/)

Each camera has its own worker thread and its own PoseLandmarker (VIDEO mode, so it tracks between frames).
A worker always takes the newest frame and skips any it could not get to, so the delay cannot build up.
"""
import argparse
import base64
import collections
import hashlib
import ipaddress
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import protocol as P  # noqa: E402

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

import rig as rig_mod  # noqa: E402
import engines as eng_mod  # noqa: E402
import lab as lab_mod  # noqa: E402
import players as players_mod  # noqa: E402
import audio_clips as clips_mod  # noqa: E402
from engines.common import PoseSmoother, central_pose  # noqa: E402

VERSION = "2.0.0"
MODEL_DIR = os.environ.get("POSE_MODEL_DIR", "/models")
WEB_DIR = os.path.realpath(os.path.join(HERE, "..", "web"))     # three.js + avatars for the browser
STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".glb": "model/gltf-binary", ".json": "application/json",
                ".html": "text/html; charset=utf-8", ".css": "text/css", ".png": "image/png", ".jpg": "image/jpeg",
                ".md": "text/plain; charset=utf-8", ".vrm": "model/gltf-binary", ".fbx": "application/octet-stream",
                ".wasm": "application/wasm", ".webm": "video/webm"}
MAX_CAMS = 8
cv2.setNumThreads(1)   # one worker thread per camera already; OpenCV's own pool only adds contention

# BlazePose 33-landmark skeleton.
POSE_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12),
                    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18),
                    (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27),
                    (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]
LEFT = {1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}    # the person's left side
RIGHT = {4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}
COL_LEFT, COL_RIGHT, COL_MID = (0, 165, 255), (255, 200, 0), (235, 235, 235)   # BGR: orange, cyan, white
COL_3D = (255, 60, 255)       # magenta: the 3D pose projected back into the camera
BODY_3D = {0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}

DEFAULT_CONFIG = {
    "model": "full",          # lite | full | heavy
    "delegate": "cpu",        # cpu | gpu
    "num_poses": 1,
    "min_detection": 0.5,     # min_pose_detection_confidence
    "min_presence": 0.5,      # min_pose_presence_confidence
    "min_tracking": 0.5,      # min_tracking_confidence
    "draw": True,
    "vis_threshold": 0.5,     # landmarks below this visibility are not drawn
    "display_width": 640,     # width of the annotated JPEG served to the UI
    "display_quality": 80,
    "draw3d": True,           # draw the triangulated 3D pose, projected back, on each calibrated camera's frame
    "engine": "mediapipe",    # pose engine: mediapipe | rtmw3d | nlf | vitpose | yolo11 | yolo26 (server/engines)
    "smooth": 0.5,            # One Euro smoothing of GPU-engine poses: 0 = raw .. 1 = smoothest (MediaPipe smooths itself)
}
REBUILD_KEYS = ("model", "delegate", "num_poses", "min_detection", "min_presence", "min_tracking")


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


# ---------------------------------------------------------------- settings
class Config:
    def __init__(self, initial):
        self._lock = threading.Lock()
        self._values = dict(initial)

    def get(self):
        with self._lock:
            return dict(self._values)

    def update(self, changes):
        clean = {}
        for key, value in changes.items():
            if key not in DEFAULT_CONFIG:
                raise ValueError(f"unknown setting: {key}")
            if key == "model":
                if value not in ("lite", "full", "heavy"):
                    raise ValueError("model must be lite, full or heavy")
                if not os.path.exists(model_path(value)):
                    raise ValueError(f"model file missing: {model_path(value)}")
            elif key == "delegate":
                if value not in ("cpu", "gpu"):
                    raise ValueError("delegate must be cpu or gpu")
            elif key == "num_poses":
                value = int(value)
                if not 1 <= value <= 6:
                    raise ValueError("num_poses must be 1..6")
            elif key in ("min_detection", "min_presence", "min_tracking", "vis_threshold"):
                value = float(value)
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{key} must be between 0 and 1")
            elif key == "display_width":
                value = int(value)
                if not 160 <= value <= 1920:
                    raise ValueError("display_width must be 160..1920")
            elif key == "display_quality":
                value = int(value)
                if not 30 <= value <= 95:
                    raise ValueError("display_quality must be 30..95")
            elif key in ("draw", "draw3d"):
                value = bool(value)
            elif key == "engine":
                if value not in eng_mod.ORDER:
                    raise ValueError("engine must be one of " + ", ".join(eng_mod.ORDER))
                if eng_mod.missing_files(value):
                    raise ValueError(f"engine {value}: model files missing: {', '.join(eng_mod.missing_files(value))}")
                MANAGER.retry(value)
                MANAGER.get(value)          # start loading now
            elif key == "smooth":
                value = float(value)
                if not 0.0 <= value <= 1.0:
                    raise ValueError("smooth must be between 0 and 1")
            clean[key] = value
        with self._lock:
            self._values.update(clean)
            return dict(self._values)


MANAGER = None      # engines.Manager, made in main()
GAME = False        # --game: the realtime dance-game mode (one camera, one GPU engine, no lab, no drawing)
GAME_CAM = 0
LAB = None          # lab.Lab: engine comparison, made in main()
PLAYERS = None      # players.Players: dance-game accounts, leaderboard, round videos
CLIPS = None        # audio_clips.Clips: a song per dance step (<data>/audio/steps/)
GAME_POSTS = ("/game/result", "/game/import", "/game/record", "/game/upload",
              "/game/video/delete", "/game/songs")   # the only POSTs the read-only ports take


def lens_for(rig, serial, w, h):
    """Camera matrix and distortion of a lens-calibrated camera, scaled to the frame size (or None, None)."""
    lens = rig.lenses.get(serial) if rig is not None else None
    if lens is None:
        return None, None
    K = np.array(lens.K, np.float64).copy()
    size = getattr(lens, "size", None) or getattr(lens, "image_size", None)
    if size and size[0] and size[0] != w:
        K[:2] *= w / float(size[0])
    return K, np.array(lens.dist[:5], np.float64)


def model_path(name):
    return os.path.join(MODEL_DIR, f"pose_landmarker_{name}.task")


# ---------------------------------------------------------------- small statistics helpers
class Rate:
    """Events (and bytes) per second over the last `window` seconds."""

    def __init__(self, window=2.0):
        self.window = window
        self._events = collections.deque()
        self._lock = threading.Lock()

    def add(self, nbytes=0, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._events.append((now, nbytes))
            self._trim(now)

    def _trim(self, now):
        while self._events and now - self._events[0][0] > self.window:
            self._events.popleft()

    def per_second(self):
        now = time.monotonic()
        with self._lock:
            self._trim(now)
            n = len(self._events)
            return n / self.window, sum(b for _, b in self._events) / self.window


class Ema:
    def __init__(self, alpha=0.1):
        self.alpha, self.value = alpha, None

    def add(self, x):
        self.value = x if self.value is None else self.value + self.alpha * (x - self.value)

    def get(self, digits=1):
        return None if self.value is None else round(self.value, digits)


# ---------------------------------------------------------------- one camera
class CameraSlot:
    """Newest received frame and newest pose result of one camera, plus its statistics."""

    def __init__(self, index):
        self.index = index
        self.lock = threading.Lock()
        self.new_frame = threading.Condition(self.lock)
        self.new_result = threading.Condition(self.lock)
        # set by the ingest side
        self.frame = None            # (jpeg, header, receive_time)
        self.frame_seq = 0
        self.owner = None            # id of the connection that currently feeds this slot
        self.connected = False
        self.peer = ""
        self.serial = ""
        self.model = ""
        self.client_info = {}
        self.connected_since = 0.0
        self.last_frame_time = 0.0
        self.rx = Rate()
        # set by the worker
        self.result = None           # dict, see PoseWorker
        self.annotated = None        # JPEG bytes
        self.raw = None              # JPEG bytes as received, of the frame the result belongs to
        self.result_seq = 0
        self.done = Rate()
        self.dropped = 0
        self.decode_ms, self.infer_ms, self.draw_ms = Ema(), Ema(), Ema()
        self.net_ms, self.wait_ms, self.total_ms = Ema(), Ema(), Ema()
        self.error = ""
        self.landmarker_info = ""
        self.worker = None
        self.streamed = Rate()       # MJPEG frames sent to browsers (all viewers)
        self.health = {}             # last CAMINFO from the capture client (USB link, grab rate, errors)
        self.health_time = 0.0
        self.viewers = 0

    def put_frame(self, jpeg, header, receive_time):
        with self.lock:
            self.frame = (jpeg, header, receive_time)
            self.frame_seq += 1
            self.last_frame_time = receive_time
            self.new_frame.notify_all()
        self.rx.add(len(jpeg))
        # The clocks are aligned to about +-0.5 ms; on this LAN the real network time is smaller than that.
        self.net_ms.add(max(0.0, (receive_time - header["send_time"]) * 1000))

    def status(self, now):
        fps_in, bytes_in = self.rx.per_second()
        fps_out, _ = self.done.per_second()
        res = self.result or {}
        hdr = self.frame[1] if self.frame else {}
        return {
            "index": self.index, "camera": self.index + 1, "serial": self.serial, "model": self.model,
            "connected": self.connected, "peer": self.peer,
            "connected_for_s": round(now - self.connected_since, 1) if self.connected else None,
            "last_frame_age_s": round(now - self.last_frame_time, 2) if self.last_frame_time else None,
            "width": hdr.get("width"), "height": hdr.get("height"),
            "fps_in": round(fps_in, 1), "fps_pose": round(fps_out, 1), "dropped": self.dropped,
            "kb_per_frame": round(bytes_in / fps_in / 1024, 1) if fps_in else None,
            "mbit_per_s": round(bytes_in * 8 / 1e6, 2),
            "decode_ms": self.decode_ms.get(), "infer_ms": self.infer_ms.get(), "draw_ms": self.draw_ms.get(),
            "net_ms": self.net_ms.get(), "wait_ms": self.wait_ms.get(), "total_ms": self.total_ms.get(),
            "client_encode_ms": round(hdr.get("encode_ms", 0.0), 1) if hdr else None,
            "camera_skipped": hdr.get("skipped"),
            "people": len(res.get("poses", [])) if res else 0,
            "frame_id": res.get("frame_id"),
            "stream_fps": round(self.streamed.per_second()[0], 1), "viewers": self.viewers,
            "health": self.health if self.connected and now - self.health_time < 10 else {},
            "landmarker": self.landmarker_info, "error": self.error,
            "client": self.client_info,
        }


# ---------------------------------------------------------------- pose worker
def build_landmarker(cfg):
    delegate = (mp_python.BaseOptions.Delegate.GPU if cfg["delegate"] == "gpu"
                else mp_python.BaseOptions.Delegate.CPU)
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path(cfg["model"]), delegate=delegate),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=int(cfg["num_poses"]),
        min_pose_detection_confidence=float(cfg["min_detection"]),
        min_pose_presence_confidence=float(cfg["min_presence"]),
        min_tracking_confidence=float(cfg["min_tracking"]),
        output_segmentation_masks=False)
    return vision.PoseLandmarker.create_from_options(options)


def extract_poses(res):
    poses = []
    for i, lms in enumerate(res.pose_landmarks):
        world = res.pose_world_landmarks[i] if i < len(res.pose_world_landmarks) else []
        poses.append({
            # x, y normalised to the image (0..1); z relative depth (same scale as x); visibility; presence
            "image": [[round(l.x, 5), round(l.y, 5), round(l.z, 5),
                       round(float(l.visibility or 0.0), 3), round(float(l.presence or 0.0), 3)] for l in lms],
            # metres, origin between the hips; MediaPipe axes: x right, y down, z away from the camera
            "world": [[round(w.x, 4), round(w.y, 4), round(w.z, 4)] for w in world],
        })
    return poses


def annotate(bgr, poses, cfg, label, overlay=None):
    h, w = bgr.shape[:2]
    target = int(cfg["display_width"])
    if w != target:
        scale = target / w
        bgr = cv2.resize(bgr, (target, max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        h, w = bgr.shape[:2]
    else:
        bgr = bgr.copy()
    if cfg["draw"]:
        thick = max(1, round(w / 320))
        vis = float(cfg["vis_threshold"])
        for pose in poses:
            pts = [(int(p[0] * w), int(p[1] * h), p[3]) for p in pose["image"]]
            for a, b in POSE_CONNECTIONS:
                if pts[a][2] >= vis and pts[b][2] >= vis:
                    col = COL_LEFT if a in LEFT and b in LEFT else COL_RIGHT if a in RIGHT and b in RIGHT else COL_MID
                    cv2.line(bgr, pts[a][:2], pts[b][:2], col, thick + 1, cv2.LINE_AA)
            for i, (x, y, v) in enumerate(pts):
                if v >= vis:
                    col = COL_LEFT if i in LEFT else COL_RIGHT if i in RIGHT else COL_MID
                    cv2.circle(bgr, (x, y), thick + 2, col, -1, cv2.LINE_AA)
                    cv2.circle(bgr, (x, y), thick + 2, (30, 30, 30), 1, cv2.LINE_AA)
    if overlay is not None:
        uv, conf = overlay
        pts = [(int(p[0] * w), int(p[1] * h), c) for p, c in zip(uv, conf)]
        for a, b in POSE_CONNECTIONS:
            if a in BODY_3D and b in BODY_3D and pts[a][2] >= 0.5 and pts[b][2] >= 0.5:
                cv2.line(bgr, pts[a][:2], pts[b][:2], COL_3D, 1, cv2.LINE_AA)
        for i, (x, y, c) in enumerate(pts):
            if i in BODY_3D and c >= 0.5:
                cv2.circle(bgr, (x, y), 2, COL_3D, -1, cv2.LINE_AA)
        label += "  (magenta: 3D)"
    cv2.putText(bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return bgr


def publish(slot, result, annotated, raw, rig=None):
    """Store a pose result as the slot's newest, wake the viewers, and hand it to the multi-camera rig."""
    with slot.lock:
        slot.result_seq += 1
        result["seq"] = slot.result_seq     # our own counter: some cameras give every frame the same block ID
        slot.result = result
        slot.annotated = annotated
        slot.raw = raw
        slot.new_result.notify_all()
    slot.done.add()
    if rig is not None:
        rig.on_result(slot, result)


class PoseWorker(threading.Thread):
    """Runs the chosen pose engine on the newest frame of one camera. MediaPipe has one tracker per camera; the
    GPU engines are shared (engines.Manager). While a newly chosen engine loads, the previous one keeps going."""

    def __init__(self, slot, config, rig=None):
        super().__init__(daemon=True, name=f"pose{slot.index + 1}")
        self.slot, self.config, self.rig = slot, config, rig
        self.ctx = {}                   # per-camera state of the GPU engines (person tracking, lens)
        self.smoother = PoseSmoother()
        self.active = "mediapipe"       # the engine whose results are being published

    def run(self):
        slot = self.slot
        landmarker, signature, last_ts, seen = None, None, 0, 0
        while True:
            with slot.lock:
                slot.new_frame.wait_for(lambda: slot.frame_seq != seen, timeout=1.0)
                if slot.frame_seq == seen:
                    continue
                if seen:
                    slot.dropped += slot.frame_seq - seen - 1
                seen = slot.frame_seq
                jpeg, header, t_recv = slot.frame
            cfg = self.config.get()
            want = cfg["engine"]
            engine = None
            if want != "mediapipe":
                engine = MANAGER.get(want)
                if engine is not None:
                    if self.active != want:
                        log(f"cam{slot.index + 1}: pose engine {want}")
                        self.ctx, self.smoother = {}, PoseSmoother()
                    self.active = want
                    slot.landmarker_info = f"{want} / GPU"
                    st = ""
                else:
                    st = MANAGER.state.get(want, "loading")
                    if self.active != "mediapipe" and MANAGER.get(self.active) is not None:
                        engine = MANAGER.get(self.active)        # keep the previous GPU engine while loading
                    slot.landmarker_info = f"{self.active} (switching to {want}: {st})"
            else:
                if self.active != "mediapipe":
                    log(f"cam{slot.index + 1}: pose engine mediapipe")
                self.active = "mediapipe"
            if engine is None:
                wanted = tuple(cfg[k] for k in REBUILD_KEYS)
                if wanted != signature:
                    if landmarker is not None:
                        landmarker.close()
                        landmarker = None
                    t0 = time.perf_counter()
                    try:
                        try:
                            landmarker = build_landmarker(cfg)
                            slot.error = ""
                        except Exception as e:      # e.g. no usable GPU delegate: fall back to the CPU
                            if cfg["delegate"] != "gpu":
                                raise
                            slot.error = f"GPU delegate failed ({str(e)[:120]}); using CPU"
                            landmarker = build_landmarker({**cfg, "delegate": "cpu"})
                    except Exception as e:
                        slot.error = f"could not load the pose model: {type(e).__name__}: {str(e)[:160]}"
                        log(f"cam{slot.index + 1}: {slot.error}")
                        time.sleep(2.0)
                        continue
                    signature = wanted
                    log(f"cam{slot.index + 1}: landmarker {cfg['model']} / {cfg['delegate']} ready in "
                        f"{(time.perf_counter() - t0) * 1000:.0f} ms" + (f"  ({slot.error})" if slot.error else ""))
                    last_ts = 0
                if want == "mediapipe":
                    slot.landmarker_info = f"mediapipe {cfg['model']} / {cfg['delegate']} / {cfg['num_poses']} pose(s)"
                self.active = "mediapipe"
            try:
                self._process(landmarker if engine is None else engine, cfg, jpeg, header, t_recv, last_ts)
                last_ts = self._last_ts
                if engine is not None and slot.error.startswith(("could not", "GPU delegate")):
                    slot.error = ""
            except Exception as e:
                slot.error = f"{self.active}: {type(e).__name__}: {str(e)[:160]}"
                log(f"cam{slot.index + 1}: error {slot.error}")
                time.sleep(0.2)

    def _process(self, model, cfg, jpeg, header, t_recv, last_ts):
        if GAME and self.active != "mediapipe" and hasattr(model, "infer_jpeg"):
            return self._process_game(model, cfg, jpeg, header, t_recv)
        slot = self.slot
        t_start = time.time()
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode JPEG")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        ts = max(last_ts + 1, int(time.monotonic() * 1000))     # VIDEO mode needs rising timestamps
        self._last_ts = ts
        if self.active == "mediapipe":
            res = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            poses = central_pose(extract_poses(res), self.ctx)      # several people: only the one in the middle
        else:
            if "intrinsics" not in self.ctx or self.ctx.get("size") != (header["width"], header["height"]):
                K, dist = lens_for(self.rig, slot.serial, header["width"], header["height"])
                self.ctx.update(intrinsics=K, distortion=dist, size=(header["width"], header["height"]))
            poses = model.infer(bgr, rgb, ts, self.ctx)
            poses = self.smoother(poses, header["capture_time"], float(cfg["smooth"]))
        t2 = time.perf_counter()
        label = f"Cam {slot.index + 1}" + ("" if self.active == "mediapipe" else f"  {self.active}")
        overlay = None
        if self.rig is not None and cfg["draw3d"]:
            overlay = self.rig.overlay(slot.serial, header["width"], header["height"], header["capture_time"])
        out = annotate(bgr, poses, cfg, label, overlay)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["display_quality"])])
        t3 = time.perf_counter()
        now = time.time()
        result = {
            "camera": slot.index + 1, "serial": slot.serial, "frame_id": header["frame_id"],
            "camera_ts_ns": header["camera_ts_ns"], "capture_time": header["capture_time"],
            "receive_time": t_recv, "done_time": now,
            "width": header["width"], "height": header["height"],
            "decode_ms": round((t1 - t0) * 1000, 2), "infer_ms": round((t2 - t1) * 1000, 2),
            "draw_ms": round((t3 - t2) * 1000, 2),
            "total_ms": round((now - header["capture_time"]) * 1000, 1),   # camera frame -> pose ready
            "model": cfg["model"] if self.active == "mediapipe" else self.active, "engine": self.active,
            "poses": [{k: v for k, v in p.items() if k in ("image", "world")} for p in poses],
        }
        slot.decode_ms.add(result["decode_ms"])
        slot.infer_ms.add(result["infer_ms"])
        slot.draw_ms.add(result["draw_ms"])
        slot.wait_ms.add((t_start - t_recv) * 1000)
        slot.total_ms.add(result["total_ms"])
        publish(slot, result, enc.tobytes() if ok else None, jpeg, self.rig)

    def _process_game(self, model, cfg, jpeg, header, t_recv):
        """Dance-game mode (--game): the JPEG goes straight to the GPU engine (decoded there), the pose is published at
        once, and the camera picture is passed on as it came (no skeleton drawn, no re-encoding)."""
        slot = self.slot
        t_start = time.time()
        t1 = time.perf_counter()
        self._last_ts = int(time.monotonic() * 1000)
        if "intrinsics" not in self.ctx or self.ctx.get("size") != (header["width"], header["height"]):
            K, dist = lens_for(self.rig, slot.serial, header["width"], header["height"])   # NLF uses the lens
            self.ctx.update(intrinsics=K, distortion=dist, size=(header["width"], header["height"]))
        # someone watches the camera picture (the game's small view): a 640-px preview encoded on the GPU, not the
        # full-size frame (170 KB a frame at 30 a second); nobody watching: no picture work at all
        poses = model.infer_jpeg(jpeg, header["width"], header["height"], self.ctx, preview=slot.viewers > 0)
        poses = self.smoother(poses, header["capture_time"], float(cfg["smooth"]))
        t2 = time.perf_counter()
        now = time.time()
        result = {
            "camera": slot.index + 1, "serial": slot.serial, "frame_id": header["frame_id"],
            "camera_ts_ns": header["camera_ts_ns"], "capture_time": header["capture_time"],
            "receive_time": t_recv, "done_time": now, "width": header["width"], "height": header["height"],
            "decode_ms": 0.0, "infer_ms": round((t2 - t1) * 1000, 2), "draw_ms": 0.0,
            "total_ms": round((now - header["capture_time"]) * 1000, 1),
            "model": self.active, "engine": self.active,
            "poses": [{k: v for k, v in p.items() if k in ("image", "world")} for p in poses],
        }
        slot.decode_ms.add(0.0)
        slot.infer_ms.add(result["infer_ms"])
        slot.draw_ms.add(0.0)
        slot.wait_ms.add((t_start - t_recv) * 1000)
        slot.total_ms.add(result["total_ms"])
        publish(slot, result, self.ctx.pop("preview", None) or jpeg, jpeg, self.rig)


# ---------------------------------------------------------------- shared state
class State:
    def __init__(self, config, ingest_port):
        self.config = config
        self.ingest_port = ingest_port
        self.started = time.time()
        self.slots = {}
        self._lock = threading.Lock()
        self.rig = None

    def slot(self, index, create=True):
        with self._lock:
            s = self.slots.get(index)
            if s is None and create:
                s = self.slots[index] = CameraSlot(index)
                if GAME and index != GAME_CAM:      # dance-game mode: one camera only; the others' frames are dropped
                    s.landmarker_info = f"not used (game mode uses camera {GAME_CAM + 1})"
                else:
                    s.worker = PoseWorker(s, self.config, self.rig)
                    s.worker.start()
            return s

    def status(self):
        now = time.time()
        with self._lock:
            slots = sorted(self.slots.values(), key=lambda s: s.index)
        try:
            load = [round(x, 2) for x in os.getloadavg()]
        except OSError:
            load = None
        return {"service": "pose-server", "version": VERSION, "server_time": now,
                "uptime_s": round(now - self.started, 1), "ingest_port": self.ingest_port,
                "config": self.config.get(), "load_avg": load, "cpu_count": os.cpu_count(),
                "cameras": [s.status(now) for s in slots]}

    def landmarks(self):
        with self._lock:
            slots = sorted(self.slots.values(), key=lambda s: s.index)
        out = {}
        for s in slots:
            with s.lock:
                r = s.result
            if r:
                out[str(s.index)] = r
        return {"server_time": time.time(), "cameras": out}


# ---------------------------------------------------------------- frame ingest (TCP)
def allowed(addr, networks):
    if not networks:
        return True
    ip = ipaddress.ip_address(addr)
    return any(ip in n for n in networks)


def handle_client(conn, addr, state):
    conn_id = object()
    slot = None
    tag = f"{addr[0]}:{addr[1]}"
    try:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        conn.settimeout(30)
        mtype, payload = P.recv_msg(conn)
        if mtype != P.HELLO:
            raise P.ProtocolError(f"expected HELLO, got {P.NAMES.get(mtype, mtype)}")
        hello = P.parse_json(payload)
        index = int(hello.get("cam_index", -1))
        if not 0 <= index < MAX_CAMS:
            raise P.ProtocolError(f"cam_index {index} out of range 0..{MAX_CAMS - 1}")
        P.send_json(conn, P.WELCOME, {"server": "pose-server", "version": VERSION,
                                      "protocol": P.PROTOCOL_VERSION, "server_time": time.time()})
        slot = state.slot(index)
        with slot.lock:
            slot.owner, slot.connected = conn_id, True
            slot.peer, slot.serial, slot.model = tag, str(hello.get("serial", "")), str(hello.get("model", ""))
            slot.client_info = {k: hello.get(k) for k in ("host", "client_version", "fps", "size", "quality", "sync")}
            slot.connected_since = time.time()
        log(f"cam{index + 1}: connected from {tag}  serial {slot.serial}  {slot.model}")
        while True:
            mtype, payload = P.recv_msg(conn)
            if mtype == P.FRAME:
                if GAME and index != GAME_CAM:
                    continue                            # game mode: other cameras' frames are not even unpacked
                header, jpeg = P.unpack_frame(payload)
                if slot.owner is conn_id:
                    slot.put_frame(jpeg, header, time.time())
            elif mtype == P.SYNC:
                P.send_msg(conn, P.SYNC_REPLY, P.pack_sync_reply(P.unpack_sync(payload), time.time()))
            elif mtype == P.CAMINFO:
                if slot.owner is conn_id:
                    slot.health, slot.health_time = P.parse_json(payload), time.time()
            elif mtype == P.BYE:
                break
    except (ConnectionError, socket.timeout, OSError, P.ProtocolError, ValueError) as e:
        log(f"{'cam%d' % (slot.index + 1) if slot else tag}: connection ended ({type(e).__name__}: {e})")
    finally:
        try:
            conn.close()
        except OSError:
            pass
        if slot is not None:
            with slot.lock:
                if slot.owner is conn_id:
                    slot.connected, slot.owner = False, None
            log(f"cam{slot.index + 1}: disconnected")


def ingest_loop(host, port, state, networks):
    srv = socket.create_server((host, port), backlog=16)
    log(f"waiting for camera streams on {host}:{port}")
    while True:
        conn, addr = srv.accept()
        if not allowed(addr[0], networks):
            log(f"refused connection from {addr[0]} (not in --allow)")
            conn.close()
            continue
        threading.Thread(target=handle_client, args=(conn, addr, state), daemon=True, name=f"rx-{addr[1]}").start()


# ---------------------------------------------------------------- HTTP API
class Api(BaseHTTPRequestHandler):
    state = None
    test_hooks = False
    server_version = "pose-server/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def setup(self):
        super().setup()
        try:                    # headers and body go out as two writes: without this, keep-alive clients wait 40 ms
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def do_GET(self):
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        try:
            if url.path in ("/", ""):
                self._json({"service": "pose-server", "version": VERSION,
                            "endpoints": ["/status", "/frame/<i>.jpg[?raw=1]", "/landmarks", "/stream/<i>",
                                          "POST /config", "/rig/status", "POST /rig/lens", "POST /rig/room",
                                          "POST /rig/take"]})
            elif url.path == "/status":
                self._json(self.state.status())
            elif url.path == "/landmarks":
                self._json(self.state.landmarks())
            elif len(parts) == 2 and parts[0] == "frame":
                slot = self.state.slot(int(parts[1].split(".")[0]), create=False)
                raw = "raw" in parse_qs(url.query)
                data = None
                if slot is not None:
                    with slot.lock:
                        data = slot.raw if raw else slot.annotated
                if data is None:
                    self._json({"error": "no frame yet"}, 404)
                else:
                    self._send(200, data, "image/jpeg")
            elif len(parts) == 2 and parts[0] == "stream":
                self._mjpeg(int(parts[1]), raw="raw" in parse_qs(url.query))
            elif len(parts) == 2 and parts[0] == "events":
                self._events(int(parts[1]))
            elif len(parts) == 2 and parts[0] == "ws":
                self._ws_events(int(parts[1]))
            elif url.path == "/events3d":
                self._events3d()
            elif url.path == "/game/status":
                self._json(self._game_status())
            elif url.path == "/game/players":
                self._json(PLAYERS.players())
            elif url.path == "/game/leaderboard":
                self._json(PLAYERS.leaderboard(int(parse_qs(url.query).get("n", ["10"])[0])))
            elif url.path == "/game/videos":
                self._json(PLAYERS.videos(parse_qs(url.query).get("player", [""])[0]))
            elif parts[:2] == ["game", "video"] and len(parts) == 4:
                self._send_file(PLAYERS.video_path(url.path), "video/webm")
            elif url.path == "/game/audio":
                self._json(CLIPS.list())
            elif url.path == "/game/songs":
                self._json(CLIPS.songs(os.path.join(WEB_DIR, "game", "songs.json")))
            elif parts[:2] == ["game", "audio"] and len(parts) == 3:
                self._send_file(*CLIPS.path(unquote(parts[2])))
            elif url.path in ("/play", "/play/"):
                self.send_response(302)
                self.send_header("Location", "/static/play/index.html" + (f"?{url.query}" if url.query else ""))
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path == "/engines":
                from engines import gpu_engines
                self._json({"engines": MANAGER.status(), "current": self.state.config.get()["engine"],
                            "gpu": gpu_engines.gpu_info()})
            elif url.path == "/lab/status":
                self._json(LAB.status())
            elif len(parts) == 3 and parts[:2] == ["lab", "stream"]:
                self._lab_mjpeg(parts[2])
            elif parts[:2] == ["lab", "replay"] and len(parts) in (2, 3):
                self._lab_replay(parts[2] if len(parts) == 3 else "grid")
            elif url.path == "/rig":
                self._json(self.state.rig.public())
            elif url.path == "/rig/status":
                self._json(self.state.rig.status())
            elif url.path == "/rig/preview":
                job = self.state.rig.room_job
                pv = job.preview() if job else None
                self._json(pv if pv else {"error": "no solved room calibration to preview"}, 200 if pv else 404)
            elif url.path == "/rig/lens.mjpg":
                self._lens_mjpeg()
            elif url.path == "/rig/lens.jpg":
                job = self.state.rig.lens_job
                if job is None or job.view_jpeg is None:
                    self._json({"error": "no lens capture running"}, 404)
                else:
                    self._send(200, job.view_jpeg, "image/jpeg")
            elif url.path == "/rig/board.png":
                page = parse_qs(url.query).get("page", ["a4"])[0]
                self._send(200, rig_mod.mv.board_png(page="screen" if page == "screen" else "a4"), "image/png")
            elif parts and parts[0] == "static":
                self._static("/".join(parts[1:]))
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            self._json({"error": str(e)}, 400)

    def do_POST(self):
        path = urlparse(self.path).path
        if path in GAME_POSTS:
            return self._game_post(path)
        handlers = {"/config": self._post_config, "/lab": self._post_lab, "/rig/lens": self.state.rig.lens_command,
                    "/rig/room": self.state.rig.room_command, "/rig/take": self.state.rig.take_command}
        if self.test_hooks:
            handlers["/debug/result"] = self._post_debug_result
        if path not in handlers:
            self._json({"error": "not found"}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            self._json(handlers[path](body))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            self._json({"error": f"{type(e).__name__}: {e}" if isinstance(e, (KeyError, TypeError)) else str(e)}, 400)

    def _game_post(self, path):
        """POST /game/result, /game/import, /game/record, /game/video/delete (JSON) and /game/upload (a WebM)."""
        try:
            n = int(self.headers.get("Content-Length", 0))
            if path == "/game/upload":
                self.connection.settimeout(60)        # a stalled upload must not hold a thread for good
                self._json(PLAYERS.upload(parse_qs(urlparse(self.path).query), self.rfile, n))
                return
            body = json.loads(self.rfile.read(n) or b"{}")
            fn = {"/game/result": PLAYERS.result, "/game/import": PLAYERS.import_rounds, "/game/record": PLAYERS.record,
                  "/game/video/delete": PLAYERS.delete_video, "/game/songs": CLIPS.save_song}[path]
            self._json(fn(body))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError, TimeoutError) as e:
            self._json({"error": str(e) or type(e).__name__}, 400)

    def _send_file(self, path, ctype):
        """A file with HTTP Range support (a <video> seeks with ranges)."""
        if not os.path.isfile(path):
            self._json({"error": "not found"}, 404)
            return
        size = os.path.getsize(path)
        rng = self.headers.get("Range", "")
        start, end = 0, size - 1
        m = __import__("re").match(r"bytes=(\d*)-(\d*)", rng)
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                # an open range ("bytes=N-", how <video> asks) gets 2 MB: the request ends and frees its connection.
                # Sending the whole rest let the browser park the connection half-read; with a few videos on a page
                # that used up its 6 connections to this port, and later requests (an upload, a list) waited forever
                end = int(m.group(2)) if m.group(2) else min(size - 1, start + (2 << 20) - 1)
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
        length = max(0, end - start + 1)
        self.send_response(206 if m and (m.group(1) or m.group(2)) else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if m and (m.group(1) or m.group(2)):
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        with open(path, "rb") as f:                   # in pieces: a long video is not read into memory at once
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _post_lab(self, body):
        if GAME:
            raise ValueError("the engine lab is off in game mode (--game): restart the server without --game to compare")
        return LAB.command(body)

    def _game_status(self):
        """What the dance-game page shows: the mode, the engine, the camera's rates and delays, the GPU."""
        st = self.state.status()
        cams = {c["index"]: c for c in st["cameras"]}
        c = cams.get(GAME_CAM if GAME else min(cams) if cams else 0) or {}
        eng = st["config"]["engine"]
        gpu = None
        try:
            if eng != "mediapipe" and MANAGER.get(eng) is not None:
                from engines import gpu_engines
                gpu = gpu_engines.gpu_info().get("device")
        except Exception:
            pass
        return {"version": VERSION, "public_name": os.environ.get("GROOVE_PUBLIC_NAME", ""), "game": GAME, "camera": c.get("index", GAME_CAM), "engine": eng,
                "engine_state": "ready" if eng == "mediapipe" else MANAGER.state.get(eng, "not loaded"),
                "active": c.get("landmarker", ""), "gpu": gpu, "connected": bool(c.get("connected")),
                "fps_in": c.get("fps_in"), "fps_pose": c.get("fps_pose"), "infer_ms": c.get("infer_ms"),
                "decode_ms": c.get("decode_ms"), "net_ms": c.get("net_ms"), "wait_ms": c.get("wait_ms"),
                "total_ms": c.get("total_ms"), "people": c.get("people"), "width": c.get("width"),
                "height": c.get("height"), "others": [i for i in cams if i != c.get("index")]}

    def _post_config(self, changes):
        cfg = self.state.config.update(changes)
        log(f"settings changed: {changes}")
        return {"config": cfg}

    def _post_debug_result(self, body):
        """Test hook (--test-hooks): inject one camera's pose result as if the worker had made it."""
        index = int(body["camera"])
        slot = self.state.slot(index)
        now = time.time()
        with slot.lock:
            slot.serial = str(body.get("serial", slot.serial or f"TEST{index + 1}"))
            slot.connected, slot.last_frame_time = True, now
        image = body.get("image")
        poses = [{"image": image, "world": body.get("world") or []}] if image else []
        result = {"camera": index + 1, "serial": slot.serial, "frame_id": 0, "camera_ts_ns": 0,
                  "capture_time": float(body.get("capture_time", now)), "receive_time": now, "done_time": now,
                  "width": int(body.get("width", 640)), "height": int(body.get("height", 480)),
                  "decode_ms": 0, "infer_ms": 0, "draw_ms": 0, "total_ms": 0, "model": "test", "poses": poses}
        publish(slot, result, None, None, self.state.rig)
        return {"ok": True, "seq": result["seq"]}

    def _mjpeg(self, index, raw=False):
        """Push every new frame of camera `index` as it is produced (multipart JPEG), until the viewer leaves."""
        slot = self.state.slot(index, create=False)
        if slot is None:
            self._json({"error": "no such camera yet"}, 404)
            return
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seen = -1
        with slot.lock:
            slot.viewers += 1
        try:
            while True:
                with slot.lock:
                    slot.new_result.wait_for(lambda: slot.result_seq != seen, timeout=2.0)
                    fresh = slot.result_seq != seen
                    seen = slot.result_seq
                    data = slot.raw if raw else slot.annotated
                if not fresh or data is None:          # nothing new (or a result without a picture)
                    if self._client_gone():
                        return
                    if not fresh:
                        continue
                    time.sleep(0.01)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data)
                                 + data + b"\r\n")
                self.wfile.flush()
                slot.streamed.add(len(data))
        finally:
            with slot.lock:
                slot.viewers -= 1

    def _mjpeg_head(self):
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _mjpeg_part(self, data):
        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data) + data + b"\r\n")
        self.wfile.flush()

    def _lab_mjpeg(self, key):
        """The lab's live view of one engine (its skeleton on the camera frames; key "grid": all of them tiled),
        until the viewer leaves. The grid is sent at most 15 times a second."""
        self._mjpeg_head()
        seen = 0
        while True:
            if key == "grid":
                seq, data = LAB.next_grid(seen)
                time.sleep(0.06)
            else:
                seq, data = LAB.next_frame(key, seen)
            if seq == seen or data is None:
                if self._client_gone():
                    return
                continue
            seen = seq
            self._mjpeg_part(data)

    def _lab_replay(self, key):
        """The benchmark clip with every engine's result (key "grid": all engines tiled), looping."""
        self._mjpeg_head()
        i = 0
        while True:
            frames = LAB.replay_frames(key)
            if not frames:
                if self._client_gone():
                    return
                time.sleep(0.5)
                continue
            self._mjpeg_part(frames[i % len(frames)])
            i += 1
            time.sleep(1.0 / LAB.replay_fps)

    def _events(self, index):
        """Server-Sent Events: each new pose result of camera `index` as one JSON message (about 2-4 KB)."""
        slot = self.state.slot(index, create=False)
        if slot is None:
            self._json({"error": "no such camera yet"}, 404)
            return
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seen = -1
        while True:
            with slot.lock:
                slot.new_result.wait_for(lambda: slot.result_seq != seen, timeout=2.0)
                result = slot.result if slot.result_seq != seen else None
                seen = slot.result_seq
            if result is None:
                self.wfile.write(b": keep-alive\n\n")
            else:
                self.wfile.write(b"data: " + _sse_payload(result).encode("utf-8") + b"\n\n")
            self.wfile.flush()

    def _ws_events(self, index):
        """WebSocket: each new pose result of camera `index` as one text message (the /events JSON). A ping every
        2 s while there is nothing new; the loop ends when the browser has gone (a write fails)."""
        slot = self.state.slot(index, create=False)
        key = self.headers.get("Sec-WebSocket-Key")
        if slot is None or not key or "websocket" not in (self.headers.get("Upgrade") or "").lower():
            self._json({"error": "no such camera yet" if slot is None else "WebSocket upgrade expected"}, 404 if slot is None else 400)
            return
        accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.close_connection = True
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        seen = -1
        while True:
            with slot.lock:
                slot.new_result.wait_for(lambda: slot.result_seq != seen, timeout=2.0)
                result = slot.result if slot.result_seq != seen else None
                seen = slot.result_seq
            if result is None:
                self.wfile.write(b"\x89\x00")              # ping
            else:
                data = _sse_payload(result).encode("utf-8")
                n = len(data)
                head = bytes([0x81, n]) if n < 126 else (bytes([0x81, 126]) + n.to_bytes(2, "big") if n < 65536
                                                          else bytes([0x81, 127]) + n.to_bytes(8, "big"))
                self.wfile.write(head + data)
            self.wfile.flush()

    def _client_gone(self):
        """True if the browser has closed the connection (checked while there is nothing to send)."""
        try:
            return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True

    def _events3d(self):
        """Server-Sent Events: each new triangulated 3D pose as one JSON message (about 1.5 KB)."""
        rig = self.state.rig
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seen = -1
        while True:
            with rig.new_3d:
                rig.new_3d.wait_for(lambda: rig.seq3d != seen, timeout=2.0)
                res = rig.result3d if rig.seq3d != seen else None
                seen = rig.seq3d
            if res is None:
                self.wfile.write(b": keep-alive\n\n")
            else:
                self.wfile.write(b"data: " + json.dumps(res, separators=(",", ":")).encode("utf-8") + b"\n\n")
            self.wfile.flush()

    def _lens_mjpeg(self):
        rig = self.state.rig
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        seen, job = -1, None
        while True:
            job = rig.lens_job
            if job is None:
                if self._client_gone():
                    return
                time.sleep(0.5)
                continue
            with job.cond:
                job.cond.wait_for(lambda: job.view_seq != seen, timeout=2.0)
                data = job.view_jpeg if job.view_seq != seen else None
                seen = job.view_seq
            if data is None:
                if self._client_gone():
                    return
                continue
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data)
                             + data + b"\r\n")
            self.wfile.flush()

    def _static(self, rel):
        rel = unquote(rel)                          # file names with spaces come as %20
        path = os.path.realpath(os.path.join(WEB_DIR, rel))
        ext = os.path.splitext(path)[1].lower()
        if not path.startswith(WEB_DIR + os.sep) or ext not in STATIC_TYPES or not os.path.isfile(path):
            self._json({"error": "not found"}, 404)
            return
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", STATIC_TYPES[ext])
        self.send_header("Content-Length", str(len(body)))
        # libraries and models rarely change; the avatar code is checked on every load
        fixed = rel.startswith(("vendor/", "avatars/"))
        self.send_header("Cache-Control", "public, max-age=86400" if fixed else "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


def _sse_payload(r):
    # t: when the pose was ready, tc: when the frame was captured (both server clock; t - tc = the pose's age)
    return json.dumps({"camera": r["camera"], "seq": r["seq"], "frame_id": r["frame_id"], "t": r["done_time"],
                       "tc": r.get("capture_time", r["done_time"]), "w": r["width"], "h": r["height"],
                       "poses": r["poses"]}, separators=(",", ":"))


class StreamOnly(Api):
    """Read-only server for browsers on the LAN: video and single frames, no settings."""

    READ_ONLY = ("/events3d", "/rig", "/rig/status", "/rig/preview", "/rig/lens.mjpg", "/rig/lens.jpg",
                 "/rig/board.png")

    def do_GET(self):
        path = urlparse(self.path).path
        parts = [p for p in path.split("/") if p]
        if ((len(parts) == 2 and parts[0] in ("stream", "frame", "events", "ws")) or (parts and parts[0] == "static")
                or path in self.READ_ONLY or (parts[:2] in (["lab", "stream"], ["lab", "replay"], ["lab", "status"]))
                or path in ("/engines", "/game/status", "/play", "/play/", "/game/players", "/game/leaderboard",
                            "/game/videos", "/game/audio", "/game/songs") or parts[:2] in (["game", "video"], ["game", "audio"])):
            return super().do_GET()
        self._json({"error": "not found (this port serves /stream, /frame, /events, /events3d, /rig and /static only)"},
                   404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path in GAME_POSTS:                  # the dance game's results, imports and recordings only
            return self._game_post(path)
        self._json({"error": "read-only port"}, 405)


class Server(ThreadingHTTPServer):
    """A browser that leaves (closed tab, dropped keep-alive) is not an error worth a traceback."""
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def main():
    p = argparse.ArgumentParser(description="MediaPipe pose server for the avatar POC")
    p.add_argument("--ingest-host", default="0.0.0.0")
    p.add_argument("--ingest-port", type=int, default=P.DEFAULT_PORT)
    p.add_argument("--api-host", default="127.0.0.1", help="127.0.0.1 = only the UI in this container can call it")
    p.add_argument("--api-port", type=int, default=8521)
    p.add_argument("--stream-host", default="0.0.0.0", help="read-only video for browsers on the LAN")
    p.add_argument("--stream-port", type=int, default=8522, help="0 = no read-only video server")
    p.add_argument("--video-port", type=int, default=None,
                   help="the same read-only routes again, for the endless MJPEG pictures (default: --stream-port + 1, "
                        "which is where the pages look; 0 = none)")
    p.add_argument("--allow", default="", help="comma-separated IPs or networks allowed to send frames (default: any)")
    p.add_argument("--model", default=DEFAULT_CONFIG["model"], choices=["lite", "full", "heavy"])
    p.add_argument("--delegate", default=DEFAULT_CONFIG["delegate"], choices=["cpu", "gpu"])
    p.add_argument("--num-poses", type=int, default=DEFAULT_CONFIG["num_poses"])
    p.add_argument("--game", action="store_true",
                   help="realtime dance-game mode: one camera (--cam), one GPU engine (default nlf) loaded at start, "
                        "frames decoded on the GPU, no skeleton drawing, no engine lab")
    p.add_argument("--cam", type=int, default=0, help="the camera (0-based) used in --game mode")
    p.add_argument("--engine", default=None, choices=eng_mod.ORDER,
                   help="pose engine at start (the UI can change it); GPU engines need their files in <models>/engines")
    p.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"),
                   help="calibrations and recorded 3D takes (default: data/ in the repo, not in git)")
    p.add_argument("--test-hooks", action="store_true", help="testing: allow POST /debug/result on the API port")
    args = p.parse_args()

    networks = [ipaddress.ip_network(x.strip(), strict=False) for x in args.allow.split(",") if x.strip()]
    try:                            # `kill -USR1 <pid>` prints every thread's stack (diagnosing a stall)
        import faulthandler
        import signal
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except (ImportError, AttributeError, ValueError):
        pass
    global MANAGER, LAB, GAME, GAME_CAM, PLAYERS, CLIPS
    GAME, GAME_CAM = args.game, args.cam
    if args.engine is None:
        args.engine = "nlf" if GAME else DEFAULT_CONFIG["engine"]
    MANAGER = eng_mod.Manager(log)
    config = Config(DEFAULT_CONFIG)
    config.update({"model": args.model, "delegate": args.delegate, "num_poses": args.num_poses})
    if args.engine != "mediapipe":
        config.update({"engine": args.engine})          # starts loading it now, before any camera connects
    if GAME:
        config.update({"smooth": 0.3, "draw3d": False})  # less smoothing lag for the game; no 3D overlay drawing
        if args.num_poses == DEFAULT_CONFIG["num_poses"]:
            config.update({"num_poses": 3})               # the MediaPipe stand-in sees up to 3 people: the central one plays
        log(f"GAME MODE: camera {GAME_CAM + 1} only, engine {args.engine} (GPU), no drawing, no lab")
    state = State(config, args.ingest_port)
    data_dir = os.path.realpath(args.data_dir)
    state.rig = rig_mod.Rig(state, data_dir, log)
    LAB = lab_mod.Lab(state, MANAGER, build_landmarker, extract_poses, data_dir, log)
    PLAYERS = players_mod.Players(data_dir, state, log, game_cam=lambda: GAME_CAM)
    CLIPS = clips_mod.Clips(data_dir, os.path.join(WEB_DIR, "game", "hooks.json"), log)
    Api.test_hooks = args.test_hooks
    log(f"pose server {VERSION}  mediapipe {mp.__version__}  opencv {cv2.__version__}  models in {MODEL_DIR}")
    log(f"rig data in {data_dir}: {len(state.rig.lenses)} lens calibration(s), room calibration "
        f"{'loaded (' + str(len(state.rig.room['cameras'])) + ' cameras)' if state.rig.room else 'not done yet'}")
    threading.Thread(target=ingest_loop, args=(args.ingest_host, args.ingest_port, state, networks),
                     daemon=True, name="ingest").start()
    Api.state = state
    if args.stream_port:
        streamd = Server((args.stream_host, args.stream_port), StreamOnly)
        streamd.daemon_threads = True
        threading.Thread(target=streamd.serve_forever, daemon=True, name="stream").start()
        log(f"video for browsers on http://{args.stream_host}:{args.stream_port}/stream/<i>  (read-only)")
    if args.video_port is None:
        args.video_port = args.stream_port + 1 if args.stream_port else 0
    if args.video_port:
        videod = Server((args.stream_host, args.video_port), StreamOnly)
        videod.daemon_threads = True
        threading.Thread(target=videod.serve_forever, daemon=True, name="video").start()
        log(f"MJPEG pictures for pages on http://{args.stream_host}:{args.video_port}/stream/<i>  (read-only)")
    httpd = Server((args.api_host, args.api_port), Api)
    httpd.daemon_threads = True
    log(f"HTTP API on http://{args.api_host}:{args.api_port}  (status: /status)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("stopping")
    return 0


if __name__ == "__main__":
    sys.exit(main())
