"""
Stand-in for the Basler capture client: streams an image or a video file as N cameras, using the same
protocol. Needs only OpenCV and NumPy, so it runs inside the container (no cameras, no pypylon).

    python tests/fake_client.py --image /tmp/person.jpg --cams 4 --fps 30 --duration 10
    python tests/fake_client.py --video clip.mp4 --server 127.0.0.1 --port 9870
"""
import argparse
import os
import socket
import sys
import threading
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import protocol as P  # noqa: E402


def stream_camera(index, frames, args, stats, halt):
    sock = socket.create_connection((args.server, args.port), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    P.send_json(sock, P.HELLO, {"cam_index": index, "serial": f"FAKE{index + 1:04d}", "model": "fake-client",
                                "host": socket.gethostname(), "client_version": "fake", "fps": args.fps,
                                "size": "file", "quality": args.quality, "sync": False})
    mtype, _ = P.recv_msg(sock)
    assert mtype == P.WELCOME, mtype
    t0 = time.time()
    P.send_msg(sock, P.SYNC, P.pack_sync(t0))
    _, payload = P.recv_msg(sock)
    t1 = time.time()
    offset = P.unpack_sync_reply(payload)[1] - (t0 + t1) / 2
    encoded = []
    for f in frames:
        ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        encoded.append((jpg.tobytes(), f.shape[1], f.shape[0]))
    period, nxt, k = 1.0 / args.fps, time.perf_counter(), 0
    usb = "USB 2" if index + 1 in args.usb2 else "USB 3"
    health = {"state": "live", "message": "", "usb": usb, "link_mb_s": 60 if usb == "USB 2" else 500,
              "grab_fps": args.fps, "grab_errors": 0, "grab_errors_per_s": 0.0, "client_version": "fake"}
    while not halt.is_set():
        if k % int(2 * args.fps) == 0:                 # health report every 2 s, like the real client
            P.send_json(sock, P.CAMINFO, health)
        jpg, w, h = encoded[k % len(encoded)]
        now = time.time()
        frame_id = 2 ** 64 - 1 if getattr(args, "no_block_id", False) else k    # like cameras that give no block ID
        P.send_msg(sock, P.FRAME, P.pack_frame(jpg, frame_id, int(now * 1e9), now + offset, now + offset, 0.0, 0, w, h))
        stats[index] = k = k + 1
        nxt += period
        delay = nxt - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    P.send_msg(sock, P.BYE)
    sock.close()


def load_frames(args):
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"cannot read {args.image}")
        return [img]
    cap = cv2.VideoCapture(args.video)
    frames = []
    while len(frames) < args.max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        raise SystemExit(f"cannot read {args.video}")
    return frames


def run(args):
    frames = load_frames(args)
    if args.width:
        frames = [cv2.resize(f, (args.width, round(f.shape[0] * args.width / f.shape[1]))) for f in frames]
    halt, stats = threading.Event(), {}
    threads = [threading.Thread(target=stream_camera, args=(i, frames, args, stats, halt), daemon=True)
               for i in range(args.cams)]
    for t in threads:
        t.start()
    t_end = time.time() + args.duration if args.duration else None
    try:
        while t_end is None or time.time() < t_end:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    halt.set()
    for t in threads:
        t.join(timeout=2)
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description="Fake camera client for testing the pose server")
    p.add_argument("--server", default="127.0.0.1")
    p.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--video")
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--width", type=int, default=640, help="resize frames to this width (0 = keep)")
    p.add_argument("--cams", type=int, default=4)
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--quality", type=int, default=85)
    p.add_argument("--duration", type=float, default=0, help="seconds (0 = until Ctrl+C)")
    p.add_argument("--usb2", type=int, nargs="*", default=[], help="cameras (1-based) to report as USB 2")
    p.add_argument("--no-block-id", action="store_true", help="send frame id 2**64-1 on every frame, as some cameras do")
    args = p.parse_args(argv)
    stats = run(args)
    print("frames sent per camera:", stats)


if __name__ == "__main__":
    main()
