"""
Stream one ordinary camera (a USB webcam, a video file or a stream URL) to the Groove Match pose server, with the same
protocol as the Basler client (client/basler_stream.py). Needs only OpenCV and NumPy:

    pip install opencv-python numpy
    python client/webcam_stream.py --server gpu-host                 the first webcam (index 0)
    python client/webcam_stream.py --server gpu-host --source 1      another webcam
    python client/webcam_stream.py --server gpu-host --source clip.mp4 --loop

Only the newest frame is ever sent (a slow link drops frames instead of queueing them), the clocks are aligned at
connect and every 5 s (the game measures the delay), and the connection is opened again when it drops. Put the camera
2.5 to 3.5 m in front of the dancer, at chest height, whole body in view.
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

VERSION = "webcam-1.0"


class Grabber(threading.Thread):
    """Reads the camera as fast as it delivers; keeps only the newest frame."""

    def __init__(self, source, width, height, fps, loop):
        super().__init__(daemon=True)
        self.src = int(source) if str(source).isdigit() else source
        self.cap = cv2.VideoCapture(self.src)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera/video {source!r}")
        self.loop, self.file = loop, not isinstance(self.src, int) and os.path.isfile(str(self.src))
        self.delay = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30) if self.file else 0.0
        self.lock, self.frame, self.seq, self.errors = threading.Lock(), None, 0, 0

    def run(self):
        while True:
            ok, f = self.cap.read()
            t = time.time()
            if not ok:
                if self.file and self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.errors += 1
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame, self.seq = (f, t), self.seq + 1
            if self.delay:
                time.sleep(self.delay)                  # a file plays at its own rate


def sync(sock):
    t0 = time.time()
    P.send_msg(sock, P.SYNC, P.pack_sync(t0))
    _, payload = P.recv_msg(sock)
    t1 = time.time()
    return P.unpack_sync_reply(payload)[1] - (t0 + t1) / 2


def stream(args, grab):
    sock = socket.create_connection((args.server, args.port), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    w, h = int(grab.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(grab.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    P.send_json(sock, P.HELLO, {"cam_index": args.cam_index, "serial": f"WEBCAM{args.cam_index + 1}", "model": "webcam",
                                "host": socket.gethostname(), "client_version": VERSION, "fps": args.fps,
                                "size": f"{w}x{h}", "quality": args.quality, "sync": False})
    mtype, _ = P.recv_msg(sock)
    if mtype != P.WELCOME:
        raise ConnectionError(f"server answered {P.NAMES.get(mtype, mtype)}")
    offset, last_sync, sent, seen, t_stat = sync(sock), time.time(), 0, -1, time.time()
    period, nxt = 1.0 / args.fps, time.perf_counter()
    print(f"streaming {w}x{h} to {args.server}:{args.port} as camera {args.cam_index + 1}", flush=True)
    while True:
        with grab.lock:
            fr, seq = grab.frame, grab.seq
        if fr is not None and seq != seen:
            seen = seq
            img, t_cap = fr
            if args.width and img.shape[1] > args.width:
                img = cv2.resize(img, (args.width, round(img.shape[0] * args.width / img.shape[1])), interpolation=cv2.INTER_AREA)
            t0 = time.perf_counter()
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            enc_ms = (time.perf_counter() - t0) * 1000
            now = time.time()
            if ok:
                P.send_msg(sock, P.FRAME, P.pack_frame(jpg.tobytes(), seq, int(t_cap * 1e9), t_cap + offset, now + offset,
                                                       enc_ms, 0, img.shape[1], img.shape[0]))
                sent += 1
        if time.time() - last_sync > 5:
            P.send_json(sock, P.CAMINFO, {"state": "live", "message": "", "usb": "", "grab_fps": args.fps,
                                          "grab_errors": grab.errors, "grab_errors_per_s": 0.0, "client_version": VERSION})
            offset, last_sync = sync(sock), time.time()
        if time.time() - t_stat >= args.stats_every:
            print(f"{sent / (time.time() - t_stat):5.1f} fps sent", flush=True)
            sent, t_stat = 0, time.time()
        nxt += period
        d = nxt - time.perf_counter()
        if d > 0:
            time.sleep(d)
        else:
            nxt = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default=os.environ.get("GROOVE_SERVER", "localhost"), help="the pose server (GPU machine)")
    p.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    p.add_argument("--source", default="0", help="webcam index, video file or stream URL (default 0)")
    p.add_argument("--cam-index", type=int, default=0, help="camera number on the server, 0-based (the game uses 0)")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--width", type=int, default=1280, help="ask the camera for this width and send at most this wide")
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--quality", type=int, default=85, help="JPEG quality")
    p.add_argument("--loop", action="store_true", help="a video file: play it again and again")
    p.add_argument("--stats-every", type=float, default=5.0)
    args = p.parse_args()
    grab = Grabber(args.source, args.width, args.height, args.fps, args.loop)
    grab.start()
    while True:
        try:
            stream(args, grab)
        except (OSError, ConnectionError, P.ProtocolError) as e:
            print(f"connection lost ({e}); trying again in 2 s", flush=True)
            time.sleep(2)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
