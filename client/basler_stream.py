"""
Basler capture client for the avatar POC (runs on the Windows PC the cameras are plugged into).

Grabs every connected Basler camera, JPEG-encodes the newest frame and streams it to the pose server in the
groove-match container on the GPU server, over one TCP connection per camera. Only the newest frame is ever sent:
if the network or the server is slower than the camera, older frames are skipped, so the delay cannot grow.

    run_client.bat                            all cameras, 30 fps, half-size 640x480 frames, to --server
    run_client.bat --size full                full-size 1280x960 frames (about 3x the network load)
    run_client.bat --fps 54                   full sensor rate of the daA1280-54uc
    run_client.bat --free-run                 let each camera run on its own clock (default with 2+ cameras:
                                              all cameras are software-triggered at the same moment, for 3D)
    run_client.bat --emulate 4                no hardware: 4 pylon emulated cameras (test pattern)
    run_client.bat --duration 20              testing: stop after 20 s and print a JSON summary

Camera settings (pixel format, exposure limit for the frame rate, USB bandwidth share, software sync) are the
same as in the Basler-MultiCam-Viewer project, where they were measured on these cameras.
Stop with Ctrl+C.
"""
import argparse
import json
import os
import socket
import sys
import threading
import time

CLIENT_VERSION = "0.3.1"
RESYNC_S = 5.0     # re-measure the clock offset this often: this PC's clock drifted ~35 ms in 30 min (14 Dec)
HEALTH_S = 2.0     # send the camera's health (USB link, grab rate, errors) to the server this often
STALL_S = 5.0      # a camera with no good frame for this long (while it keeps failing) is closed and opened again
USB3_MIN_BPS = 200e6   # DeviceLinkSpeed in bytes/s: USB 3 SuperSpeed ~500e6, USB 2 High-Speed ~60e6
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import protocol as P  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Stream Basler cameras to the avatar-POC pose server.")
    p.add_argument("--server", default=os.environ.get("GROOVE_SERVER", "localhost"), help="pose server address (the GPU server; default $GROOVE_SERVER or localhost)")
    p.add_argument("--port", type=int, default=P.DEFAULT_PORT)
    p.add_argument("--fps", type=float, default=30.0, help="frames per second per camera (daA1280-54uc max 54)")
    p.add_argument("--size", default="half", choices=["half", "full"],
                   help="half: 640x480 (cheap colour from each 2x2 Bayer cell); full: 1280x960 demosaiced")
    p.add_argument("--quality", type=int, default=85, help="JPEG quality 50-95")
    p.add_argument("--max-cams", type=int, default=0, help="use at most N cameras (0 = all found)")
    p.add_argument("--serials", default="", help="comma-separated serial numbers, in camera order 1, 2, 3 ...")
    p.add_argument("--sync", dest="sync", action="store_true", default=None,
                   help="software trigger: all cameras expose together (default when 2+ cameras are used)")
    p.add_argument("--free-run", dest="sync", action="store_false",
                   help="each camera on its own clock (the 3D pose then interpolates between their frames)")
    p.add_argument("--usb-budget", type=float, default=350.0, help="USB MB/s shared by the cameras on one hub")
    p.add_argument("--no-auto", action="store_true", help="keep exposure / gain / white balance stored in the camera")
    p.add_argument("--emulate", type=int, default=0, help="use N pylon emulated cameras instead of hardware")
    p.add_argument("--stats-every", type=float, default=2.0, help="seconds between status lines")
    p.add_argument("--duration", type=float, default=0, help="testing: run N seconds, print a JSON summary, exit")
    p.add_argument("--allow-sleep", action="store_true",
                   help="let Windows go idle (it then switches the USB cameras off; by default the PC is kept awake)")
    return p.parse_args()


ARGS = parse_args()
if ARGS.emulate:
    os.environ["PYLON_CAMEMU"] = str(ARGS.emulate)   # must be set before pylon loads

import cv2  # noqa: E402
from pypylon import genicam, pylon  # noqa: E402

cv2.setNumThreads(1)

# GenICam names a Bayer pattern by its top-left 2x2 cell; OpenCV by the cell one row and column further in.
BAYER_TO_BGR = {"BayerRG8": cv2.COLOR_BayerBG2BGR, "BayerBG8": cv2.COLOR_BayerRG2BGR,
                "BayerGR8": cv2.COLOR_BayerGB2BGR, "BayerGB8": cv2.COLOR_BayerGR2BGR}
# (row, col) of the R, G, G, B pixels inside each 2x2 Bayer cell, for the half-size path.
BAYER_CELLS = {"BayerRG8": ((0, 0), (0, 1), (1, 0), (1, 1)), "BayerBG8": ((1, 1), (0, 1), (1, 0), (0, 0)),
               "BayerGR8": ((0, 1), (0, 0), (1, 1), (1, 0)), "BayerGB8": ((1, 0), (0, 0), (1, 1), (0, 1))}
PREFERRED_FORMATS = ("BayerRG8", "BayerGR8", "BayerBG8", "BayerGB8", "Mono8")
PYLON_LOCK = threading.Lock()


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


# ---------------------------------------------------------------- camera settings (from Basler-MultiCam-Viewer)
def try_set(cam, name, value):
    try:
        node = cam.GetNodeMap().GetNode(name)
        if node is None or not genicam.IsWritable(node):
            return False
        feat = getattr(cam, name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and hasattr(feat, "Max"):
            value = min(max(value, feat.Min), feat.Max)
            if isinstance(feat, genicam.IInteger):
                inc = feat.Inc or 1
                value = int(feat.Min + ((int(value) - feat.Min) // inc) * inc)
        feat.Value = value
        return True
    except Exception:
        return False


def try_get(cam, *names):
    for name in names:
        try:
            node = cam.GetNodeMap().GetNode(name)
            if node is not None and genicam.IsReadable(node):
                return getattr(cam, name).Value
        except Exception:
            pass
    return None


def configure(cam, args, n_cams):
    if args.emulate:
        try_set(cam, "Width", 1280)
        try_set(cam, "Height", 960)
    formats = list(cam.PixelFormat.Symbolics)
    fmt = next((f for f in PREFERRED_FORMATS if f in formats), None)
    if fmt:
        try_set(cam, "PixelFormat", fmt)
    try_set(cam, "TriggerSelector", "FrameStart")
    if args.sync:
        try_set(cam, "TriggerMode", "On")
        try_set(cam, "TriggerSource", "Software")
        try_set(cam, "AcquisitionFrameRateEnable", False)
        try_set(cam, "AcquisitionFrameRate", 1e9) or try_set(cam, "AcquisitionFrameRateAbs", 1e9)
    else:
        try_set(cam, "TriggerMode", "Off")
        try_set(cam, "AcquisitionFrameRateEnable", True)
        try_set(cam, "AcquisitionFrameRate", float(args.fps)) or try_set(cam, "AcquisitionFrameRateAbs", float(args.fps))
    try_set(cam, "DeviceLinkThroughputLimitMode", "On")
    try_set(cam, "DeviceLinkThroughputLimit", int(args.usb_budget * 1e6 / max(1, n_cams)))
    # Triggered cameras need 10% headroom or triggers land while the camera is busy (measured: 24 fps instead of 30).
    needed_fps = args.fps * (1.10 if args.sync else 0.999)
    if args.no_auto:
        return None
    max_exposure = limit_exposure_for_fps(cam, needed_fps)
    for feat in ("ExposureAuto", "GainAuto", "BalanceWhiteAuto"):
        try_set(cam, feat, "Continuous")
    return max_exposure


def limit_exposure_for_fps(cam, needed_fps):
    """Longest exposure that still allows needed_fps, set as the auto-exposure upper limit (auto gain does the rest)."""
    name = "ExposureTime" if try_get(cam, "ExposureTime") is not None else "ExposureTimeAbs"
    if try_get(cam, name) is None or try_get(cam, "ResultingFrameRate", "ResultingFrameRateAbs") is None:
        return None
    try_set(cam, "ExposureAuto", "Off")
    feat = getattr(cam, name)
    lo, hi = feat.Min, min(feat.Max, 1e6 / needed_fps)
    for _ in range(14):
        mid = (lo + hi) / 2
        try_set(cam, name, mid)
        if try_get(cam, "ResultingFrameRate", "ResultingFrameRateAbs") >= needed_fps:
            lo = mid
        else:
            hi = mid
    try_set(cam, name, lo)
    try_set(cam, "AutoExposureTimeUpperLimit", lo) or try_set(cam, "AutoExposureTimeAbsUpperLimit", lo)
    return lo


def to_bgr(raw, fmt, size):
    if size == "half" and fmt in BAYER_CELLS:
        (ry, rx), (g1y, g1x), (g2y, g2x), (by, bx) = BAYER_CELLS[fmt]
        g = cv2.addWeighted(raw[g1y::2, g1x::2], 0.5, raw[g2y::2, g2x::2], 0.5, 0)
        return cv2.merge((raw[by::2, bx::2], g, raw[ry::2, rx::2]))
    if fmt in BAYER_TO_BGR:
        bgr = cv2.cvtColor(raw, BAYER_TO_BGR[fmt])
    elif raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif fmt.startswith("RGB"):
        bgr = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
    else:
        bgr = raw
    if size == "half":
        bgr = cv2.resize(bgr, (bgr.shape[1] // 2, bgr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return bgr


def usb_name(link_bps):
    if not link_bps:
        return None
    return "USB 3" if link_bps >= USB3_MIN_BPS else "USB 2"


# ---------------------------------------------------------------- one camera: grab thread + send thread
class Camera:
    def __init__(self, index, serial, model, args, n_cams):
        self.index, self.serial, self.model = index, serial, model
        self.args, self.n_cams = args, n_cams
        self.state, self.message = "connecting", ""
        self.pixel_format = ""
        self.cam = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._halt = threading.Event()
        self.latest = None            # (raw array copy, frame_id, camera_ts_ns, capture_time, skipped)
        self.grabbed = self.sent = self.replaced = self.cam_skipped = self.errors = 0
        self.bytes_sent = 0
        self.encode_ms = 0.0
        self.link = "not connected"
        self.rtt_ms = None
        self.offset = 0.0
        self.next_sync = 0.0
        self.link_bps = None          # USB link speed the camera negotiated (bytes/s)
        self.resulting_fps = None
        self._health = (0.0, 0, 0)    # (time, grabbed, errors) at the last health report
        self.offset_drift_ms = 0.0    # total correction applied by re-syncs since connecting
        threading.Thread(target=self._grab_run, daemon=True, name=f"grab{index + 1}").start()
        threading.Thread(target=self._send_run, daemon=True, name=f"send{index + 1}").start()

    def stop(self):
        self._halt.set()
        self._new.set()

    def trigger(self):
        cam = self.cam
        if cam is not None and self.state == "live":
            try:
                cam.TriggerSoftware.Execute()
            except Exception:
                pass

    # ---- grabbing
    def _grab_run(self):
        while not self._halt.is_set():
            try:
                self._open()
                self._grab_loop()
            except Exception as e:
                msg = str(e).split(" : ")[-1][:120]
                if msg != self.message:
                    log(f"cam{self.index + 1}: {msg}")
                self.state, self.message = "lost", msg
            finally:
                cam, self.cam = self.cam, None
                if cam is not None:
                    for step in (cam.StopGrabbing, cam.Close):
                        try:
                            step()
                        except Exception:
                            pass
            self._halt.wait(2.0)

    def _open(self):
        with PYLON_LOCK:
            tl = pylon.TlFactory.GetInstance()
            info = next((d for d in tl.EnumerateDevices() if d.GetSerialNumber() == self.serial), None)
            if info is None:
                raise RuntimeError("not found: check cable and hub power")
            cam = pylon.InstantCamera(tl.CreateDevice(info))
            cam.Open()
        self.cam = cam
        max_exp = configure(cam, self.args, self.n_cams)
        self.pixel_format = str(try_get(cam, "PixelFormat") or "")
        rate = self.resulting_fps = try_get(cam, "ResultingFrameRate", "ResultingFrameRateAbs")
        self.link_bps = try_get(cam, "DeviceLinkSpeed")
        usb = usb_name(self.link_bps)
        log(f"cam{self.index + 1}  {self.model}  #{self.serial}  {self.pixel_format}  "
            f"camera can do {rate if rate is None else round(rate, 1)} fps"
            + (f"  max exposure {max_exp / 1000:.1f} ms" if max_exp else "")
            + (f"  link {usb} ({self.link_bps / 1e6:.0f} MB/s)" if self.link_bps else ""))
        if usb == "USB 2":
            log(f"cam{self.index + 1}: WARNING: this camera is on a USB 2.0 link. Two USB 2 cameras cannot both send "
                f"30 fps; frames will be discarded. Push its cable fully into a USB 3 port (blue) and restart.")
        cam.MaxNumBuffer.Value = 16
        cam.OutputQueueSize.Value = 8
        cam.StartGrabbing(pylon.GrabStrategy_LatestImages)
        self.state, self.message = "live", ""

    def _grab_loop(self):
        cam = self.cam
        last_ok, errors_at_ok = time.monotonic(), self.errors
        while not self._halt.is_set() and cam.IsGrabbing():
            # Windows can switch a USB camera off and on again (idle standby): the old handle then only fails
            if time.monotonic() - last_ok > STALL_S and self.errors > errors_at_ok:
                raise RuntimeError(f"no frames for {STALL_S:.0f} s ({self.errors - errors_at_ok} failed grabs: "
                                   f"{self.message or 'no reason given'}); opening the camera again")
            res = cam.RetrieveResult(500, pylon.TimeoutHandling_Return)
            if res is None or not res.IsValid():
                if cam.IsCameraDeviceRemoved():
                    raise RuntimeError("camera disconnected")
                continue
            try:
                if res.GrabSucceeded():
                    t = time.time()
                    skipped = res.GetNumberOfSkippedImages()
                    block_id = res.GetBlockID()
                    if block_id >= 2 ** 63:                 # UINT64_MAX: the camera gave no block ID; count ourselves
                        block_id = self.grabbed + 1
                    frame = (res.GetArray().copy(), block_id, res.GetTimeStamp(), t, skipped)
                    with self._lock:
                        if self.latest is not None:
                            self.replaced += 1          # the sender had not taken the previous one yet
                        self.latest = frame
                    self.grabbed += 1
                    self.cam_skipped += skipped
                    self.message = ""
                    last_ok, errors_at_ok = time.monotonic(), self.errors
                    self._new.set()
                else:
                    self.errors += 1
                    self.message = res.GetErrorDescription()[:80]
            finally:
                res.Release()
        if not self._halt.is_set():
            raise RuntimeError("camera disconnected")

    # ---- sending
    def _connect(self):
        sock = socket.create_connection((self.args.server, self.args.port), timeout=5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024 * 1024)
        P.send_json(sock, P.HELLO, {
            "cam_index": self.index, "serial": self.serial, "model": self.model, "host": socket.gethostname(),
            "client_version": CLIENT_VERSION, "protocol": P.PROTOCOL_VERSION, "fps": self.args.fps,
            "size": self.args.size, "quality": self.args.quality, "sync": self.args.sync})
        mtype, _ = P.recv_msg(sock)
        if mtype != P.WELCOME:
            raise P.ProtocolError("server did not answer HELLO")
        self._sync(sock, 8)
        sock.settimeout(10)
        return sock

    def _sync(self, sock, rounds):
        """Clock offset to the server from the fastest of `rounds` round trips (error at most half that RTT)."""
        best = None
        for _ in range(rounds):
            t0 = time.time()
            P.send_msg(sock, P.SYNC, P.pack_sync(t0))
            mtype, payload = P.recv_msg(sock)
            t1 = time.time()
            if mtype != P.SYNC_REPLY:
                raise P.ProtocolError("bad SYNC reply")
            _, ts = P.unpack_sync_reply(payload)
            if best is None or t1 - t0 < best[0]:
                best = (t1 - t0, ts - (t0 + t1) / 2)
        old = self.offset
        self.rtt_ms, self.offset = best[0] * 1000, best[1]
        self.next_sync = time.monotonic() + RESYNC_S
        return (self.offset - old) * 1000

    def _send_health(self, sock):
        now = time.monotonic()
        t0, g0, e0 = self._health
        dt = now - t0 if t0 else 0.0
        self._health = (now, self.grabbed, self.errors)
        P.send_json(sock, P.CAMINFO, {
            "state": self.state, "message": self.message, "pixel_format": self.pixel_format,
            "usb": usb_name(self.link_bps), "link_mb_s": round(self.link_bps / 1e6) if self.link_bps else None,
            "camera_max_fps": round(self.resulting_fps, 1) if self.resulting_fps else None,
            "grab_fps": round((self.grabbed - g0) / dt, 1) if dt else None,
            "grab_errors": self.errors, "grab_errors_per_s": round((self.errors - e0) / dt, 1) if dt else None,
            "camera_skipped": self.cam_skipped, "client_skipped": self.replaced,
            "clock_offset_ms": round(self.offset * 1000, 1), "client_version": CLIENT_VERSION})

    def _send_run(self):
        while not self._halt.is_set():
            sock = None
            try:
                self.link = "connecting"
                sock = self._connect()
                self.link = "connected"
                log(f"cam{self.index + 1}: connected to {self.args.server}:{self.args.port}  "
                    f"rtt {self.rtt_ms:.1f} ms  clock offset {self.offset * 1000:+.1f} ms")
                self.offset_drift_ms = 0.0
                while not self._halt.is_set():
                    if time.monotonic() >= self.next_sync:
                        self.offset_drift_ms += self._sync(sock, 3)
                    if time.monotonic() - self._health[0] >= HEALTH_S:
                        self._send_health(sock)
                    if not self._new.wait(1.0):
                        continue
                    with self._lock:
                        frame, self.latest = self.latest, None
                        self._new.clear()
                    if frame is None:
                        continue
                    raw, block_id, cam_ts, t_cap, skipped = frame
                    t0 = time.perf_counter()
                    bgr = to_bgr(raw, self.pixel_format, self.args.size)
                    ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.args.quality])
                    enc_ms = (time.perf_counter() - t0) * 1000
                    if not ok:
                        continue
                    self.encode_ms = 0.9 * self.encode_ms + 0.1 * enc_ms if self.sent else enc_ms
                    msg = P.pack_frame(jpg, block_id, cam_ts, t_cap + self.offset, time.time() + self.offset,
                                       enc_ms, skipped, bgr.shape[1], bgr.shape[0])
                    P.send_msg(sock, P.FRAME, msg)
                    self.sent += 1
                    self.bytes_sent += len(msg)
                try:
                    P.send_msg(sock, P.BYE)
                except OSError:
                    pass
            except (OSError, P.ProtocolError) as e:
                if self.link != "server unreachable":
                    log(f"cam{self.index + 1}: {self.args.server}:{self.args.port} - {type(e).__name__}: {e}")
                self.link = "server unreachable"
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            self._halt.wait(2.0)


# ---------------------------------------------------------------- main
def find_cameras(args):
    tl = pylon.TlFactory.GetInstance()
    infos = [d for d in tl.EnumerateDevices() if (d.GetDeviceClass() == "BaslerCamEmu") == bool(args.emulate)]
    by_serial = {d.GetSerialNumber(): d for d in infos}
    if args.serials:
        order = [s.strip() for s in args.serials.split(",") if s.strip()]
        missing = [s for s in order if s not in by_serial]
        if missing:
            log("not connected:", ", ".join(missing))
        order = [s for s in order if s in by_serial]
    else:
        order = sorted(by_serial)
    if args.max_cams > 0:
        order = order[:args.max_cams]
    return [(s, by_serial[s].GetModelName()) for s in order]


def windows_tweaks(keep_awake=True):
    """1 ms timer and no power throttling (EcoQoS), so send threads are not parked on slow cores; and keep the PC
    awake: when it goes idle (Modern Standby) Windows switches the USB cameras off ("USB device draining system
    power when system is idle", 16 Dec 2026), and the open camera then only returns failed grabs."""
    if os.name != "nt":
        return
    if keep_awake:
        try:
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
            if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED):
                log("keeping this PC awake while streaming (idle standby would switch the cameras off)")
        except Exception:
            pass
    try:
        import ctypes
        from ctypes import wintypes
        ctypes.windll.winmm.timeBeginPeriod(1)

        class PowerThrottlingState(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
        state = PowerThrottlingState(1, 0x1 | 0x4, 0)
        k32 = ctypes.windll.kernel32
        k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
    except Exception:
        pass


def trigger_loop(cams, fps, halt):
    period, nxt = 1.0 / fps, time.perf_counter()
    while not halt.is_set():
        for c in cams:
            c.trigger()
        nxt += period
        delay = nxt - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            nxt = time.perf_counter()


def main(args):
    found = find_cameras(args)
    if not found:
        print("No Basler cameras found. If Device Manager shows 'USB3 Vision Device' with a warning sign, the pylon "
              "USB driver is missing (see the Basler-MultiCam-Viewer README).")
        return 1
    n = len(found)
    if args.sync is None:
        args.sync = n > 1          # several cameras: expose together, so the 3D pose sees one moment from all of them
    log(f"{n} camera(s) -> {args.server}:{args.port}  {args.fps:g} fps  {args.size} size  JPEG q{args.quality}"
        f"  {'software-sync' if args.sync else 'free-run'}")
    windows_tweaks(keep_awake=not args.allow_sleep)
    cams = [Camera(i, s, m, args, n) for i, (s, m) in enumerate(found)]
    halt = threading.Event()
    if args.sync:
        threading.Thread(target=trigger_loop, args=(cams, args.fps, halt), daemon=True).start()

    t_start = t_last = time.perf_counter()
    last = {c.index: (0, 0, 0) for c in cams}
    summary = []
    try:
        while True:
            time.sleep(0.2)
            now = time.perf_counter()
            if now - t_last >= args.stats_every:
                dt, total_bits, summary = now - t_last, 0.0, []
                for c in cams:
                    g0, s0, b0 = last[c.index]
                    grab_fps, send_fps = (c.grabbed - g0) / dt, (c.sent - s0) / dt
                    mbit = (c.bytes_sent - b0) * 8 / dt / 1e6
                    kb = (c.bytes_sent - b0) / max(1, c.sent - s0) / 1024
                    total_bits += mbit
                    last[c.index] = (c.grabbed, c.sent, c.bytes_sent)
                    summary.append({"cam": c.index + 1, "serial": c.serial, "camera": c.state, "link": c.link,
                                    "grab_fps": round(grab_fps, 1), "send_fps": round(send_fps, 1),
                                    "kb_per_frame": round(kb, 1), "mbit_per_s": round(mbit, 2),
                                    "encode_ms": round(c.encode_ms, 2), "replaced": c.replaced,
                                    "camera_skipped": c.cam_skipped, "errors": c.errors,
                                    "rtt_ms": None if c.rtt_ms is None else round(c.rtt_ms, 2),
                                    "clock_offset_ms": round(c.offset * 1000, 1),
                                    "clock_drift_since_connect_ms": round(c.offset_drift_ms, 1)})
                    print(f"  cam{c.index + 1} #{c.serial}  {c.state:<10} grab {grab_fps:4.1f} fps  "
                          f"sent {send_fps:4.1f} fps  {kb:5.1f} KB  {mbit:5.1f} Mbit/s  enc {c.encode_ms:4.1f} ms  "
                          f"skipped {c.replaced}  {c.link}" + (f"  grab errors {c.errors}" if c.errors else "")
                          + (f"  ({c.message})" if c.message else ""), flush=True)
                print(f"  total {total_bits:.1f} Mbit/s", flush=True)
                t_last = now
            if args.duration and now - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        log("stopping")
    finally:
        halt.set()
        for c in cams:
            c.stop()
        time.sleep(0.5)
    if args.duration:
        print(json.dumps({"client_version": CLIENT_VERSION, "server": f"{args.server}:{args.port}",
                          "fps": args.fps, "size": args.size, "quality": args.quality, "sync": args.sync,
                          "last_interval": summary}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(ARGS))
