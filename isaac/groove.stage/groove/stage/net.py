"""Network side of the stage: the game page's control messages, the live pose (SSE) and a local debug port.

All servers and clients run in background threads and only hand data to the Kit main loop through thread-safe
holders; nothing here touches USD.
"""
import json
import queue
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Latest:
    """Holds the newest value (thread-safe)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._v = None
        self.count = 0

    def put(self, v):
        with self._lock:
            self._v = v
            self.count += 1

    def get(self):
        with self._lock:
            return self._v


class ControlServer:
    """HTTP on 0.0.0.0:port. POST /state (JSON, any content type: no CORS preflight from the page),
    GET /status. Received states go to `inbox` (a queue), status comes from `status_fn()`."""

    def __init__(self, port, status_fn, snapshot_fn=None):
        self.inbox = queue.Queue()
        self.status_fn = status_fn
        self.snapshot_fn = snapshot_fn
        self.owner, self.owner_t = None, 0.0           # the game window that claimed the stream last (one viewer)
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "*")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_OPTIONS(self):
                self._send(204, b"")

            def do_GET(self):
                if self.path.startswith("/status"):
                    try:
                        self._send(200, json.dumps(outer.status_fn()))
                    except Exception as e:  # noqa: BLE001
                        self._send(500, json.dumps({"error": str(e)}))
                elif self.path.startswith("/snapshot") and outer.snapshot_fn:
                    path = outer.snapshot_fn()
                    self._send(200, json.dumps({"file": path}))
                else:
                    self._send(404, json.dumps({"error": "not found"}))

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                if self.path.startswith("/state"):
                    try:
                        msg = json.loads(raw or b"{}")
                    except ValueError:
                        return self._send(400, json.dumps({"error": "bad json"}))
                    msg["_rx"] = time.time()
                    outer.inbox.put(msg)
                    self._send(200, json.dumps({"ok": True, "t": time.time()}))
                elif self.path.startswith("/claim"):
                    # the newest game window claims the stage; older windows see another owner in /status and let go
                    try:
                        cid = str(json.loads(raw or b"{}").get("id", ""))[:64]
                    except ValueError:
                        cid = ""
                    outer.owner, outer.owner_t = cid or None, time.time()
                    self._send(200, json.dumps({"ok": True, "owner": outer.owner}))
                elif self.path.startswith("/restream"):
                    # restart the streaming extensions (about 15 s; the stage stays up). Only on request (?force=1, the
                    # game's "Retry RTX" after several failed tries): pages before v0.16 called it automatically and
                    # in a loop, and a restart while a vanished viewer still holds the stream keeps it busy longer
                    if "force=1" not in self.path:
                        return self._send(200, json.dumps({"ok": False, "note": "restream needs ?force=1"}))
                    outer.inbox.put({"_restream": True, "_rx": time.time()})
                    self._send(200, json.dumps({"ok": True, "t": time.time()}))
                else:
                    self._send(404, json.dumps({"error": "not found"}))

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), H)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="groove-control", daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class DevServer:
    """Local-only (127.0.0.1) port: POST Python source, run on the Kit main loop (through `jobs`), get the output.
    For debugging the stage without restarting Kit."""

    def __init__(self, port):
        self.jobs = queue.Queue()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                src = self.rfile.read(n).decode()
                done = threading.Event()
                box = {}
                outer.jobs.put((src, box, done))
                done.wait(60)
                data = json.dumps(box or {"error": "timeout"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, name="groove-dev", daemon=True).start()

    def run_pending(self, env):
        import contextlib
        import io
        while not self.jobs.empty():
            src, box, done = self.jobs.get_nowait()
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    exec(compile(src, "<dev>", "exec"), env)  # noqa: S102  (127.0.0.1 only, off by default)
                box["out"] = out.getvalue()
            except Exception:  # noqa: BLE001
                box["out"] = out.getvalue()
                box["error"] = traceback.format_exc()
            done.set()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class PoseFeed:
    """Reads the pose server's SSE stream for one camera; keeps the newest pose (with server times t, tc).
    Reconnects on errors; switch cameras with set_cam()."""

    def __init__(self, base):
        self.base = base.rstrip("/")
        self.cam = 0
        self.latest = Latest()
        self.connected = False
        self._stop = threading.Event()
        self._gen = 0
        threading.Thread(target=self._run, name="groove-pose", daemon=True).start()

    def set_cam(self, cam):
        if cam != self.cam:
            self.cam = cam
            self._gen += 1

    def _run(self):
        while not self._stop.is_set():
            gen, cam = self._gen, self.cam
            try:
                req = urllib.request.Request(f"{self.base}/events/{cam}", headers={"Accept": "text/event-stream"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    self.connected = True
                    buf = b""
                    while not self._stop.is_set() and gen == self._gen:
                        line = r.readline()
                        if not line:
                            break
                        if line.startswith(b"data:"):
                            buf = line[5:].strip()
                        elif line.strip() == b"" and buf:
                            try:
                                d = json.loads(buf)
                                d["_rx"] = time.time()
                                self.latest.put(d)
                            except ValueError:
                                pass
                            buf = b""
            except Exception:  # noqa: BLE001
                pass
            self.connected = False
            if not self._stop.is_set():
                time.sleep(1.0)

    def stop(self):
        self._stop.set()


def fetch_json(url, timeout=20):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def download(url, path, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r, open(path, "wb") as f:
        f.write(r.read())
    return path
