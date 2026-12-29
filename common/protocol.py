"""Wire format between the Basler capture client (Windows PC) and the pose server (container on the GPU server).

Every message is: 4-byte magic b"APF1", 1-byte type, 4-byte little-endian payload length, payload.
There is one TCP connection per camera. The client opens with HELLO (JSON) and the server answers WELCOME
(JSON). The client then measures the clock offset between the two machines with a few SYNC round trips and
streams FRAME messages. The times inside FRAME are already on the server's clock (client time + measured
offset), so the server can compute delays directly.

Only the Python standard library is used, so the same file works on both machines.
"""
import json
import struct

MAGIC = b"APF1"
PROTOCOL_VERSION = 1
DEFAULT_PORT = 9870

HELLO, WELCOME, SYNC, SYNC_REPLY, FRAME, BYE, CAMINFO = 1, 2, 3, 4, 5, 6, 7
NAMES = {HELLO: "HELLO", WELCOME: "WELCOME", SYNC: "SYNC", SYNC_REPLY: "SYNC_REPLY", FRAME: "FRAME", BYE: "BYE",
         CAMINFO: "CAMINFO"}
# CAMINFO (client -> server, JSON, every few seconds): the camera's health as the capture PC sees it, e.g.
# USB link speed, grab rate and grab errors. Servers that do not know it ignore it.

_HEADER = struct.Struct("<4sBI")
_SYNC = struct.Struct("<d")
_SYNC_REPLY = struct.Struct("<dd")
# frame_id, camera_ts_ns, capture_time, send_time, encode_ms, skipped, width, height
_FRAME = struct.Struct("<QQddfIHH")
FRAME_FIELDS = ("frame_id", "camera_ts_ns", "capture_time", "send_time", "encode_ms", "skipped", "width", "height")
MAX_PAYLOAD = 16 * 1024 * 1024


class ProtocolError(Exception):
    pass


def recv_exact(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("connection closed by the other side")
        got += k
    return buf


def send_msg(sock, mtype, payload=b""):
    sock.sendall(_HEADER.pack(MAGIC, mtype, len(payload)) + payload)


def recv_msg(sock):
    magic, mtype, n = _HEADER.unpack(recv_exact(sock, _HEADER.size))
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {bytes(magic)!r}: not an avatar-POC client/server")
    if n > MAX_PAYLOAD:
        raise ProtocolError(f"message too large ({n} bytes)")
    return mtype, (recv_exact(sock, n) if n else bytearray())


def send_json(sock, mtype, obj):
    send_msg(sock, mtype, json.dumps(obj).encode("utf-8"))


def parse_json(payload):
    return json.loads(bytes(payload).decode("utf-8"))


def pack_sync(t0):
    return _SYNC.pack(t0)


def unpack_sync(payload):
    return _SYNC.unpack(bytes(payload))[0]


def pack_sync_reply(t0, server_time):
    return _SYNC_REPLY.pack(t0, server_time)


def unpack_sync_reply(payload):
    return _SYNC_REPLY.unpack(bytes(payload))


def pack_frame(jpeg, frame_id, camera_ts_ns, capture_time, send_time, encode_ms, skipped, width, height):
    return _FRAME.pack(int(frame_id), int(camera_ts_ns), float(capture_time), float(send_time),
                       float(encode_ms), int(skipped), int(width), int(height)) + bytes(jpeg)


def unpack_frame(payload):
    """Returns (header dict, JPEG bytes)."""
    if len(payload) < _FRAME.size:
        raise ProtocolError("FRAME message too short")
    header = dict(zip(FRAME_FIELDS, _FRAME.unpack_from(payload)))
    return header, bytes(memoryview(payload)[_FRAME.size:])
