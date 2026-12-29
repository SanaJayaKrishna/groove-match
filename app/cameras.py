"""
Streamlit UI for the avatar POC, phase 1: live MediaPipe pose from the Basler cameras.

Runs in the groove-match container next to server/pose_server.py and talks to it over its local HTTP API.

    page "Cameras" of app/app.py      (streamlit run app/app.py)
"""
import base64
import json
import os
import time

import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("POSE_API", "http://127.0.0.1:8521")
SERVER_IP = os.environ.get("SERVER_IP", "localhost")
CLIENT_CMD = os.environ.get("CLIENT_CMD", r"C:\Users\sanaj\Documents\Avatar-POC\client\run_client.bat")
STALE_S = 2.0      # a stream with no frame for this long counts as stopped
STREAM_PORT = int(os.environ.get("STREAM_PORT", "8522"))   # pose server's read-only port (pages, files)
VIDEO_PORT = int(os.environ.get("VIDEO_PORT", str(STREAM_PORT + 1)))   # MJPEG pictures (keeps the page port free)
N_TILES = 4
MODELS = ["lite", "full", "heavy"]
MODEL_HELP = ("lite: fastest, least accurate. full: the usual choice. heavy: most accurate, about 3x slower. "
              "Changing it reloads the model on every camera (about a second).")
BONES = [(11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18),
         (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
         (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32), (0, 1), (1, 2), (2, 3), (3, 7), (0, 4),
         (4, 5), (5, 6), (6, 8), (9, 10)]
LEFT = {1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
RIGHT = {4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}



@st.cache_resource
def http():
    return requests.Session()


def get_json(path, timeout=1.5):
    try:
        r = http().get(API + path, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None


def get_bytes(path, timeout=1.5):
    try:
        r = http().get(API + path, timeout=timeout)
        return r.content if r.status_code == 200 else None
    except requests.RequestException:
        return None


def push_setting(key):
    value = st.session_state[f"cfg_{key}"]
    try:
        r = http().post(API + "/config", json={key: value}, timeout=3)
        if r.status_code != 200:
            st.session_state["cfg_error"] = r.json().get("error", r.text)
        else:
            st.session_state.pop("cfg_error", None)
    except requests.RequestException as e:
        st.session_state["cfg_error"] = str(e)


def fmt(v, unit="", digits=0):
    if v is None:
        return "–"
    return f"{v:.{digits}f}{unit}"


def is_live(c):
    return bool(c) and c["connected"] and (c["last_frame_age_s"] or 0) < STALE_S


def ago(seconds):
    s = int(seconds or 0)
    if s < 90:
        return f"{s} s"
    if s < 5400:
        return f"{round(s / 60)} min"
    return f"{s // 3600} h {s % 3600 // 60} min"


def show_image(container, data, caption, live=True):
    # Inline data URI instead of st.image: st.image serves each frame as a separate media file, and at
    # 10 refreshes a second the browser often asked for one that had already been replaced (measured:
    # 9 broken and 63 half-loaded of 240 image samples). An inline image swaps in one step.
    # A stopped stream keeps its last frame, greyed out, so it cannot be mistaken for live video.
    b64 = base64.b64encode(data).decode("ascii")
    dim = "" if live else "filter:grayscale(1);opacity:.35;"
    container.markdown(f'<img src="data:image/jpeg;base64,{b64}" alt="camera frame" '
                       f'style="width:100%;display:block;border-radius:8px;{dim}">', unsafe_allow_html=True)
    container.caption(caption)


# ---------------------------------------------------------------- sidebar
status = get_json("/status")
cfg = (status or {}).get("config", {})

with st.sidebar:
    st.header("Pose server")
    if status is None:
        st.error(f"Not reachable at {API}. Start it in tmux session `avatar`, window `server`.")
    else:
        live = sum(1 for c in status["cameras"] if is_live(c))
        up = status["uptime_s"]
        text = f"Running, version {status['version']}, up {int(up // 3600)} h {int(up % 3600 // 60)} min. "
        if live:
            st.success(text + f"{live} camera stream(s) live.")
        else:
            st.warning(text + "No camera is streaming: start the capture client on the PC with the cameras.")

    disabled = status is None
    st.subheader("Pose engine")
    eng_list = (get_json("/engines", timeout=3) or {}).get("engines") or [{"key": "mediapipe", "label": "MediaPipe Pose", "state": "ready"}]
    eng_keys = [e["key"] for e in eng_list]
    eng_label = {e["key"]: e["label"] + ("" if e.get("state") in ("ready", None) else f"  ({e['state']})") for e in eng_list}
    cur_engine = cfg.get("engine", "mediapipe")
    st.selectbox("Engine", eng_keys, index=eng_keys.index(cur_engine) if cur_engine in eng_keys else 0,
                 format_func=lambda k: eng_label.get(k, k), key="cfg_engine", on_change=push_setting, args=("engine",),
                 disabled=disabled,
                 help="Which network finds the body. It drives everything: the avatar, the dance game, the RTX stage "
                      "and the 3D rig. GPU engines load in the background the first time (10-60 s); until then the "
                      "cameras keep the engine they had. Compare them on the 'Pose engines' page.")
    if cur_engine != "mediapipe":
        st.slider("Smoothing", 0.0, 1.0, float(cfg.get("smooth", 0.5)), 0.05, key="cfg_smooth", on_change=push_setting,
                  args=("smooth",), disabled=disabled,
                  help="One Euro filter on the GPU engine's landmarks: 0 = raw (most responsive, some jitter), "
                       "1 = smoothest (a little lag on quick moves). MediaPipe smooths by itself.")

    st.subheader("MediaPipe model")
    st.radio("Pose model", MODELS, index=MODELS.index(cfg.get("model", "full")), horizontal=True,
             key="cfg_model", on_change=push_setting, args=("model",), help=MODEL_HELP, disabled=disabled)
    st.radio("Run on", ["cpu", "gpu"], index=["cpu", "gpu"].index(cfg.get("delegate", "cpu")), horizontal=True,
             key="cfg_delegate", on_change=push_setting, args=("delegate",), disabled=disabled,
             help="Measured on the GPU server (full model, 640 px): GPU is faster for a single camera (7.7 vs 17.7 ms) "
                  "but slower with 4 cameras at once (about 45 ms and 20 fps per camera, against 18 ms and 30 fps "
                  "on the CPU). Keep CPU for 4 cameras. If the GPU delegate cannot start, the server uses the CPU "
                  "and says why in the camera table.")
    st.number_input("People per camera", 1, 6, int(cfg.get("num_poses", 1)), key="cfg_num_poses",
                    on_change=push_setting, args=("num_poses",), disabled=disabled)
    st.slider("Detection confidence", 0.1, 0.95, float(cfg.get("min_detection", 0.5)), 0.05,
              key="cfg_min_detection", on_change=push_setting, args=("min_detection",), disabled=disabled,
              help="How sure the detector must be that a person is there before tracking starts.")
    st.slider("Presence confidence", 0.1, 0.95, float(cfg.get("min_presence", 0.5)), 0.05,
              key="cfg_min_presence", on_change=push_setting, args=("min_presence",), disabled=disabled)
    st.slider("Tracking confidence", 0.1, 0.95, float(cfg.get("min_tracking", 0.5)), 0.05,
              key="cfg_min_tracking", on_change=push_setting, args=("min_tracking",), disabled=disabled,
              help="Below this, the tracker gives up and the detector runs again on the next frame.")

    st.subheader("Drawing")
    st.toggle("Draw skeleton", bool(cfg.get("draw", True)), key="cfg_draw", on_change=push_setting,
              args=("draw",), disabled=disabled)
    st.slider("Hide landmarks below visibility", 0.0, 1.0, float(cfg.get("vis_threshold", 0.5)), 0.05,
              key="cfg_vis_threshold", on_change=push_setting, args=("vis_threshold",), disabled=disabled)
    widths = [480, 640, 960, 1280]
    st.select_slider("Image width sent to the browser", widths,
                     value=min(widths, key=lambda w: abs(w - int(cfg.get("display_width", 640)))),
                     key="cfg_display_width", on_change=push_setting, args=("display_width",), disabled=disabled)
    if st.session_state.get("cfg_error"):
        st.error(st.session_state["cfg_error"])

    st.subheader("View")
    video = st.radio("Video", ["Smooth stream", "Snapshots"], horizontal=True,
                     help="Smooth stream: the browser plays each camera straight from the pose server at the camera "
                          "rate (port 8523). Snapshots: this page fetches still images at the refresh rate below; "
                          "use it only if port 8523 cannot be reached from your browser.")
    refresh = st.slider("Snapshot refresh (images per second)", 2, 20, 10, disabled=video == "Smooth stream",
                        help="Only for Snapshots. Pose runs at the camera rate regardless.")
    raw = st.toggle("Show frames without skeleton", False,
                    help="Shows the camera image only. Pose still runs; the caption still counts people.")
    layout = st.radio("Layout", ["2 × 2 grid", "One camera large"], horizontal=True)
    focus = st.selectbox("Camera", [1, 2, 3, 4], format_func=lambda i: f"Camera {i}",
                         help="Used by the large layout and by the 3D view.")

    st.subheader("Capture client (Windows)")
    st.code(CLIENT_CMD, language="bat")
    st.caption("Run on the PC the cameras are plugged into and leave its window open: video stops when it is "
               "closed. Add --size full for 1280×960 frames, --sync to trigger all cameras together.")


# ---------------------------------------------------------------- main area
st.title("Live pose from the Basler cameras")
st.caption("Phase 1 of the avatar POC: frames come from the Windows capture client over the network; MediaPipe "
           "Pose Landmarker runs per camera in the groove-match container on the GPU server. "
           "Orange is the person's left side, cyan the right.")


def camera_problem(c):
    """What is wrong with this camera on the capture PC, if anything (needs client 0.2.0 or later)."""
    h = (c or {}).get("health") or {}
    if h.get("usb") == "USB 2":
        return (f"camera {c['camera']} is on a USB 2.0 link ({h.get('link_mb_s')} MB/s), too slow for 30 fps: push its "
                f"cable fully into a USB 3 port, then restart the capture client")
    if (h.get("grab_errors_per_s") or 0) >= 1:
        return (f"camera {c['camera']} is losing frames on the capture PC ({h['grab_errors_per_s']:.0f} errors/s: "
                f"{(h.get('message') or 'grab error')[:80]}). Check its USB cable and port")
    if h and h.get("grab_fps") == 0 and h.get("state") == "live":
        return f"camera {c['camera']} sends no frames: check its USB cable, then restart the capture client"
    return ""


def cam_caption(c):
    if not c:
        return "no stream"
    if not is_live(c):
        return (f"Cam {c['camera']} · #{c['serial']} · STOPPED · last frame {ago(c['last_frame_age_s'])} ago · "
                f"start the capture client to see live video")
    state = "live"
    return (f"Cam {c['camera']} · #{c['serial']} · {state} · in {fmt(c['fps_in'])} fps · pose {fmt(c['fps_pose'])} fps "
            f"· model {fmt(c['infer_ms'], ' ms')} · camera→pose {fmt(c['total_ms'], ' ms')} · "
            f"{c['people']} {'person' if c['people'] == 1 else 'people'}")


def stream_host():
    """Address of the pose server as the browser sees it (same host the page was opened on)."""
    if os.environ.get("STREAM_HOST"):
        return os.environ["STREAM_HOST"]
    try:
        host = st.context.headers.get("Host", "") or ""
    except Exception:
        host = ""
    host = host.rsplit(":", 1)[0] if ":" in host and not host.endswith("]") else host
    return host or SERVER_IP


def tile(container, i, c, suffix):
    """One camera: live video while it streams; the last frame, greyed, once it stops."""
    if video == "Smooth stream" and is_live(c):
        # Same markup on every refresh, so the browser keeps the one connection and plays at the camera rate.
        src = f"http://{stream_host()}:{VIDEO_PORT}/stream/{i}{suffix}"
        container.markdown(f'<img src="{src}" alt="camera {i + 1} live" '
                           f'style="width:100%;display:block;border-radius:8px">', unsafe_allow_html=True)
        container.caption(cam_caption(c))
        return
    data = get_bytes(f"/frame/{i}.jpg{suffix}") if c else None
    if data:
        show_image(container, data, cam_caption(c), live=is_live(c))
    else:
        container.info(f"Camera {i + 1}: waiting for frames from the capture client.")


def live_view():
    s = get_json("/status")
    if s is None:
        st.warning("Waiting for the pose server…")
        return
    cams = {c["index"]: c for c in s["cameras"]}
    suffix = "?raw=1" if raw else ""
    stopped = [c for c in s["cameras"] if not is_live(c)]
    if not s["cameras"]:
        st.warning(f"No camera has connected yet. On the PC with the cameras, run:  {CLIENT_CMD}")
    elif len(stopped) == len(s["cameras"]):
        newest = min(c["last_frame_age_s"] or 0 for c in stopped)
        st.warning(f"No camera is streaming, so the grey images below are the last frames received "
                   f"({ago(newest)} ago). On the PC with the cameras, run:  {CLIENT_CMD}")
    elif stopped:
        st.warning("Not streaming: " + ", ".join(f"camera {c['camera']}" for c in stopped)
                   + ". Check its cable, or restart the capture client.")
    problems = [p for p in (camera_problem(c) for c in s["cameras"]) if p]
    if problems:
        st.error("Camera hardware: " + "; ".join(problems) + ".")
    if raw:
        st.info("Skeleton hidden: **Show frames without skeleton** is on in the sidebar. Pose detection still runs; "
                "the caption under each camera counts the people found.")
    elif not s.get("config", cfg).get("draw", True):
        st.info("Skeleton hidden: **Draw skeleton** is off in the sidebar.")
    if layout == "2 × 2 grid":
        for row in range(0, N_TILES, 2):
            cols = st.columns(2, gap="small")
            for k, col in enumerate(cols):
                tile(col, row + k, cams.get(row + k), suffix)
    else:
        tile(st, focus - 1, cams.get(focus - 1), suffix)


# Smooth stream: the video plays by itself; once a second is enough to refresh captions and notice a stop.
st.fragment(live_view, run_every=1.0 if video == "Smooth stream" else 1.0 / refresh)()


def stats_view():
    s = get_json("/status")
    if not s or not s["cameras"]:
        st.caption("No camera has connected yet.")
        return
    rows = []
    for c in s["cameras"]:
        rows.append({
            "Camera": c["camera"], "Serial": c["serial"], "Stream": "live" if c["connected"] else "off",
            "Size": f"{c['width']}×{c['height']}" if c["width"] else "–",
            "Received fps": c["fps_in"], "Pose fps": c["fps_pose"], "Skipped": c["dropped"],
            "Network ms": c["net_ms"], "Queue ms": c["wait_ms"], "Decode ms": c["decode_ms"],
            "Model ms": c["infer_ms"], "Camera→pose ms": c["total_ms"], "People": c["people"],
            "KB/frame": c["kb_per_frame"], "Mbit/s": c["mbit_per_s"],
            "USB": (c.get("health") or {}).get("usb") or "–",
            "Grab fps (PC)": (c.get("health") or {}).get("grab_fps"),
            "Grab errors": (c.get("health") or {}).get("grab_errors"),
            "Video fps to browsers": c.get("stream_fps"), "Viewers": c.get("viewers"),
            "Model": c["landmarker"], "Note": c["error"],
        })
    st.dataframe(rows, hide_index=True, width="stretch")
    load = s.get("load_avg")
    st.caption(f"Network: client send → server receive. Queue: waiting for the camera's worker. "
               f"Camera→pose: from the moment the client got the frame from the camera until the pose was ready "
               f"(clocks aligned at connect to about ±0.5 ms, so Network often shows 0 on this LAN). Skipped: frames replaced by a newer one before the model got to them. "
               + (f"Server load average {load[0]} on {s['cpu_count']} CPU threads." if load else ""))


st.subheader("Cameras")
st.fragment(stats_view, run_every=1.0)()


def skeleton_3d(world):
    # MediaPipe world axes: x right, y down, z away from the camera. Plot with up = -y, depth = z.
    xs = [p[0] for p in world]
    ys = [p[2] for p in world]
    zs = [-p[1] for p in world]
    fig = go.Figure()
    for side, colour in (("left", "#ff9f1a"), ("right", "#1ac8ff"), ("mid", "#9aa0a6")):
        lx, ly, lz = [], [], []
        for a, b in BONES:
            s = "left" if a in LEFT and b in LEFT else "right" if a in RIGHT and b in RIGHT else "mid"
            if s == side:
                lx += [xs[a], xs[b], None]
                ly += [ys[a], ys[b], None]
                lz += [zs[a], zs[b], None]
        fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", line=dict(color=colour, width=6),
                                   name=side, hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="markers", marker=dict(size=3, color="#e8eaed"),
                               text=[str(i) for i in range(len(world))], name="landmarks",
                               hovertemplate="landmark %{text}<br>x %{x:.2f} m<br>depth %{y:.2f} m<br>up %{z:.2f} m"))
    r = 1.0
    fig.update_layout(
        height=460, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, uirevision="keep",
        scene=dict(xaxis=dict(range=[-r, r], title="x (m)"), yaxis=dict(range=[-r, r], title="depth (m)"),
                   zaxis=dict(range=[-r, r], title="up (m)"), aspectmode="cube",
                   camera=dict(eye=dict(x=0.0, y=-1.8, z=0.4))))
    return fig


def landmarks_view():
    lm = get_json("/landmarks")
    cam = (lm or {}).get("cameras", {}).get(str(focus - 1))
    left, right = st.columns([3, 2], gap="medium")
    if not cam or not cam["poses"]:
        left.info(f"Camera {focus}: no person detected right now.")
        return
    pose = cam["poses"][0]
    with left:
        st.plotly_chart(skeleton_3d(pose["world"]), key="skel3d", config={"displayModeBar": False})
    with right:
        st.markdown(f"**Camera {focus}**, result {cam.get('seq', '?')}, model `{cam['model']}`, "
                    f"{len(cam['poses'])} {'person' if len(cam['poses']) == 1 else 'people'}.")
        st.caption("World landmarks: metres, origin between the hips. Depth is MediaPipe's estimate from one "
                   "view; it becomes a measurement only after multi-camera triangulation (a later phase).")
        names = ["nose", "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist", "R wrist",
                 "L hip", "R hip", "L knee", "R knee", "L ankle", "R ankle"]
        idx = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
        st.dataframe([{"Landmark": n, "Visibility": pose["image"][i][3],
                       "x m": pose["world"][i][0], "y m": pose["world"][i][1], "z m": pose["world"][i][2]}
                      for n, i in zip(names, idx)], hide_index=True, width="stretch", height=300)
        st.download_button("Download this frame's landmarks (JSON)", json.dumps(cam, indent=1),
                           file_name=f"landmarks_cam{focus}_{cam.get('seq', 0)}.json", mime="application/json")


st.subheader("3D landmarks")
st.fragment(landmarks_view, run_every=0.5)()
