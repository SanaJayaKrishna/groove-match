"""
Page "Pose engines": choose the pose network the whole POC uses, and compare the engines on the same camera,
live and on a recorded clip (server/lab.py does the work; this page only drives it and shows the results).
"""
import os
import time

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("POSE_API", "http://127.0.0.1:8521")
SERVER_IP = os.environ.get("SERVER_IP", "localhost")
STREAM_PORT = int(os.environ.get("STREAM_PORT", "8522"))
VIDEO_PORT = int(os.environ.get("VIDEO_PORT", str(STREAM_PORT + 1)))
VIDEO = f"http://{SERVER_IP}:{VIDEO_PORT}"
DEFAULT_LIVE = ["mediapipe", "rtmw3d", "nlf", "yolo11"]


@st.cache_resource
def http():
    return requests.Session()


def get_json(path, timeout=3):
    try:
        r = http().get(API + path, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None


def post(path, body, timeout=5):
    try:
        r = http().post(API + path, json=body, timeout=timeout)
        data = r.json()
        if r.status_code != 200:
            st.error(data.get("error", r.text))
            return None
        return data
    except (requests.RequestException, ValueError) as e:
        st.error(str(e))
        return None


st.title("Pose engines")
st.caption("Every engine gives the same 33 body points (MediaPipe's layout), so the avatar, the dance game, the RTX "
           "stage and the 3D rig work with any of them. Engines marked 3D estimate depth themselves; '2D + lifter' "
           "engines find the joints in the image and a small network (VideoPose3D) turns them into 3D.")

info = get_json("/engines")
status = get_json("/status") or {}
if info is None:
    st.error(f"The pose server is not reachable at {API}.")
    st.stop()
engines = info["engines"]
keys = [e["key"] for e in engines]
label = {e["key"]: e["label"] for e in engines}
cams = [c["index"] for c in status.get("cameras", []) if c.get("connected")] or [0]

# ---------------------------------------------------------------- engine in use
st.subheader("Engine in use")
c1, c2 = st.columns([2, 3])
with c1:
    cur = info["current"]
    choice = st.selectbox("Pose engine for everything", keys, index=keys.index(cur), format_func=lambda k: label[k])
    if choice != cur and st.button(f"Use {label[choice]}", type="primary"):
        if post("/config", {"engine": choice}):
            st.success(f"Switching to {label[choice]}. A GPU engine loads in the background (10-60 s the first time); "
                       "the cameras keep the old engine until it is ready.")
            time.sleep(1.0)
            st.rerun()
    gpu = info.get("gpu") or {}
    st.caption(f"GPU: {gpu.get('device') or 'not available'} · torch {gpu.get('torch', '–')}")
with c2:
    df = pd.DataFrame([{"Engine": e["label"], "Depth": "3D" if e["kind"] == "3d" else "2D + lifter",
                        "Points": e["points"], "Runs on": e["device"], "State": e["state"],
                        "Licence": e["license"], "Notes": e["notes"]} for e in engines])
    st.dataframe(df, hide_index=True, width="stretch")

st.divider()

# ---------------------------------------------------------------- live comparison
st.subheader("Live comparison")
st.caption("Each engine runs on the newest frame of the same camera at its own speed (they share the GPU, so the "
           "numbers here are lower than running one engine alone). Cover an arm with the other, turn sideways, step "
           "behind a chair: that is where the engines differ. The side inset shows each engine's depth.")
lab = get_json("/lab/status") or {}
live = lab.get("live")
lc1, lc2, lc3 = st.columns([1, 3, 1])
with lc1:
    cam = st.selectbox("Camera", cams, format_func=lambda i: f"Camera {i + 1}", key="lab_cam")
with lc2:
    picked = st.multiselect("Engines (up to 6)", keys, default=(live or {}).get("engines") or DEFAULT_LIVE,
                            format_func=lambda k: label[k], max_selections=6)
with lc3:
    st.write("")
    if live:
        if st.button("Stop", width="stretch"):
            post("/lab", {"action": "stop"})
            st.rerun()
    elif st.button("Start", type="primary", width="stretch", disabled=not picked):
        post("/lab", {"action": "live", "camera": cam, "engines": picked})
        time.sleep(0.5)
        st.rerun()

if live:
    ks = live["engines"]
    # one tiled stream: a picture per engine would use up the browser's 6 connections to the server
    st.markdown(f'<img src="{VIDEO}/lab/stream/grid?g={live["gen"]}" style="width:100%;border-radius:8px" '
                'alt="every engine live on the same camera">', unsafe_allow_html=True)

    @st.fragment(run_every=1.0)
    def live_table():
        s = (get_json("/lab/status", timeout=2) or {}).get("live_stats", {})
        rows = []
        for k in ks:
            m = s.get(k, {})
            rows.append({"Engine": label[k], "State": m.get("state"), "ms / frame": m.get("ms"), "fps": m.get("fps"),
                         "Found %": m.get("found"), "Mean conf": m.get("conf"), "Jitter % torso": m.get("jitter"),
                         "3D bone change %": m.get("bones"), "Pose age ms": m.get("age_ms")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    live_table()

st.divider()

# ---------------------------------------------------------------- clip benchmark
st.subheader("Clip benchmark (same frames for every engine)")
st.caption("Record a few seconds from one camera, then every engine runs on exactly those frames one after the "
           "other, with the GPU to itself. Good test clips: arms crossing, a hand behind the back, turning round, "
           "someone walking in front of you, a chair in front of the legs.")
b1, b2, b3 = st.columns([1, 1, 2])
with b1:
    secs = st.slider("Seconds", 3, 30, 10)
    rec = lab.get("recording")
    if rec:
        st.info(f"Recording camera {rec['camera'] + 1}: {rec['left_s']} s left ({rec['frames']} frames)")
    elif st.button("Record clip", width="stretch"):
        if post("/lab", {"action": "record", "camera": cam, "seconds": secs}):
            st.toast(f"Recording {secs} s from camera {cam + 1} - start moving")
            time.sleep(0.5)
            st.rerun()
with b2:
    clips = [c["name"] for c in lab.get("clips", [])]
    clip = st.selectbox("Clip", clips, index=0 if clips else None, placeholder="record one first")
with b3:
    bench_keys = st.multiselect("Engines to run", keys, default=keys, format_func=lambda k: label[k], key="bench_keys")
    bench = lab.get("bench") or {}
    running = bench.get("state") == "running"
    if st.button("Run benchmark", type="primary", disabled=not clip or running or not bench_keys):
        post("/lab", {"action": "bench", "clip": clip, "engines": bench_keys})
        time.sleep(0.5)
        st.rerun()


@st.fragment(run_every=1.5)
def bench_view():
    b = (get_json("/lab/status", timeout=2) or {}).get("bench") or {}
    if not b:
        return
    if b.get("state") == "running":
        st.progress(float(b.get("progress", 0)), text=f"Running {label.get(b.get('current'), '…')} on {b.get('clip')}")
        return
    if str(b.get("state", "")).startswith("error"):
        st.error(b["state"])
        return
    st.markdown(f"**Results on `{b.get('clip')}`** ({b.get('frames')} frames)")
    rows = []
    for k, m in b.get("results", {}).items():
        rows.append({"Engine": label.get(k, k), "ms (median)": m.get("ms"), "ms (95 %)": m.get("ms95"),
                     "Found %": m.get("found"), "Jitter % torso": m.get("jitter"), "3D bone change %": m.get("bones"),
                     "Off consensus % torso": m.get("agree"), "Mean conf": m.get("conf"),
                     "Failed frames": m.get("failed"), "Error": m.get("error")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Lower is better for ms, jitter, bone change and off-consensus; higher for found. Jitter: how much the "
               "joints wobble frame to frame. Bone change: how much the 3D arm and leg lengths vary (they should not). "
               "Off consensus: how far the joints are from the median of all engines (a lone guess for a hidden limb "
               "shows up here). Confidence is scaled differently by each engine.")
    st.markdown(f'<img src="{VIDEO}/lab/replay?t={int(b.get("finished", 0))}" style="width:100%;border-radius:8px" '
                'alt="replay of every engine on the clip">', unsafe_allow_html=True)
    st.caption("Replay: every engine on the same frames, looping.")


bench_view()
