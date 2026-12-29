"""
"3D setup" page of the avatar POC: several cameras -> calibrated rig -> live 3D pose.

Steps: 1 cameras and where to put them, 2 lens calibration (once per camera), 3 room calibration (each time a
camera moves), 4 live 3D. The work runs in the pose server (server/rig.py, server/multiview.py); this page sends
commands to its API and shows the progress. The live 3D view (web/rig/view3d.html) runs in the browser, straight
from the pose server's read-only port 8522.
"""
import os

import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("POSE_API", "http://127.0.0.1:8521")
SERVER_IP = os.environ.get("SERVER_IP", "localhost")
STREAM_PORT = int(os.environ.get("STREAM_PORT", "8522"))
VIDEO_PORT = int(os.environ.get("VIDEO_PORT", str(STREAM_PORT + 1)))   # MJPEG pictures (keeps the page port free)
CLIENT_CMD = os.environ.get("CLIENT_CMD", r"C:\Users\sanaj\Documents\Avatar-POC\client\run_client.bat")


@st.cache_resource
def http():
    return requests.Session()


def get(path, timeout=2.0):
    try:
        r = http().get(API + path, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None


def command(path, body):
    try:
        r = http().post(API + path, json=body, timeout=10)
        data = r.json()
        if r.status_code != 200:
            st.session_state["rig_flash"] = ("error", data.get("error", r.text))
            return None
        return data
    except (requests.RequestException, ValueError) as e:
        st.session_state["rig_flash"] = ("error", str(e))
        return None


def stream_host():
    if os.environ.get("STREAM_HOST"):
        return os.environ["STREAM_HOST"]
    try:
        host = st.context.headers.get("Host", "") or ""
    except Exception:
        host = ""
    host = host.rsplit(":", 1)[0] if ":" in host and not host.endswith("]") else host
    return host or SERVER_IP


def cam_name(c):
    return f"Camera {c['camera']}" + (f" ({c['serial']})" if c.get("serial") else "")


st.title("3D setup: several cameras")
rs = get("/rig/status")
if rs is None:
    st.error(f"The pose server is not reachable at {API}.")
    st.stop()
base = f"http://{stream_host()}:{STREAM_PORT}"
cams = rs["cameras"]
live = [c for c in cams if c["live"]]
by_index = {c["index"]: c for c in cams}
flash = st.session_state.pop("rig_flash", None)
if flash:
    getattr(st, flash[0])(flash[1])
if rs.get("error"):
    st.error(f"3D fusion error: {rs['error']}")

m = st.columns(4)
m[0].metric("Cameras streaming", len(live))
m[1].metric("Lenses calibrated", f"{sum(c['lens'] for c in cams)}/{len(cams)}" if cams else "0")
m[2].metric("Room calibration", "done" if rs["calibrated"] else "not yet")
l3 = rs.get("live3d") or {}
m[3].metric("3D poses/s", (l3.get("fps") or 0) if l3.get("person") and (l3.get("age_s") or 9) < 2 else 0)

tab_cams, tab_lens, tab_room, tab_live = st.tabs(["1 · Cameras", "2 · Lens (once per camera)",
                                                  "3 · Room (when cameras move)", "4 · Live 3D"])

# ---------------------------------------------------------------- 1. cameras
with tab_cams:
    if not cams:
        st.warning(f"No camera has connected yet. Start the capture client on the PC with the cameras: `{CLIENT_CMD}`")
    else:
        st.dataframe([{"Camera": c["camera"], "Serial": c["serial"], "Streaming": "yes" if c["live"] else "no",
                       "Poses/s": c["fps"], "People": c["people"],
                       "Trigger": "together (sync)" if c["sync"] else "free-running",
                       "Lens": "calibrated" if c["lens"] else "–", "In room calibration": "yes" if c["in_room"] else "–"}
                      for c in cams], hide_index=True)
        free = [c["camera"] for c in live if not c["sync"]]
        if len(live) >= 2 and free:
            st.info(f"Camera(s) {', '.join(map(str, free))} run free (each at its own moment). The 3D pose then "
                    f"interpolates between frames; triggering all cameras together is more exact. Restart the "
                    f"capture client (version 0.3.0 or later triggers them together by default): `{CLIENT_CMD}`")
        if rs.get("spread_ms") is not None:
            st.caption(f"The cameras' newest poses are {rs['spread_ms']} ms apart (median).")
        tiles = "".join(
            f'<div style="flex:1 1 23%;min-width:180px"><div style="font-size:13px;color:#a8b0bb">'
            f'Camera {c["camera"]}</div><img src="http://{stream_host()}:{VIDEO_PORT}/stream/{c["index"]}" style="width:100%;border-radius:6px"></div>'
            for c in live)
        if tiles:
            st.markdown(f'<div style="display:flex;gap:8px;flex-wrap:wrap">{tiles}</div>', unsafe_allow_html=True)
            if rs["calibrated"]:
                st.caption("Magenta: the 3D pose projected back into each camera. If it sits on the person in every "
                           "camera, the calibration is right.")
    with st.expander("Where to put the cameras", expanded=not rs["calibrated"]):
        st.markdown(
            "- **Two cameras** work; **three or four** handle hidden arms and legs much better (a joint needs two "
            "cameras that see it).\n"
            "- Spread them **around** the area: 60 to 120 degrees apart as seen from the middle (for example one in "
            "front, one to the front-left, one to the right). Two cameras side by side see the same thing and add "
            "little depth.\n"
            "- Use **different heights** (one at about 2 m looking down, one at chest height). This also helps the "
            "rig tell your left from your right.\n"
            "- Every camera should see your **whole body** (head to feet) in the area where you will move, 2 to 4 m "
            "away. Fix the cameras firmly: if one moves, calibrate the room again.\n"
            "- All cameras must stay connected to the same PC; USB 3 ports (blue) for every camera.")

# ---------------------------------------------------------------- 2. lens
with tab_lens:
    st.markdown(
        "Each camera's wide lens bends straight lines. Show it a printed pattern once and the rig learns how. "
        "This stays valid until you turn the lens's focus or zoom ring.\n\n"
        f"1. Print [the pattern (A4)]({base}/rig/board.png) at **100 %** and tape it to cardboard so it stays flat. "
        f"Or show [the screen version]({base}/rig/board.png?page=screen) full-screen on a tablet or laptop.\n"
        "2. Pick a camera and press **Start**. Hold the pattern 25 to 60 cm from the camera and move it slowly "
        "over the **whole picture, corners included**. Tilt it left, right, up and down. Green squares show "
        "where it has been seen.\n"
        "3. When 25 or more views are kept and most squares are green, press **Solve**, then **Save**.")
    job = rs.get("lens_job")
    choices = [c["index"] for c in live]
    c1, c2 = st.columns([2, 5])
    with c1:
        if choices:
            sel = st.selectbox("Camera", choices, format_func=lambda i: cam_name(by_index[i]) + (
                " · lens done" if by_index[i]["lens"] else ""), key="rig_lens_cam")
        else:
            sel = None
            st.info("No camera is streaming.")
        b = st.columns(2)
        if b[0].button("Start", disabled=sel is None, use_container_width=True):
            command("/rig/lens", {"action": "start", "camera": sel})
            st.rerun()
        if b[1].button("Stop", disabled=not job or job["state"] != "capturing", use_container_width=True):
            command("/rig/lens", {"action": "stop"})
            st.rerun()
        if b[0].button("Solve", disabled=not job or job["views"] < 8 or job["state"] not in ("capturing", "stopped", "failed"),
                       type="primary", use_container_width=True):
            command("/rig/lens", {"action": "solve"})
            st.rerun()
        if b[1].button("Save", disabled=not job or job["state"] != "solved", type="primary", use_container_width=True):
            command("/rig/lens", {"action": "save"})
            st.rerun()
        if st.button("Close", disabled=not job, use_container_width=True):
            command("/rig/lens", {"action": "discard"})
            st.rerun()

    @st.fragment(run_every=1.0)
    def lens_progress():
        s = get("/rig/status") or {}
        j = s.get("lens_job")
        if not j:
            st.caption("No lens capture running.")
            return
        st.markdown(f"**Camera {j['camera']}** ({j['serial']}) · {j['state']} · {j['message']}")
        st.progress(min(1.0, j["views"] / 30), text=f"{j['views']} views kept (25+ is good) · "
                                                    f"{j['coverage']:.0%} of the picture covered")
        if j.get("report"):
            r = j["report"]
            st.markdown(f"Result: **{r['rms_px']} px** average error ({'good' if r['rms_px'] < 0.6 else 'usable' if r['rms_px'] < 1.0 else 'poor: capture again'}), "
                        f"field of view {r['hfov_deg']}° × {r['vfov_deg']}°, focal length {r['fx']} px, "
                        f"{r['views_used']} views ({r['model']} model).")
    with c2:
        lens_progress()
        if job and job["state"] in ("capturing", "stopped", "solving", "solved"):
            st.markdown(f'<img src="{base}/rig/lens.mjpg" style="width:100%;max-width:640px;border-radius:6px">',
                        unsafe_allow_html=True)
    lenses = rs["lenses"]
    if lenses:
        st.subheader("Calibrated lenses")
        serial_cam = {c["serial"]: c["camera"] for c in cams}
        st.dataframe([{"Serial": k, "Camera": serial_cam.get(k, "–"), "Error (px)": v["rms_px"],
                       "Field of view (°)": v["hfov_deg"], "Views": v["views"], "Size": f"{v['size'][0]}x{v['size'][1]}",
                       "Model": v["model"] or "copied", "Saved": v["created"]} for k, v in lenses.items()],
                     hide_index=True)
        with st.expander("Same lens on several cameras: copy a calibration"):
            st.caption("Identical lens models are close but not identical; a camera's own calibration is better. "
                       "Copying gets you going quickly.")
            others = [c["serial"] for c in cams if c["serial"]]
            cc = st.columns(3)
            src = cc[0].selectbox("From", list(lenses), key="rig_copy_from")
            dst = cc[1].selectbox("To", [s for s in others if s != src], key="rig_copy_to")
            if cc[2].button("Copy", disabled=not dst):
                command("/rig/lens", {"action": "copy", "from": src, "to": dst})
                st.rerun()

# ---------------------------------------------------------------- 3. room
with tab_room:
    st.markdown(
        "The rig finds where the cameras are from **you**: walk around for about 40 seconds and it works out the "
        "cameras' positions, the floor and which way is up. Do this again whenever a camera moves.")
    ready = [c["index"] for c in live if c["lens"]]
    if len(ready) < 2:
        st.warning("Needs at least two streaming cameras with a calibrated lens (steps 1 and 2).")
    rj = rs.get("room_job")
    with st.form("room_form", border=False):
        f1, f2 = st.columns([3, 2])
        with f1:
            pick = st.multiselect("Cameras", ready, default=ready, format_func=lambda i: cam_name(by_index[i]),
                                  key="rig_room_cams")
            seconds = st.slider("Recording length (s)", 20, 90, 40, 5, key="rig_room_secs")
        with f2:
            height = st.number_input("Your height (cm)", 100.0, 230.0, 170.0, 0.5, key="rig_height",
                                     help="Sets the size of the world (real metres) and is checked against what the "
                                          "cameras see. A measured camera distance is more exact.")
            use_d = st.checkbox("I measured the distance between two cameras", key="rig_use_dist")
            dcol = st.columns(3)
            da = dcol[0].selectbox("From", ready or [0], format_func=lambda i: f"Cam {i + 1}", key="rig_da")
            db = dcol[1].selectbox("To", ready or [0], index=min(1, max(0, len(ready) - 1)),
                                   format_func=lambda i: f"Cam {i + 1}", key="rig_db")
            dcm = dcol[2].number_input("cm", 10.0, 2000.0, 300.0, 1.0, key="rig_dcm",
                                       help="From lens to lens, with a tape measure.")
        record = st.form_submit_button("Record the walk", type="primary", disabled=len(ready) < 2)
    if record:
        command("/rig/room", {"action": "record", "cameras": pick, "seconds": seconds})
        st.rerun()
    st.caption("While recording: walk over the whole area the cameras share, turn round slowly, raise your arms, "
               "reach to the sides, squat once. Stay in view of at least two cameras. Nobody else in view.")
    b = st.columns(4)
    if b[0].button("Stop recording", disabled=not rj or rj["state"] != "recording"):
        command("/rig/room", {"action": "stop"})
        st.rerun()
    if b[1].button("Solve", type="primary", disabled=not rj or rj["state"] not in ("recorded", "solved", "failed")):
        body = {"action": "solve", "height_cm": height}
        if use_d and da != db:
            body["cam_distance"] = {"a": da, "b": db, "cm": dcm}
        command("/rig/room", body)
        st.rerun()
    if b[2].button("Use this calibration", type="primary", disabled=not rj or rj["state"] != "solved"):
        command("/rig/room", {"action": "save"})
        st.rerun()
    if b[3].button("Discard", disabled=not rj):
        command("/rig/room", {"action": "discard"})
        st.rerun()

    @st.fragment(run_every=1.0)
    def room_progress():
        s = get("/rig/status") or {}
        j = s.get("room_job")
        if not j:
            return
        if j["state"] == "recording":
            st.progress(min(1.0, j["elapsed_s"] / j["seconds"]),
                        text=f"Recording {j['elapsed_s']:.0f}/{j['seconds']:.0f} s · {j['samples']} moments seen by 2+ "
                             f"cameras · per camera: " + ", ".join(f"{k}: {v}" for k, v in j["seen"].items()))
        elif j["state"] == "solving":
            st.progress(j["progress"], text=f"Solving: {j['message']}")
        else:
            (st.error if j["state"] == "failed" else st.success if j["state"] in ("solved", "saved") else st.info)(
                f"{j['state'].capitalize()}: {j['message']}")
        rep = j.get("report")
        if rep:
            show_report(rep, "job")

    def show_report(rep, key):
        good = (rep.get("rms_px") or 99) < 6 and (rep.get("bone_spread_cm") or 99) < 5
        st.markdown(
            f"- Reprojection error **{rep['rms_px']} px** (MediaPipe's own landmark noise is a few px; under 6 is good)\n"
            f"- Bone lengths steady to **±{rep['bone_spread_cm']} cm** across the walk\n"
            f"- Size from {rep.get('scale_from')}; estimated height **{rep.get('est_height_cm')} cm**"
            + (f" ({rep['height_check_pct']:+.1f} % against the camera distance)" if rep.get("height_check_pct") is not None else "")
            + f"\n- Floor: {rep.get('floor')}; area walked {rep.get('walked_area_m2')} m²; "
              f"{rep.get('left_right_fixes', 0)} left/right mix-ups fixed; solved in {rep.get('solve_s')} s")
        if not good:
            st.warning("The fit is weak. Usual causes: a camera moved during the walk, a lens not calibrated (or "
                       "copied from a different lens), someone else in view, or too little walking where two "
                       "cameras overlap.")
        rows = []
        for k, c in rep["cameras"].items():
            pc = rep["per_camera"].get(k, {})
            rows.append({"Camera": k, "Height (m)": c["height_m"], "Distance to the middle (m)": c["distance_to_centre_m"],
                         "Looks down (°)": c["looks_down_deg"], "Error (px)": pc.get("rms_px"),
                         "Observations": pc.get("observations")})
        st.dataframe(rows, hide_index=True)
        fig = go.Figure()
        for k, c in rep["cameras"].items():
            x, _, z = c["position_m"]
            fig.add_trace(go.Scatter(x=[x], y=[z], mode="markers+text", text=[k], textposition="top center",
                                     marker=dict(size=14, symbol="square", color="#2b78c5"), name=k))
        fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=8, color="#8a6cff"), name="middle"))
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10), title="Seen from above (metres)",
                          xaxis=dict(scaleanchor="y", zeroline=True), yaxis=dict(zeroline=True), showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key=f"rig_plot_{key}")
        st.caption(f"[Open the solved calibration in 3D]({base}/static/rig/view3d.html?preview=1)")

    room_progress()
    if rs["calibrated"]:
        room = rs["room"]
        with st.expander(f"Calibration in use (made {room['created']}, cameras {', '.join(room['order'])})"):
            show_report(room["report"], "active")
            if st.button("Remove this calibration", key="rig_clear"):
                command("/rig/room", {"action": "clear"})
                st.rerun()

# ---------------------------------------------------------------- 4. live 3D
with tab_live:
    if not rs["calibrated"]:
        st.info("Calibrate the room first (step 3). The view below shows the cameras once it is done.")
    st.iframe(f"{base}/static/rig/view3d.html", height=560)

    @st.fragment(run_every=1.0)
    def live_numbers():
        s = get("/rig/status") or {}
        l = s.get("live3d") or {}
        fresh = l.get("person") and (l.get("age_s") or 9) < 2
        c = st.columns(5)
        c[0].metric("Poses/s", l.get("fps") if fresh else 0)
        c[1].metric("Latency", f"{l['lat_ms']:.0f} ms" if fresh and l.get("lat_ms") is not None else "–")
        c[2].metric("Reprojection", f"{l['rms_px']} px" if fresh and l.get("rms_px") is not None else "–")
        c[3].metric("Joints seen by 2+ cameras", f"{l.get('joints_ok', 0)}/33" if fresh else "–")
        c[4].metric("Cameras used", ", ".join(map(str, l.get("cams") or [])) if fresh else "–")
        tk = s.get("take")
        if tk and tk["recording"]:
            st.info(f"Recording {tk['file']}: {tk['frames']} poses, {tk['seconds']:.0f} s")
        elif tk:
            st.caption(f"Last take: {tk['file']} ({tk['frames']} poses)")
    live_numbers()
    cfg = (get("/status") or {}).get("config", {})
    on = st.toggle("Draw the 3D pose on each camera's video (magenta)", cfg.get("draw3d", True), key="rig_draw3d")
    if cfg and on != cfg.get("draw3d", True):
        command("/config", {"draw3d": on})
    with st.expander("Record the 3D pose (takes)"):
        st.caption("Saves every 3D pose with its time to data/takes/ on the server (one JSON line per moment). "
                   "Takes can drive a guide avatar later, for example a dance routine to follow.")
        tc = st.columns([3, 1, 1])
        name = tc[0].text_input("Name", "take", key="rig_take_name", label_visibility="collapsed")
        if tc[1].button("Start", disabled=not rs["calibrated"], key="rig_take_start"):
            command("/rig/take", {"action": "start", "name": name})
            st.rerun()
        if tc[2].button("Stop", disabled=not (rs.get("take") or {}).get("recording"), key="rig_take_stop"):
            command("/rig/take", {"action": "stop"})
            st.rerun()
    st.caption("The avatar can follow this 3D pose: Avatar page → Pose source → 3D (all cameras).")
