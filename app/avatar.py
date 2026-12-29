"""
Avatar page of the avatar POC (phase 2): a rigged 3D avatar that follows the person in front of one camera.

The page itself only holds the settings. The avatar runs in the browser (web/avatar/avatar.js with three.js): it
loads the model and the landmarks straight from the pose server's read-only port 8522 (/static, /events), so it
moves at the camera rate without Streamlit re-running anything.
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.environ.get("POSE_API", "http://127.0.0.1:8521")
SERVER_IP = os.environ.get("SERVER_IP", "localhost")
STREAM_PORT = int(os.environ.get("STREAM_PORT", "8522"))
AVATAR_DIR = Path(__file__).resolve().parent.parent / "web" / "avatars"
MODEL_TYPES = (".glb", ".vrm", ".fbx")
FAN_GROUPS = []
GROUPS = ["Male", "Female", "Other", *FAN_GROUPS, "Added"]
VIEWS = {"Avatar on the video": "overlay", "Avatar only": "avatar", "Side by side": "side"}
SOURCES = ["One camera", "3D (all cameras)"]
VIEW_HEIGHT = 600
SCENES = {"none": "Plain (grid)", "studio": "Sunny studio", "neon": "Neon grid", "beach": "Sunset beach",
          "space": "Space station", "city": "Rooftop city", "forest": "Green park", "disco": "Disco club",
          "snow": "Snow peak"}

PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<style>
 html,body{margin:0;height:100%;background:transparent;color:#e8eaed;font:13px "Source Sans Pro",system-ui,sans-serif;overflow:hidden}
 #root{position:absolute;inset:0 0 30px 0;display:flex;gap:10px;justify-content:center;align-items:flex-start}
 .stage{position:relative;background:#000;border-radius:8px;overflow:hidden;flex:none}
 .stage img,.stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
 #msg{position:absolute;left:0;right:0;bottom:4px;text-align:center;color:#a8b0bb}
</style>
<script type="importmap">{"imports":{"three":"__BASE__/static/vendor/three/three.module.js",
 "three/addons/":"__BASE__/static/vendor/three/addons/"}}</script>
</head><body><div id="root"></div><div id="msg">Loading…</div>
<script type="module">
import { start } from "__BASE__/static/avatar/avatar.js";
start(__CFG__).catch((e) => {
  document.getElementById("msg").textContent = "Avatar failed: " + e.message;
  window.__avatar = { state: "error", error: String(e) };
});
</script>
<script>
setTimeout(() => { if (!window.__avatarStarted) document.getElementById("msg").textContent =
  "Cannot load the avatar code from __BASE__ (is the pose server running, and port __PORT__ reachable?)"; }, 8000);
</script>
</body></html>"""


def load_avatars(fan=False):
    """Avatars from web/avatars/catalog.json (in its order), then any other model file put in that folder
    (and the fan-made characters when asked)."""
    try:
        catalog = json.loads((AVATAR_DIR / "catalog.json").read_text(encoding="utf-8")).get("avatars", [])
    except (OSError, ValueError):
        catalog = []
    listed = {a.get("file") for a in catalog}
    found = []
    for a in catalog:
        if a.get("file") and (AVATAR_DIR / a["file"]).is_file():
            found.append(dict(a, group=a.get("group") if a.get("group") in GROUPS else "Other"))
    for f in sorted(AVATAR_DIR.iterdir()) if AVATAR_DIR.is_dir() else []:
        if f.suffix.lower() in MODEL_TYPES and f.name not in listed and f.is_file():
            found.append({"id": f.stem, "label": f.stem.replace("_", " ").replace("-", " ").strip().title(),
                          "group": "Added", "file": f.name, "credit": "added to web/avatars",
                          "licence": "check the licence of this model"})
    for a in found:
        a["version"] = int((AVATAR_DIR / a["file"]).stat().st_mtime)
        thumb = AVATAR_DIR / "thumbs" / f"{a['id']}.jpg"
        a["thumb"] = str(thumb) if thumb.is_file() else None
    found.sort(key=lambda a: GROUPS.index(a["group"]))     # stable: catalog order within a group
    return found


def get_status():
    try:
        r = requests.get(API + "/status", timeout=1.5)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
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


def live(c):
    return bool(c) and c["connected"] and (c["last_frame_age_s"] or 0) < 2.0


def get_rig():
    try:
        r = requests.get(API + "/rig/status", timeout=1.5)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None


status = get_status()
cams = {c["index"]: c for c in (status or {}).get("cameras", [])}
# links can pick the avatar and the view: /avatar?avatar=female_seed_san&view=avatar (fan-made ones: &fan=1)
qp = st.query_params
if "av_fan" not in st.session_state:
    st.session_state["av_fan"] = qp.get("fan") == "1" or str(qp.get("avatar", "")).startswith("fan_")
with st.sidebar:
    st.header("Avatar")
    fan = False
avatars = load_avatars(fan)
if not avatars:
    st.error(f"No avatar models found in {AVATAR_DIR}.")
    st.stop()
by_id = {a["id"]: a for a in avatars}
if "av_model" not in st.session_state and qp.get("avatar") in by_id:
    st.session_state["av_model"] = qp.get("avatar")
if st.session_state.get("av_model") not in (None, *by_id):   # e.g. a fan-made one after switching them off
    del st.session_state["av_model"]
view_of = {v: k for k, v in VIEWS.items()}
if "av_view" not in st.session_state and qp.get("view") in view_of:
    st.session_state["av_view"] = view_of[qp.get("view")]

with st.sidebar:
    avatar_id = st.selectbox("Avatar", list(by_id), key="av_model",
                             format_func=lambda i: f"{by_id[i]['group']} · {by_id[i]['label']}")
    chosen = by_id[avatar_id]
    qp["avatar"] = avatar_id                          # the address bar keeps the choice for reloads and links
    if chosen["thumb"]:
        st.image(chosen["thumb"], width=150)
    st.caption(f"{chosen['credit']}. Licence: {chosen['licence']}.")
    rig = get_rig() or {}
    if "av_source" not in st.session_state:
        st.session_state["av_source"] = SOURCES[1] if (qp.get("source") == "3d" or (
            rig.get("calibrated") and qp.get("source") != "camera")) else SOURCES[0]
    source_label = st.radio("Pose source", SOURCES, key="av_source", horizontal=True,
                            help="3D: the pose triangulated from all calibrated cameras (3D setup page): real depth, "
                                 "hidden limbs seen by another camera, and the avatar walks where you walk.")
    source = "3d" if source_label == SOURCES[1] else "camera"
    qp["source"] = source
    # start on the camera that sees someone
    order = sorted(cams.values(), key=lambda c: (not live(c), -(c["people"] or 0), c["index"]))
    default_cam = order[0]["index"] if order else 0
    cam_choices = list(range(max(4, len(cams))))
    camera = st.selectbox("Camera" if source == "camera" else "Camera for the video", cam_choices, index=cam_choices.index(default_cam) if default_cam in cam_choices else 0,
                          format_func=lambda i: f"Camera {i + 1}" + (
                              f" · {cams[i]['people']} {'person' if cams[i]['people'] == 1 else 'people'}"
                              if live(cams.get(i)) else " · not streaming"), key="av_camera")
    view_label = st.radio("View", list(VIEWS), key="av_view")
    if source == "3d" and VIEWS[view_label] == "overlay":
        st.caption("In 3D the avatar stands in the room: the view on the video is replaced by *Side by side*.")
    qp["view"] = VIEWS[view_label]
    skeleton = st.toggle("Show the 2D skeleton on the video", False, key="av_skeleton")
    opacity = st.slider("Avatar opacity", 0.2, 1.0, 1.0, 0.05, key="av_opacity",
                        help="Below 1 you can see the person through the avatar, to judge how well it follows.")
    smoothing = st.slider("Smoothing", 0.0, 1.0, 0.5, 0.05, key="av_smoothing",
                          help="Higher: steadier avatar but more lag. Lower: quicker but shakier.")
    vis = st.slider("Ignore limbs below visibility", 0.0, 1.0, 0.5, 0.05, key="av_vis",
                    help="A limb whose landmarks MediaPipe is not sure about (hidden, out of the frame) stays in "
                         "the avatar's rest pose instead of flailing.")
    scene_id = st.selectbox("Scene (around the avatar)", list(SCENES), format_func=SCENES.get, key="av_scene",
                            index=list(SCENES).index(qp.get("scene")) if qp.get("scene") in SCENES else 1,
                            help="The surroundings in the avatar-only and side-by-side views (not on the video).")
    qp["scene"] = scene_id
    cycle = st.select_slider("Change the scene every", [0, 10, 20, 30, 60], value=0, key="av_cycle",
                             format_func=lambda s: "never" if s == 0 else f"{s} s")
    mirror = st.toggle("Mirror the avatar-only view", False, key="av_mirror",
                       help="Like a mirror: when you raise your right hand, the avatar's hand on your right rises.")

st.title("Avatar on the live pose")
c = cams.get(camera)
mode = VIEWS[view_label]
if source == "3d" and mode == "overlay":
    mode = "side"
if status is None:
    st.error(f"The pose server is not reachable at {API}.")
elif source == "3d":
    l3 = rig.get("live3d") or {}
    if not rig.get("calibrated"):
        st.warning("No room calibration yet: calibrate the cameras on the 3D setup page, or pick *One camera*.")
    elif l3.get("person") and (l3.get("age_s") or 9) < 2:
        first = ((rig.get("room") or {}).get("order") or [""])[0]
        ref = next((c["camera"] for c in rig.get("cameras", []) if c["serial"] == first), 1)
        st.caption(f"3D from cameras {', '.join(map(str, l3.get('cams') or []))} · {l3.get('fps') or 0:.0f} poses/s · "
                   f"{l3.get('joints_ok', 0)}/33 joints seen by two or more cameras. The avatar walks where you walk; "
                   f"facing camera {ref} means facing you in the view.")
    else:
        st.info("3D is calibrated; waiting for a person seen by two or more cameras.")
elif not live(c):
    st.warning(f"Camera {camera + 1} is not streaming. Start the capture client on the PC with the cameras, or pick "
               f"another camera.")
else:
    st.caption(f"Camera {camera + 1} · {c['fps_pose']:.0f} poses/s · {c['people']} "
               f"{'person' if c['people'] == 1 else 'people'} in view. One camera: the avatar's turns towards or "
               f"away from the camera are estimated, and the face is not tracked.")

base = f"http://{stream_host()}:{STREAM_PORT}"
cfg = {"base": base, "camera": int(camera), "file": chosen["file"], "version": chosen["version"],
       "costume": chosen.get("costume"), "source": source,
       "avatarLabel": chosen["label"],
       "mode": mode, "skeleton": bool(skeleton), "opacity": float(opacity),
       "smoothing": float(smoothing), "vis": float(vis), "mirror": bool(mirror),
       "scene": scene_id, "sceneCycle": int(cycle)}
components.html(PAGE.replace("__BASE__", base).replace("__PORT__", str(STREAM_PORT))
                .replace("__CFG__", json.dumps(cfg)), height=VIEW_HEIGHT)

with st.expander("How the avatar follows you"):
    st.markdown(
        "- MediaPipe gives 33 landmarks per frame: image positions and a 3D estimate in metres (origin between "
        "the hips). With one camera the depth is a learned guess, so movements towards or away from the camera "
        "are the least accurate.\n"
        "- Every frame the avatar starts from its rest pose. The hips and spine turn to match your hip and shoulder "
        "lines, the head turns with your ears and nose, and each upper arm, forearm, hand, thigh, shin and foot "
        "is aimed along the matching segment of your body. Twisting a forearm is not visible from these "
        "landmarks, so it is not copied.\n"
        "- On the video, the avatar is scaled with your torso (seen in 2D and in 3D) and placed on your hips. "
        "Its body proportions are its own, so hands and feet land near yours, not exactly on them.\n"
        "- Limbs MediaPipe cannot see well (hidden by a desk, outside the frame) keep the rest pose.\n"
        "- Hair, clothes and faces do not move by themselves (no cloth or hair physics, no facial expressions).")

with st.expander(f"The {len(avatars)} avatars, their licences, and adding your own"):
    st.dataframe([{"Avatar": a["label"], "Group": a["group"], "File": a["file"], "Credit": a["credit"],
                   "Licence": a["licence"]} for a in avatars], hide_index=True)
    st.markdown(
        "**Add your own.** Put a model file in `web/avatars/` of the repository on the server (the live checkout "
        "`~/groove_match/web/avatars/`), then reload this page. It is listed under *Added*. To give it a name, "
        "a group, a credit and a thumbnail, add it to `web/avatars/catalog.json` and `web/avatars/thumbs/`.\n"
        "- `.glb` or `.fbx` with a Mixamo skeleton: any character downloaded from mixamo.com (free Adobe "
        "account; *FBX Binary*, *With Skin*, T-pose), or any model auto-rigged there.\n"
        "- `.vrm`: a character made in VRoid Studio (free), or a VRM model whose licence allows your use.\n"
        "- Use only models whose licence allows it. A real person's likeness needs their consent; film and "
        "game characters belong to their studios.")
