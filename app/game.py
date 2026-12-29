"""
Dance game page of the avatar POC: Groove Match · Hook Rush, an adaptive dance game on one camera's live pose:
famous hook steps in four tiers; nail a step and the next one is harder, miss it and the next is easier.

The game runs in the browser (web/game/ with three.js and Web Audio), straight from the pose server's read-only
port 8522, like the avatar page. This page picks the camera and the avatar and embeds the game; "Open full
screen" opens the same game in its own tab (best: press F11 there). Scores and progress are kept in the browser.
"""
import json
import os
from pathlib import Path
from urllib.parse import urlencode

import requests
import streamlit as st

API = os.environ.get("POSE_API", "http://127.0.0.1:8521")
SERVER_IP = os.environ.get("SERVER_IP", "localhost")
STREAM_PORT = int(os.environ.get("STREAM_PORT", "8522"))
WEB = Path(__file__).resolve().parent.parent / "web"


def stream_host():
    if os.environ.get("STREAM_HOST"):
        return os.environ["STREAM_HOST"]
    try:
        host = st.context.headers.get("Host", "") or ""
    except Exception:
        host = ""
    host = host.rsplit(":", 1)[0] if ":" in host and not host.endswith("]") else host
    return host or SERVER_IP


def get_status():
    try:
        r = requests.get(API + "/status", timeout=1.5)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return None


def live(c):
    return bool(c) and c["connected"] and (c["last_frame_age_s"] or 0) < 2.0


def avatars(fan):
    try:
        out = [a for a in json.loads((WEB / "avatars" / "catalog.json").read_text(encoding="utf-8")).get("avatars", [])
               if (WEB / "avatars" / a.get("file", "")).is_file()]
    except (OSError, ValueError):
        out = []
    if fan:
        try:
            chars = json.loads((WEB / "avatars" / "fan" / "costumes.json").read_text(encoding="utf-8")).get("characters", [])
            out += [{"id": c["id"], "label": c.get("label", c["id"]), "group": c.get("group", "Fan-made")} for c in chars]
        except (OSError, ValueError):
            pass
    return out


def stage_status():
    """The RTX stage (Isaac Sim renderer), if it runs on this server."""
    try:
        r = requests.get(os.environ.get("STAGE_API", "http://127.0.0.1:8640") + "/status", timeout=1.0)
        return r.json()
    except (requests.RequestException, ValueError):
        return None


def hooks_info():
    try:
        return json.loads((WEB / "game" / "hooks.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"moves": [], "sources": {}, "tiers": [], "categories": []}


info = hooks_info()
CATS = {c["id"]: c["label"] for c in info.get("categories", [])} or {"mix": "Mix"}


status = get_status()
cams = {c["index"]: c for c in (status or {}).get("cameras", [])}
qp = st.query_params
with st.sidebar:
    st.header("Dance game")
    order = sorted(cams.values(), key=lambda c: (not live(c), -(c["people"] or 0), c["index"]))
    default_cam = order[0]["index"] if order else 0
    cam_choices = list(range(max(4, len(cams))))
    camera = st.selectbox("Camera", cam_choices, index=cam_choices.index(default_cam) if default_cam in cam_choices else 0,
                          format_func=lambda i: f"Camera {i + 1}" + (
                              f" · {cams[i]['people']} {'person' if cams[i]['people'] == 1 else 'people'}"
                              if live(cams.get(i)) else " · not streaming"), key="gm_camera",
                          help="The camera in front of you, facing you: the game uses its pose only.")
    fan = False
    av = avatars(fan)
    ids = [a["id"] for a in av] or ["x_bot"]
    labels = {a["id"]: a["label"] for a in av}
    default_av = qp.get("avatar") if qp.get("avatar") in ids else next((a["id"] for a in av if "x_bot" in a.get("file", "")), ids[0])
    avatar = st.selectbox("Your avatar", ids, index=ids.index(default_av), format_func=lambda i: labels.get(i, i), key="gm_avatar")
    cat = st.selectbox("Dance style", list(CATS), format_func=lambda c: CATS[c], key="gm_cat",
                       help="Which steps the round picks from (you can also change it in the game's menu).")
    n_hooks = st.select_slider("Steps per round", [3, 4, 6, 8], value=4, key="gm_hooks",
                               help="Each step lasts 10 to 15 seconds.")
    render = st.radio("Graphics", ["Auto", "RTX stage (Isaac Sim)", "Browser"], key="gm_render", horizontal=False,
                      help="RTX stage: Isaac Sim draws the avatars, the guide and a concert stage (lights, reflections, "
                           "physics confetti and balloons) and streams it into the game; it must be running "
                           "(scripts/stage_up.sh on the server). Auto uses it when it is running.")
    stage_now = stage_status()
    rtx_chars, rtx_venues = {}, {}
    if stage_now and stage_now.get("ready"):
        rtx_chars = {k: v["label"] for k, v in (stage_now.get("characters") or {}).items() if v.get("installed")}
        rtx_venues = stage_now.get("venues") or {}
    rtx_avatar, venue = "", ""
    if rtx_chars and not render.startswith("Browser"):
        opts = [""] + list(rtx_chars)
        rtx_avatar = st.selectbox("RTX character", opts, key="gm_rtx_avatar",
                                  format_func=lambda k: rtx_chars.get(k, "My avatar (above)"),
                                  help="On the RTX stage, dance as a photoreal digital human (NVIDIA's Reallusion "
                                       "characters: skin, eyes and hair ray traced) instead of your avatar. The "
                                       "browser view keeps your avatar.")
        vopts = ["auto"] + list(rtx_venues)
        venue = st.selectbox("RTX venue", vopts, key="gm_venue",
                             format_func=lambda k: "Auto (changes with the tier)" if k == "auto" else rtx_venues.get(k, k),
                             help="Where the RTX stage stands: the concert light show, or a real place photographed "
                                  "as a 360° HDR image (dance hall, music hall, ballroom, neon studio, circus, park "
                                  "stage, city at night, rooftop) that also lights the dancer. Auto: dance hall at "
                                  "EASY, music hall at MEDIUM, neon studio at HARD, the light show at HEAVY.")
    layout = st.radio("Guide", ["Overlaid on you", "Side by side"], key="gm_layout",
                      help="The see-through guide dances on top of your avatar (match its outline) or next to it.")
    height = st.slider("Game height on this page (px)", 500, 1000, 720, 20, key="gm_height")
    qp["avatar"] = avatar
    qp["fan"] = "1" if fan else "0"

st.title("Groove Match · Hook Rush")
c = cams.get(camera)
if status is None:
    st.error(f"The pose server is not reachable at {API}.")
elif not live(c):
    st.warning(f"Camera {camera + 1} is not streaming. Start the capture client on the PC with the cameras, or pick another "
               f"camera. (You can still look around the menu.)")
base = f"http://{stream_host()}:{STREAM_PORT}"
params = {"cam": int(camera), "avatar": avatar, "layout": "side" if layout == "Side by side" else "ghost", "cat": cat,
          "hooks": n_hooks}
if fan:
    params["fan"] = 1
if render != "Auto":
    params["render"] = "isaac" if render.startswith("RTX") else "browser"
if rtx_avatar:
    params["rtxavatar"] = rtx_avatar
if venue and venue != "auto":
    params["venue"] = venue
url = f"{base}/static/game/index.html?{urlencode(params)}"
stage = stage_status()
if render.startswith("RTX") and not (stage and stage.get("ready")):
    st.warning("The RTX stage is not running, so the game uses the browser graphics. Start it on the server with "
               "`scripts/stage_up.sh` (it runs inside the Isaac Sim container).")
elif stage and stage.get("ready"):
    st.caption(f"RTX stage (Isaac Sim) running: {stage.get('render_fps')} frames/s rendered, streamed at 60/s.")
st.link_button("Open full screen (new tab, then press F11)", url, type="primary")
st.caption("Stand 2.5–3.5 m from the camera so it sees you from head to feet. Raise both hands to start; one hand to "
           "browse. Keys: ← → Enter, Esc, M (sound), G (guide beside / on you).")
st.iframe(url, height=height)

tiers = info.get("tiers", [])
with st.expander("How to play and how you are scored"):
    st.markdown(
        "- **Hook steps, 10 to 15 seconds each.** A round is a run of steps (3 to 8). Every round starts with an "
        "**EASY** step. Match a step well (60 % or more by the time the next one is chosen, a few beats before it ends) "
        "and the next step is one tier harder; below 40 % the next one is easier; in between it stays at that tier.\n"
        "- **Four tiers:** " + ", ".join(f"**{t['name']}** ×{t['mult']:g}" for t in tiers) + " points. The background "
        "changes with every step and climbs with the tier.\n"
        "- **Follow the glowing guide.** It dances the step to the beat; your avatar copies you. Both are shown like a "
        "mirror, so move the same side as the guide on screen.\n"
        "- **Every 2 beats** your pose is compared with the guide's: the directions of your upper arms, forearms, "
        "thighs, shins and torso. Being up to about 0.35 s late (or 0.12 s early) is fine. Body parts that move in "
        "the step count more. Standing still while the guide moves gives at most *OK*.\n"
        "- **Judgements:** PERFECT 100, GREAT 70, GOOD 40, OK 15, MISS 0 points, times the tier and the combo "
        "multiplier (×2 from 4 in a row, ×3 from 8, ×4 from 16). Accuracy gives the stars (★ 50 %, ★★ 70 %, "
        "★★★ 85 %) and the grade (S from 92 %).\n"
        "- **Progress** is saved in this browser: best score per style, steps learned (60 %) and mastered (85 %), "
        "top tier, XP and level, day streak, badges. *Street heavy* unlocks when you first reach HARD. Press **B** in "
        "the menu for the step book.\n"
        "- One camera guesses depth, so steps towards or away from the camera are judged mostly by what shows from "
        "the front.")
moves = info.get("moves", [])
with st.expander(f"Where the {len(moves)} steps come from"):
    st.markdown(
        "- **Street steps** (krump, toprock, locking, popping, house, hip-hop, jazz) are real dancers: the "
        "[AIST++](https://google.github.io/aistplusplus_dataset/) 3D keypoints (Google, CC BY 4.0) of the AIST Dance "
        "Video Database basic dances. Each loop is the median of 12 clips (3 dancers × 4 tempos) on the music's beat "
        "grid (`tools/aist_moves.py`). Checked by `tests/hooks_check.py`: the same step danced by a dancer the loop "
        "was not built from scores 90 % on average.\n"
        "- **Hook steps** (Bollywood, Telugu/Tamil/Malayalam, global dance crazes, viral reels) are our own short "
        "loops *inspired by* the famous steps, written as key poses on a standard skeleton (`tools/hook_steps.py`, "
        "`tools/author_moves.py`). They are simplified versions, not the original choreography, and no film footage "
        "was used.\n"
        "- The music is made in the browser (dhol, tabla, dappu, darbuka, drums and synths), so no song licence is "
        "needed.")
    tier_name = {t["n"]: t["name"] for t in tiers}
    st.dataframe([{"Step": m["label"], "Tier": tier_name.get(m["tier"], m["tier"]),
                   "Styles": ", ".join(CATS.get(c, c) for c in m.get("cats", [])),
                   "Source": "AIST++ (real dancers)" if m.get("source") == "aist" else "made for the game",
                   "Inspired by / from": m.get("ref", ""), "Tempo": f"{m['natural_bpm']:.0f} BPM"}
                  for m in sorted(moves, key=lambda m: (m["tier"], m["label"]))], hide_index=True)
