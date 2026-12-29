#!/bin/sh
# Groove Match container entrypoint.
#   game    (default) the pose server in dance-game mode: one camera (GROOVE_CAM, default 0), one GPU engine
#           (GROOVE_ENGINE, default: nlf if its weights are there, else yolo26, else mediapipe on the CPU)
#   full    the pose server with every engine and the comparison lab, plus the Streamlit UI on port 8520
#   server  the pose server only, with your own arguments (python server/pose_server.py --help)
#   fetch   only download the assets (avatars; pose models with ACCEPT_MODEL_LICENSES=1), then exit
#   shell   a shell
# On every start: the avatars and (ACCEPT_MODEL_LICENSES=1) the pose models are fetched into /app/data/assets if they
# are not there yet (tools/fetch_assets.py, checksums checked). Keep /app/data on a volume (players, videos, songs,
# downloads). Ports (host network): 9870 camera frames in, 8521 API (127.0.0.1), 8522 web pages, 8523 video, 8520 UI.
set -e
cd /app
mode="${1:-game}"
[ $# -gt 0 ] && shift
mkdir -p data/assets

fetch() {
    python tools/fetch_assets.py --avatars --quiet || echo "[groove] some avatars could not be downloaded (no internet?)"
    if [ "${ACCEPT_MODEL_LICENSES:-0}" = "1" ]; then
        python tools/fetch_assets.py --models --accept-licenses --quiet || echo "[groove] some pose models could not be downloaded"
    else
        echo "[groove] GPU pose models not downloaded: read THIRD_PARTY.md, then start with -e ACCEPT_MODEL_LICENSES=1"
        echo "[groove] (until then the game uses MediaPipe on the CPU)"
        # models fetched earlier (accepted before) stay usable
        python tools/fetch_assets.py --models --accept-licenses --quiet --cache-only 2>/dev/null || true
    fi
}

engine() {
    if [ -n "${GROOVE_ENGINE:-}" ]; then echo "$GROOVE_ENGINE"
    elif [ -f /models/engines/nlf_l_multi.torchscript ]; then echo nlf
    elif [ -f /models/engines/yolo26x-pose.pt ] && [ -f /models/engines/vp3d_1frame.pth ]; then echo yolo26
    else echo mediapipe; fi
}

case "$mode" in
game)
    fetch
    e=$(engine)
    echo "[groove] game mode: camera ${GROOVE_CAM:-0}, engine $e; play at http://${GROOVE_PUBLIC_NAME:-<this-server>}:8522/play"
    exec python server/pose_server.py --game --cam "${GROOVE_CAM:-0}" --engine "$e" "$@"
    ;;
full)
    fetch
    python server/pose_server.py "$@" &
    exec streamlit run app/app.py
    ;;
server)
    fetch
    exec python server/pose_server.py "$@"
    ;;
fetch)
    fetch
    ;;
shell)
    exec bash
    ;;
*)
    exec "$mode" "$@"
    ;;
esac
