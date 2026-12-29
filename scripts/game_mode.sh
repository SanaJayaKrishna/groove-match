#!/usr/bin/env bash
# Switch gpu-host between the realtime dance-game setup and the full setup. Run on the GPU server from the repo folder.
#   scripts/game_mode.sh on [CAM] [ENGINE]   pose server in --game mode: one camera (default 0 = camera 1), one GPU
#                                   engine (default nlf; or yolo26) loaded at start, frames decoded on the GPU, no
#                                   drawing, no engine lab; the
#                                   Streamlit UI stopped; the RTX stage started if it is not running.
#                                   Play: http://$(hostname):8522/play
#   scripts/game_mode.sh off        the full setup again: pose server with every engine and the lab, Streamlit UI.
set -euo pipefail
cd "$(dirname "$0")/.."
S=groove
mode="${1:-on}"
restart_server() {
    touch data/.server_stop                       # the running loop (run_server.sh) ends instead of restarting
    tmux send-keys -t "$S:server" C-c
    sleep 3
    tmux send-keys -t "$S:server" C-c; sleep 1
    tmux send-keys -t "$S:server" "bash scripts/run_server.sh $1" Enter       # restarted by itself if it crashes
    for _ in $(seq 1 30); do curl -s -m 2 http://127.0.0.1:8521/status >/dev/null && return 0; sleep 1; done
    echo "pose server did not answer"; return 1
}
case "$mode" in
on)
    cam="${2:-0}"
    engine="${3:-nlf}"
    restart_server "--game --cam $cam --engine $engine"
    curl -s -m 3 -X POST -d '{"model": "heavy"}' http://127.0.0.1:8521/config >/dev/null || true   # only the fallback
    tmux send-keys -t "$S:ui" C-c
    tmux send-keys -t "$S:ui" "# Streamlit UI stopped for game mode; scripts/game_mode.sh off brings it back" Enter
    if ! curl -s -m 2 http://127.0.0.1:8640/status | grep -q '"ready": true'; then bash scripts/stage_up.sh; fi
    echo -n "loading $engine on the GPU"
    for _ in $(seq 1 60); do
        curl -s -m 2 http://127.0.0.1:8521/game/status | grep -q '"engine_state": "ready"' && break; echo -n "."; sleep 2
    done
    echo
    curl -s -m 2 http://127.0.0.1:8521/game/status; echo
    echo "game mode on: http://gpu-host:8522/play"
    ;;
off)
    restart_server ""
    curl -s -m 3 -X POST -d '{"model": "heavy"}' http://127.0.0.1:8521/config >/dev/null || true
    tmux send-keys -t "$S:ui" C-c
    tmux send-keys -t "$S:ui" "docker exec -it groove-dev streamlit run app/app.py" Enter
    echo "full setup: UI http://$(hostname):8520"
    ;;
*) echo "usage: scripts/game_mode.sh on [CAM] [ENGINE] | off"; exit 2 ;;
esac
