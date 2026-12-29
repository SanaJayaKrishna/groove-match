#!/usr/bin/env bash
# Groove Match: the whole game setup on the GPU server, in one command.
#   scripts/groove.sh start      start what is not running: the pose server container (game mode) and the RTX stage
#   scripts/groove.sh stop       stop the RTX stage and the pose server container (the Isaac Sim container stays up)
#   scripts/groove.sh restart    stop, then start: use this when anything misbehaves
#   scripts/groove.sh restart-server | restart-stage    just one of them
#   scripts/groove.sh status     one look at everything
#   scripts/groove.sh logs       the last lines of the pose server and the stage
#   scripts/groove.sh update     pull the newest image and re-create the pose server container
# Settings (environment variables):
#   GROOVE_IMAGE           image (default sanajayakrishna/groove-match:latest)
#   GROOVE_NAME            container name (default groove-match)
#   GROOVE_DATA            docker volume or host folder for players, videos, songs, downloads (default groove-data)
#   GROOVE_CAM             camera index of the dancer (default 0 = the first camera the client sends)
#   GROOVE_ENGINE          nlf | yolo26 | mediapipe (default: the best one whose weights are downloaded)
#   ACCEPT_MODEL_LICENSES  1 = you accept the pose models' licenses (THIRD_PARTY.md): they are downloaded
#   GROOVE_GPUS            docker GPU flag (default "--gpus all"; "" = CPU only: MediaPipe)
#   GROOVE_STAGE           1 = also run the RTX stage in Isaac Sim (default 1 when an isaac-sim container or image exists)
#   GROOVE_PUBLIC_NAME     the server's name for the browser (default: this machine's hostname; see README: YouTube)
# The pose server container restarts by itself after a crash (docker --restart unless-stopped); a watchdog restarts
# the RTX stage if it stops answering for 90 s (not after "stop").
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
IMAGE="${GROOVE_IMAGE:-sanajayakrishna/groove-match:latest}"
NAME="${GROOVE_NAME:-groove-match}"
DATA="${GROOVE_DATA:-groove-data}"
GPUS="${GROOVE_GPUS---gpus all}"
ISAAC="${ISAAC_CONTAINER:-isaac-sim}"
PUBLIC="${GROOVE_PUBLIC_NAME:-$(hostname)}"
API=http://127.0.0.1:8521
STAGE=http://127.0.0.1:8640
STOPPED=/tmp/groove_stopped_$USER
WATCH_PID=/tmp/groove_watch_$USER.pid

say() { echo "[groove] $*"; }
server_up() { curl -s -m 2 "$API/status" >/dev/null; }
engine_ready() { curl -s -m 2 "$API/game/status" | grep -q '"engine_state": "ready"'; }
stage_up() { curl -s -m 2 "$STAGE/status" | grep -q '"ready": true'; }
running() { docker ps --format '{{.Names}}' | grep -qx "$1"; }
exists() { docker ps -a --format '{{.Names}}' | grep -qx "$1"; }
want_stage() {
    if [ -n "${GROOVE_STAGE:-}" ]; then [ "$GROOVE_STAGE" = 1 ]; return; fi
    exists "$ISAAC" || docker image inspect nvcr.io/nvidia/isaac-sim:6.1.0 >/dev/null 2>&1
}

start_server() {
    if running "$NAME"; then
        say "pose server container is running"
    elif exists "$NAME"; then
        docker start "$NAME" >/dev/null && say "pose server container started"
    else
        vendor=()
        if [ -f "$REPO/web/vendor/ov-web-rtc/ov-web-rtc.js" ]; then      # NVIDIA's streaming library, fetched by you
            vendor=(-v "$REPO/web/vendor/ov-web-rtc:/app/web/vendor/ov-web-rtc:ro")
        fi
        # shellcheck disable=SC2086
        docker run -d --name "$NAME" --init --restart unless-stopped $GPUS --network host \
            -e GROOVE_CAM="${GROOVE_CAM:-0}" -e GROOVE_ENGINE="${GROOVE_ENGINE:-}" \
            -e ACCEPT_MODEL_LICENSES="${ACCEPT_MODEL_LICENSES:-0}" -e GROOVE_PUBLIC_NAME="$PUBLIC" \
            -v "$DATA":/app/data "${vendor[@]}" "$IMAGE" game >/dev/null \
            && say "pose server container created ($IMAGE)" || { say "could not start $IMAGE"; return 1; }
    fi
    say "waiting for the pose server (first start: downloads, then about 45 s to load NLF-L)"
    for _ in $(seq 1 300); do server_up && break; sleep 2; done
    server_up || { say "the pose server does not answer: scripts/groove.sh logs"; return 1; }
    for _ in $(seq 1 60); do engine_ready && break; sleep 2; done
    engine_ready && say "pose server ready" || say "pose server up; its pose engine is still loading"
}

stop_server() {
    if running "$NAME"; then docker stop -t 15 "$NAME" >/dev/null && say "pose server stopped"; else say "pose server not running"; fi
}

start_stage() {
    want_stage || { say "no Isaac Sim: the game uses the browser graphics (README: RTX stage)"; return 0; }
    if stage_up; then say "RTX stage is running"; return 0; fi
    running "$ISAAC" || bash scripts/isaac_up.sh || { say "Isaac Sim is not running: browser graphics"; return 1; }
    bash scripts/stage_up.sh | sed 's/^/[groove] /'
}

stop_stage() {
    if running "$ISAAC" && [ -f "$HOME/isaacsim_exts/groove.stage/dev/stop.sh" ]; then
        ISAAC_CONTAINER="$ISAAC" sh "$HOME/isaacsim_exts/groove.stage/dev/stop.sh" >/dev/null
        say "RTX stage stopped"
    fi
}

start_watch() {
    stop_watch
    nohup bash scripts/groove.sh watch >/tmp/groove_watch_$USER.log 2>&1 &
    echo $! >"$WATCH_PID"
}
stop_watch() { [ -f "$WATCH_PID" ] && kill "$(cat "$WATCH_PID")" 2>/dev/null; rm -f "$WATCH_PID"; }

case "${1:-status}" in
start)
    rm -f "$STOPPED"
    start_server
    start_stage
    want_stage && start_watch
    bash scripts/status.sh
    ;;
stop)
    touch "$STOPPED"
    stop_watch
    stop_stage
    stop_server
    ;;
restart)
    bash scripts/groove.sh stop
    sleep 2
    bash scripts/groove.sh start
    ;;
restart-server)
    if exists "$NAME"; then docker restart -t 15 "$NAME" >/dev/null && say "pose server restarted"; fi
    start_server
    ;;
restart-stage)
    stop_stage; sleep 2; start_stage
    ;;
update)
    docker pull "$IMAGE" && { docker rm -f "$NAME" >/dev/null 2>&1; start_server; }
    ;;
status)
    bash scripts/status.sh
    ;;
logs)
    echo "== pose server (docker logs $NAME)"; docker logs --tail 30 "$NAME" 2>&1 | grep -v -E "^(INFO|W0000|I0000|WARNING: \[model_load)"
    echo "== RTX stage"; docker exec "$ISAAC" tail -n 25 /workspace/groove_kit/kit.log 2>/dev/null | cut -c1-200
    ;;
watch)
    miss=0
    while true; do
        sleep 30
        [ -f "$STOPPED" ] && { miss=0; continue; }
        if stage_up || ! running "$ISAAC"; then miss=0; else miss=$((miss + 1)); fi
        if [ "$miss" -ge 3 ]; then say "$(date +%T) RTX stage not answering for 90 s: restarting it"; bash scripts/stage_up.sh; miss=0; fi
    done
    ;;
*)
    sed -n 2,22p "$0"; exit 2 ;;
esac
