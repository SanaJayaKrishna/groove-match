#!/usr/bin/env bash
# Development: a container "groove-dev" with this checkout mounted at /workspace (code changes need no rebuild).
# The game itself does not need this: scripts/groove.sh runs the published image. Run from the repository folder:
#   scripts/container_up.sh            start groove-dev if it is not running (image: GROOVE_DEV_IMAGE)
#   then: scripts/tmux_up.sh, scripts/game_mode.sh on 0 nlf
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
NAME=groove-dev
IMAGE="${GROOVE_DEV_IMAGE:-sanajayakrishna/groove-match:latest}"
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "container $NAME is already running"
elif docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    docker start "$NAME"
else
    # host network: frames on :9870, UI on :8520, pose API on 127.0.0.1:8521, pages on :8522
    docker run -d --name "$NAME" --hostname "$NAME" --network host --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e SERVER_IP="$(hostname -I | awk '{print $1}')" -e GROOVE_PUBLIC_NAME="$(hostname)" \
        -v "$REPO":/workspace -w /workspace --restart unless-stopped \
        "$IMAGE" sleep infinity
fi
docker ps --filter "name=^${NAME}$" --format '{{.Names}}  {{.Image}}  {{.Status}}'
