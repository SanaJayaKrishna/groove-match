#!/usr/bin/env bash
# Start NVIDIA Isaac Sim 6.1 (container image nvcr.io/nvidia/isaac-sim:6.1.0) in the background, for the RTX stage.
# The stage is a second Kit process that scripts/stage_up.sh starts inside this container.
#
#   ACCEPT_ISAAC_EULA=1 scripts/isaac_up.sh
#
# Isaac Sim is NVIDIA's software under the NVIDIA Isaac Sim / Omniverse license: pull it yourself from NGC
# (docker login nvcr.io with your NGC API key; https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) and
# read its license. Setting ACCEPT_ISAAC_EULA=1 means you accept it (the container is started with ACCEPT_EULA=Y).
# Folders under ~/docker/isaac-sim are created for its caches, logs and the stage's data (/workspace in the
# container); ~/isaacsim_exts holds the stage extension (/isaac-sim/extsUser). The container runs as uid 1234
# (NVIDIA's default), so those folders must be writable by it.
set -euo pipefail
NAME="${ISAAC_CONTAINER:-isaac-sim}"
IMAGE="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:6.1.0}"
if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then echo "$NAME is running"; exit 0; fi
if [ "${ACCEPT_ISAAC_EULA:-0}" != 1 ]; then
    echo "Isaac Sim is not running. To start it, read NVIDIA's Isaac Sim license and run: ACCEPT_ISAAC_EULA=1 $0"
    exit 1
fi
docker rm "$NAME" >/dev/null 2>&1 || true
D="$HOME/docker/isaac-sim"
mkdir -p "$D"/cache/main "$D"/cache/computecache "$D"/cache/kit "$D"/logs "$D"/config "$D"/data "$D"/pkg "$D"/workspace \
         "$HOME/isaacsim_exts"
if [ "$(stat -c %u "$D/workspace")" != 1234 ]; then
    echo "note: Isaac Sim runs as uid 1234: if it cannot write its caches, run: sudo chown -R 1234:1234 $D"
fi
docker run -dit --name "$NAME" --entrypoint bash --gpus all --network host --restart unless-stopped \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -u 1234:1234 \
    -v "$D"/cache/main:/isaac-sim/.cache:rw \
    -v "$D"/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
    -v "$D"/cache/kit:/isaac-sim/kit/cache:rw \
    -v "$D"/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v "$D"/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v "$D"/data:/isaac-sim/.local/share/ov/data:rw \
    -v "$D"/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -v "$D"/workspace:/workspace:rw \
    -v "$HOME/isaacsim_exts":/isaac-sim/extsUser:ro \
    "$IMAGE" >/dev/null
echo "$NAME started ($IMAGE); the RTX stage: scripts/stage_up.sh"
