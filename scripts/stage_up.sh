#!/usr/bin/env bash
# Start (or restart) the RTX stage: the Isaac Sim renderer of the dance game, as a second Kit process in the running
# Isaac Sim container (`isaac-sim`, started by scripts/isaac_up.sh, which mounts ~/isaacsim_exts as
# /isaac-sim/extsUser). Copies isaac/groove.stage there first.
#   scripts/stage_up.sh          then the game page's "Graphics: RTX stage" (or render=isaac) uses it
#   ~/isaacsim_exts/groove.stage/dev/stop.sh     stops it
set -euo pipefail
cd "$(dirname "$0")/.."
dst="$HOME/isaacsim_exts/groove.stage"
if [ -d "$dst" ]; then sh "$dst/dev/stop.sh" || true; sleep 2; fi
rm -rf "$dst"
cp -r isaac/groove.stage "$dst"
chmod -R a+rX "$dst"
sh "$dst/dev/start.sh"
echo "waiting for the stage (about 1-2 minutes) ..."
for i in $(seq 1 60); do
    if curl -s -m 2 http://127.0.0.1:8640/status | grep -q '"ready": true'; then echo "RTX stage ready: control :8640, stream :49300"; exit 0; fi
    sleep 4
done
echo "not ready yet; see: docker exec isaac-sim tail -n 40 /workspace/groove_kit/kit.log"
