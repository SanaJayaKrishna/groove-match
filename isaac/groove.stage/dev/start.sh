#!/bin/sh
# Start the Groove Match stage: a second Kit process (its own ports and data folder) inside the running Isaac Sim
# container, so the user's own Isaac Sim session is not touched.
#   dev/start.sh            WebRTC signalling 49300 / media 48300, control 8640, debug (127.0.0.1) 8641
# Log: ~/docker/isaac-sim/workspace/groove_kit/kit.log on the host.
C=${ISAAC_CONTAINER:-isaac-sim}
docker exec -d "$C" sh -c 'mkdir -p /workspace/groove_kit && cd /isaac-sim && exec ./kit/kit /isaac-sim/extsUser/groove.stage/apps/groove.kit --no-window --portable-root /workspace/groove_kit > /workspace/groove_kit/kit.log 2>&1'
echo "starting; log: docker exec $C tail -f /workspace/groove_kit/kit.log"
