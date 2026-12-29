#!/usr/bin/env bash
# One look at the whole setup (only reads). Run on the GPU server: scripts/status.sh
cd "$(dirname "$0")/.."
NAME="${GROOVE_NAME:-groove-match}"
ISAAC="${ISAAC_CONTAINER:-isaac-sim}"
echo "== containers"
docker ps -a --filter "name=^${NAME}$" --filter "name=^${ISAAC}$" --format '{{.Names}}: {{.Status}}  ({{.Image}})' | sed 's/^/   /'
echo "== pose server"
curl -s -m 2 http://127.0.0.1:8521/game/status | python3 -c '
import json, sys
d = json.load(sys.stdin)
mode = "game mode, camera %d, %s" % (d["camera"] + 1, d["active"]) if d.get("game") else "full mode (all cameras, lab)"
cam = "camera connected, %s fps in, %s poses/s, %s ms camera->pose, people %s" % (d.get("fps_in"), d.get("fps_pose"), d.get("total_ms"), d.get("people")) if d.get("connected") else "NO CAMERA: start the camera client on the PC with the cameras"
print("   version %s, %s\n   %s" % (d["version"], mode, cam))' 2>/dev/null || echo "   not answering (scripts/groove.sh logs)"
echo "== RTX stage"
curl -s -m 2 http://127.0.0.1:8640/status | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("   version %s, ready %s, %s fps, venue %s, viewer window %s, stream restarts %s" % (d["version"], d["ready"], d["render_fps"], d["venue"], d["owner"] or "none", d["restreams"]))' 2>/dev/null || echo "   not running (browser graphics; README: RTX stage)"
echo "== songs"
curl -s -m 2 http://127.0.0.1:8522/game/songs | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("   YouTube: %d steps have a song (%d synced on the Song sync page)" % (len(d["songs"]), len(d["changed"])))' 2>/dev/null || echo "   -"
echo "== GPU"
if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/   /'; then :; else echo "   nvidia-smi not available"; fi
echo "Play: http://$(hostname):8522/play   (open it by name, not by IP: YouTube refuses most music videos on pages opened by IP)"
