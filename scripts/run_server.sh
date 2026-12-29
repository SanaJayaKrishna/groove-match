#!/usr/bin/env bash
# The pose server, kept running: if it stops for any reason other than "scripts/groove.sh stop", it is started again
# after 3 s. Runs in the tmux window groove:server (started by groove.sh / game_mode.sh).
#   scripts/run_server.sh --game --cam 0 --engine nlf
cd "$(dirname "$0")/.."
STOP=data/.server_stop
rm -f "$STOP"
while true; do
    docker exec -it groove-dev python server/pose_server.py "$@"
    code=$?
    if [ -f "$STOP" ]; then rm -f "$STOP"; echo "pose server stopped (groove.sh stop)"; break; fi
    echo "$(date +%T) pose server ended (exit $code): starting it again in 3 s (scripts/groove.sh stop to stop it)"
    sleep 3
done
