#!/usr/bin/env bash
# Development: the tmux session "groove" with the pose server (full mode), the Streamlit UI and a shell in groove-dev.
#   scripts/tmux_up.sh        then:  tmux attach -t groove     (Ctrl+b n / p to switch windows, Ctrl+b d to leave)
set -euo pipefail
cd "$(dirname "$0")/.."
S=groove
if tmux has-session -t "$S" 2>/dev/null; then
    echo "tmux session '$S' already exists:  tmux attach -t $S"
    exit 0
fi
tmux new-session -d -s "$S" -n server -c "$(pwd)"
tmux send-keys -t "$S:server" "bash scripts/run_server.sh" Enter
tmux new-window -t "$S" -n ui -c "$(pwd)"
tmux send-keys -t "$S:ui" "docker exec -it groove-dev streamlit run app/app.py" Enter
tmux new-window -t "$S" -n shell -c "$(pwd)"
tmux send-keys -t "$S:shell" "docker exec -it groove-dev bash" Enter
tmux select-window -t "$S:server"
echo "tmux session '$S' started:  tmux attach -t $S"
echo "UI: http://$(hostname):8520   game: http://$(hostname):8522/play"
