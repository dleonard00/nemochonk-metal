#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

# Model path and server configuration (override via env vars or CLI flags)
if [[ -n "${NEMOCHONK_MODEL_DIR:-}" ]]; then
    MODEL_DIR="$NEMOCHONK_MODEL_DIR"
elif [[ -n "${MODEL_DIR:-}" ]]; then
    MODEL_DIR="$MODEL_DIR"
elif [[ -d "/Users/Shared/ai/models/mistralai/NemoChonk-Nano-95B-A7B-Preview" ]]; then
    MODEL_DIR="/Users/Shared/ai/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"
elif [[ -d "$HOME/apps/ai/models/mistralai/NemoChonk-Nano-95B-A7B-Preview" ]]; then
    MODEL_DIR="$HOME/apps/ai/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"
else
    MODEL_DIR="$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"
fi
export MODEL_DIR
export NEMOCHONK_MODEL_DIR="$MODEL_DIR"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8112}"
MAX_CTX="${MAX_CTX:-24576}"

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
PIDFILE="${PIDFILE:-$LOG_DIR/server-${PORT}.pid}"
LOGFILE="${LOGFILE:-$LOG_DIR/server-${PORT}.log}"

usage() {
    cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server.py flags...]

Environment variables:
  MODEL_DIR / NEMOCHONK_MODEL_DIR  Path to model weights (default: \$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  HOST                             Bind host (default: 0.0.0.0)
  PORT                             Bind port (default: 8112)
  MAX_CTX                          Max context per slot (default: 24576)
  NEMOCHONK_BATCH_K                Batched concurrent MTP depth: 0..3 or -1 Move 37 Ragged R* (default: -1)
  NEMOCHONK_C1_ADAPT               Adaptive MTP depth d=2..5 (default: 1)
  NEMOCHONK_C1_TREE                2-branch speculative tree verify B=5 (default: 1)
  NEMOCHONK_C1_LEAF                Extra leaf branch exploration (default: 0)
EOF
}

ensure_env() {
    if [[ ! -d "$DIR/.venv" ]]; then
        uv sync
    fi
    if [[ ! -f "$DIR/build/libnemochonk_metal.dylib" ]]; then
        make -j4 all
    fi
}

cmd_start() {
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "nemochonk-metal already running (pid $(cat "$PIDFILE"))"
        exit 0
    fi
    ensure_env
    nohup "$DIR/.venv/bin/python" "$DIR/server.py" \
        --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@" \
        > "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "nemochonk-metal ready on :${PORT} (pid $(cat "$PIDFILE"))"
            exit 0
        fi
        sleep 0.5
    done
    echo "nemochonk-metal failed to become healthy; check $LOGFILE" >&2
    exit 1
}

cmd_stop() {
    if [[ -f "$PIDFILE" ]]; then
        kill "$(cat "$PIDFILE")" 2>/dev/null || true
        rm -f "$PIDFILE"
    fi
    pkill -f "$DIR/server.py" 2>/dev/null || true
    local pids
    pids=$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)
    if [[ -n "$pids" ]]; then kill $pids 2>/dev/null || true; fi
}

case "${1:-run}" in
    -h|--help|help)
        usage
        ;;
    start)
        shift || true
        cmd_start "$@"
        ;;
    stop)
        cmd_stop
        ;;
    restart)
        shift || true
        cmd_stop
        cmd_start "$@"
        ;;
    status)
        lsof -nP -iTCP:"$PORT" -sTCP:LISTEN || exit 1
        ;;
    run)
        shift || true
        ensure_env
        exec "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@"
        ;;
    *)
        ensure_env
        exec "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" "$@"
        ;;
esac
