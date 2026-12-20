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
SLOTS="${NEMOCHONK_SLOTS:-64}"
USE_PY="${NEMOCHONK_USE_PYTHON_SERVER:-0}"

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
PIDFILE="${PIDFILE:-$LOG_DIR/server-${PORT}.pid}"
LOGFILE="${LOGFILE:-$LOG_DIR/server-${PORT}.log}"

usage() {
    cat <<EOF
Usage: $0 {start|stop|restart|status|run|--help} [extra server flags...]

Environment variables:
  MODEL_DIR / NEMOCHONK_MODEL_DIR  Path to model weights (default: \$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  HOST                             Bind host (default: 0.0.0.0)
  PORT                             Bind port (default: 8112)
  MAX_CTX                          Max context per slot (default: 24576)
  NEMOCHONK_SLOTS                  Concurrent KV/GDP slots 1..64 (default: 64, elastic lazy KV)
  NEMOCHONK_USE_PYTHON_SERVER      Set 1 to fall back to legacy Python server.py (default: 0 -> native C++20 nemochonk-http)
  NEMOCHONK_BATCH_K                Batched concurrent MTP depth: 0..3 or -1 Move 37 Ragged R* (default: -1)
  NEMOCHONK_C1_ADAPT               Adaptive MTP depth d=2..6 (default: 1)
  NEMOCHONK_C1_TREE                Speculative caterpillar tree verify B<=7 (default: 1)
  NEMOCHONK_WALD_TREE              Wald-identity Bayes-optimal geometry pruner (default: 1)
  NEMOCHONK_DSA_SB64               SB=64 2-barrier register NAX DSA FlashPrefill (default: 1)
  NEMOCHONK_SPIN_MS                Adaptive GPU completion spin-wait window in ms (default: 25)
EOF
}

ensure_env() {
    if [[ ! -d "$DIR/.venv" ]]; then
        uv sync
    fi
    local need_mlib=0
    if xcrun --find metal >/dev/null 2>&1 && [[ ! -f "$DIR/build/nemochonk.metallib" ]]; then
        need_mlib=1
    fi
    if [[ "$USE_PY" == "1" ]]; then
        if [[ ! -f "$DIR/build/libnemochonk_metal.dylib" || "$need_mlib" == "1" ]]; then
            make -j4 all
        fi
    else
        if [[ ! -f "$DIR/build/nemochonk-http" || "$need_mlib" == "1" ]]; then
            make -j4 all
        fi
    fi
}

launch_cmd() {
    if [[ "$USE_PY" == "1" ]]; then
        "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" --slots "$SLOTS" "$@"
    else
        "$DIR/build/nemochonk-http" \
            --repo-dir "$DIR" --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" --slots "$SLOTS" "$@"
    fi
}

cmd_start() {
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "nemochonk-metal already running (pid $(cat "$PIDFILE"))"
        exit 0
    fi
    ensure_env
    if [[ "$USE_PY" == "1" ]]; then
        nohup caffeinate -dims "$DIR/.venv/bin/python" "$DIR/server.py" \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" --slots "$SLOTS" "$@" \
            > "$LOGFILE" 2>&1 &
    else
        nohup caffeinate -dims "$DIR/build/nemochonk-http" \
            --repo-dir "$DIR" --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" --slots "$SLOTS" "$@" \
            > "$LOGFILE" 2>&1 &
    fi
    echo $! > "$PIDFILE"
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "nemochonk-metal ready on :${PORT} (pid $(cat "$PIDFILE"))"
            exit 0
        fi
        sleep 0.1
    done
    echo "nemochonk-metal failed to become healthy; check $LOGFILE" >&2
    exit 1
}

cmd_stop() {
    if [[ -f "$PIDFILE" ]]; then
        kill "$(cat "$PIDFILE")" 2>/dev/null || true
        rm -f "$PIDFILE"
    fi
    pkill -f "$DIR/build/nemochonk-http" 2>/dev/null || true
    pkill -f "$DIR/server.py" 2>/dev/null || true
    pkill -f "$DIR/tokenizer_helper.py" 2>/dev/null || true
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
        sleep 2
        cmd_start "$@"
        ;;
    status)
        lsof -nP -iTCP:"$PORT" -sTCP:LISTEN || exit 1
        ;;
    run)
        shift || true
        ensure_env
        exec bash -c 'exec "$@"' -- $([[ "$USE_PY" == "1" ]] && echo "$DIR/.venv/bin/python" "$DIR/server.py" || echo "$DIR/build/nemochonk-http" --repo-dir "$DIR") \
            --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" --slots "$SLOTS" "$@"
        ;;
    *)
        ensure_env
        if [[ "$USE_PY" == "1" ]]; then
            exec "$DIR/.venv/bin/python" "$DIR/server.py" \
                --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" --slots "$SLOTS" "$@"
        else
            exec caffeinate -dims "$DIR/build/nemochonk-http" \
                --repo-dir "$DIR" --model-dir "$MODEL_DIR" --host "$HOST" --port "$PORT" --max-ctx "$MAX_CTX" --slots "$SLOTS" "$@"
        fi
        ;;
esac
