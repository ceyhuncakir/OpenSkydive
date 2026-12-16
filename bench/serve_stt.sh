#!/usr/bin/env bash
# Manage the local CPU speech-to-text server (Parakeet TDT INT8 ONNX, 0 MiB VRAM).
#
# Usage:
#   bench/serve_stt.sh start
#   bench/serve_stt.sh status
#   bench/serve_stt.sh stop
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
CMD=${1:-status}
UNIT=openskydive-stt
PORT=${STT_PORT:-8024}
THREADS=${STT_THREADS:-8}
MODEL_DIR=${STT_MODEL_DIR:-${OPENSKYDIVE_STT_MODEL_DIR:-$HOME/.local/share/rustle/models/nemo-parakeet-tdt-0.6b-v3}}

is_active() {
  systemctl --user is-active --quiet "$UNIT"
}

case "$CMD" in
  start)
    if is_active; then
      echo "$UNIT already running on http://127.0.0.1:${PORT}/v1"
      exit 0
    fi
    systemd-run --user --collect --unit "$UNIT" \
      -p MemoryMax=3G -p MemorySwapMax=0 \
      python3 "$HERE/serve_stt.py" --host 127.0.0.1 --port "$PORT" --threads "$THREADS" --model-dir "$MODEL_DIR"
    for _ in $(seq 60); do
      if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "stt ready: http://127.0.0.1:${PORT}/v1"
        exit 0
      fi
      if ! is_active; then
        echo "$UNIT exited early; recent logs:" >&2
        journalctl --user -u "$UNIT" -n 30 --no-pager >&2 || true
        exit 1
      fi
      sleep 0.25
    done
    echo "$UNIT did not become ready on port $PORT within 15s" >&2
    exit 1
    ;;
  status)
    if is_active; then
      info=$(curl -fsS "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null || echo "not answering yet")
      echo "$UNIT (port $PORT): active -> $info"
    else
      echo "$UNIT (port $PORT): inactive"
    fi
    ;;
  stop)
    systemctl --user stop "$UNIT" 2>/dev/null || true
    echo "stopped"
    ;;
  *)
    echo "usage: $0 {start|status|stop}" >&2
    exit 1
    ;;
esac
