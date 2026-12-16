#!/usr/bin/env bash
# Co-host a planner VLM + fast visual grounder on one GPU using systemd user units.
#
# Usage:
#   bench/serve_pair.sh start
#   bench/serve_pair.sh status
#   bench/serve_pair.sh stop
#
# Defaults co-host Hcompany/Holo-3.1-4B (FP8, port 8021) + Hcompany/Holo-3.1-0.8B (port 8023)
# on a single 24 GB RTX 4090. Note: vLLM's --gpu-memory-utilization is a ceiling
# on TOTAL GPU usage, so the planner starts first (up to PLANNER_GPU) and the
# grounder starts second (up to GROUNDER_GPU total GPU usage).
# Override via environment variables:
#   VLLM=/path/to/vllm
#   PLANNER_MODEL=Hcompany/Holo-3.1-4B   PLANNER_PORT=8021  PLANNER_GPU=0.50
#   PLANNER_QUANT=fp8                    PLANNER_KV_DTYPE=fp8
#   GROUNDER_MODEL=Hcompany/Holo-3.1-0.8B GROUNDER_PORT=8023 GROUNDER_GPU=0.88
set -euo pipefail

CMD=${1:-status}
VLLM=${VLLM:-vllm}
FLASHINFER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

ENV_ARGS=(VLLM_USE_FLASHINFER_SAMPLER="$FLASHINFER")
if [ -z "${NVCC_PREPEND_FLAGS:-}" ] && [ -x /usr/bin/g++-14 ]; then
  ENV_ARGS+=(
    CC="${CC:-/usr/bin/gcc-14}"
    CXX="${CXX:-/usr/bin/g++-14}"
    CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++-14}"
    "NVCC_PREPEND_FLAGS=-ccbin /usr/bin/g++-14"
  )
elif [ -n "${NVCC_PREPEND_FLAGS:-}" ]; then
  ENV_ARGS+=("NVCC_PREPEND_FLAGS=${NVCC_PREPEND_FLAGS}")
fi

PLANNER_UNIT=openskydive-planner
PLANNER_MODEL=${PLANNER_MODEL:-Hcompany/Holo-3.1-4B}
PLANNER_PORT=${PLANNER_PORT:-8021}
PLANNER_GPU=${PLANNER_GPU:-0.50}
PLANNER_QUANT=${PLANNER_QUANT:-fp8}
PLANNER_KV_DTYPE=${PLANNER_KV_DTYPE:-fp8}
PLANNER_MAX_LEN=${PLANNER_MAX_LEN:-12288}
PLANNER_RAM_GB=${PLANNER_RAM_GB:-16}
PLANNER_NAME=$(basename "$PLANNER_MODEL" | tr '[:upper:]' '[:lower:]')

GROUNDER_UNIT=openskydive-grounder
GROUNDER_MODEL=${GROUNDER_MODEL:-Hcompany/Holo-3.1-0.8B}
GROUNDER_PORT=${GROUNDER_PORT:-8023}
GROUNDER_GPU=${GROUNDER_GPU:-0.88}
GROUNDER_QUANT=${GROUNDER_QUANT:-}
GROUNDER_MAX_LEN=${GROUNDER_MAX_LEN:-4096}
GROUNDER_RAM_GB=${GROUNDER_RAM_GB:-8}
GROUNDER_NAME=$(basename "$GROUNDER_MODEL" | tr '[:upper:]' '[:lower:]')

is_active() {
  systemctl --user is-active --quiet "$1"
}

wait_ready() {
  local unit=$1
  local port=$2
  for _ in $(seq 180); do
    if curl -fsS "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    if ! is_active "$unit"; then
      echo "$unit exited early; recent logs:" >&2
      journalctl --user -u "$unit" -n 40 --no-pager >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "$unit did not become ready on port $port within 180s" >&2
  return 1
}

warmup_server() {
  local port=$1
  local model=$2
  local tiny_png="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
  if ! curl -fsS "http://127.0.0.1:${port}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${model}\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"${tiny_png}\"}},{\"type\":\"text\",\"text\":\"ok\"}]}],\"max_tokens\":1,\"temperature\":0}" \
    >/dev/null 2>&1; then
    echo "note: vision warmup failed on $model (port $port)" >&2
  fi
}

case "$CMD" in
  start)
    if is_active "$PLANNER_UNIT" || is_active "$GROUNDER_UNIT"; then
      echo "stopping existing pair units first..."
      systemctl --user stop "$PLANNER_UNIT" "$GROUNDER_UNIT" 2>/dev/null || true
    fi

    PLANNER_ARGS=(
      serve "$PLANNER_MODEL"
      --host 127.0.0.1 --port "$PLANNER_PORT"
      --served-model-name "$PLANNER_NAME"
      --gpu-memory-utilization "$PLANNER_GPU"
      --max-model-len "$PLANNER_MAX_LEN"
      --max-num-seqs 2
      --limit-mm-per-prompt '{"image": 5, "video": 0}'
      --enable-prefix-caching
      --enable-prompt-tokens-details
      --chat-template-content-format openai
      --enable-auto-tool-choice --tool-call-parser qwen3_coder
      --reasoning-parser qwen3
    )
    if [ -n "$PLANNER_QUANT" ]; then
      PLANNER_ARGS+=(--quantization "$PLANNER_QUANT")
    fi
    if [ "$PLANNER_KV_DTYPE" != "auto" ]; then
      PLANNER_ARGS+=(--kv-cache-dtype "$PLANNER_KV_DTYPE")
    fi

    GROUNDER_ARGS=(
      serve "$GROUNDER_MODEL"
      --host 127.0.0.1 --port "$GROUNDER_PORT"
      --served-model-name "$GROUNDER_NAME"
      --gpu-memory-utilization "$GROUNDER_GPU"
      --max-model-len "$GROUNDER_MAX_LEN"
      --max-num-seqs 1
      --limit-mm-per-prompt '{"image": 1, "video": 0}'
      --enable-prefix-caching
      --enable-prompt-tokens-details
      --chat-template-content-format openai
    )
    if [ -n "$GROUNDER_QUANT" ]; then
      GROUNDER_ARGS+=(--quantization "$GROUNDER_QUANT")
    fi

    systemd-run --user --collect --unit "$PLANNER_UNIT" \
      -p MemoryMax="${PLANNER_RAM_GB}G" -p MemorySwapMax=0 \
      env "${ENV_ARGS[@]}" "$VLLM" "${PLANNER_ARGS[@]}"
    wait_ready "$PLANNER_UNIT" "$PLANNER_PORT"
    warmup_server "$PLANNER_PORT" "$PLANNER_NAME"

    systemd-run --user --collect --unit "$GROUNDER_UNIT" \
      -p MemoryMax="${GROUNDER_RAM_GB}G" -p MemorySwapMax=0 \
      env "${ENV_ARGS[@]}" "$VLLM" "${GROUNDER_ARGS[@]}"
    wait_ready "$GROUNDER_UNIT" "$GROUNDER_PORT"
    warmup_server "$GROUNDER_PORT" "$GROUNDER_NAME"
    echo "pair ready:"
    echo "  planner  ($PLANNER_NAME): http://127.0.0.1:$PLANNER_PORT/v1"
    echo "  grounder ($GROUNDER_NAME): http://127.0.0.1:$GROUNDER_PORT/v1"
    ;;
  status)
    for pair in "$PLANNER_UNIT:$PLANNER_PORT" "$GROUNDER_UNIT:$GROUNDER_PORT"; do
      unit=${pair%%:*}
      port=${pair##*:}
      if is_active "$unit"; then
        models=$(curl -fsS "http://127.0.0.1:${port}/v1/models" 2>/dev/null || echo "not answering yet")
        echo "$unit (port $port): active -> $models"
      else
        echo "$unit (port $port): inactive"
      fi
    done
    ;;
  stop)
    systemctl --user stop "$PLANNER_UNIT" "$GROUNDER_UNIT" 2>/dev/null || true
    echo "stopped"
    ;;
  *)
    echo "usage: $0 {start|status|stop}" >&2
    exit 1
    ;;
esac
