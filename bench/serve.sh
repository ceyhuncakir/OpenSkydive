#!/usr/bin/env bash
# Start a vLLM server for one Holo model, for bench/latency.py.
#
# Usage:   bench/serve.sh <hf-repo> [port] [gpu-fraction] [ram-cap-gb]
# Example: bench/serve.sh Hcompany/Holo-3.1-4B 8021 0.90 16
#
# gpu-fraction is the share of the whole card this server may take. Lower it
# when something else is using the GPU. The RAM cap (systemd scope, no swap)
# makes the server die on its own instead of freezing the desktop.
#
# Needs vLLM 0.28 or newer for Holo4. Set VLLM=/path/to/vllm to use a specific install.
set -euo pipefail

MODEL=${1:?usage: serve.sh <hf-repo> [port] [gpu-fraction] [ram-cap-gb]}
PORT=${2:-8021}
GPU_FRACTION=${3:-0.90}
RAM_GB=${4:-16}
VLLM=${VLLM:-vllm}
MAX_LEN=${MAX_LEN:-16384}   # room for 3 full-HD screenshots (about 2,040 tokens each) plus text
NAME=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')

exec systemd-run --user --scope -p MemoryMax="${RAM_GB}G" -p MemorySwapMax=0 \
  "$VLLM" serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name "$NAME" \
  --gpu-memory-utilization "$GPU_FRACTION" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 2 \
  --limit-mm-per-prompt '{"image": 5, "video": 0}' \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --chat-template-content-format openai \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
