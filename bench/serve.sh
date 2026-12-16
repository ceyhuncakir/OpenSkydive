#!/usr/bin/env bash
# Start a vLLM server for one Holo/Qwen VLM model, for bench/latency.py or the harness.
#
# Usage:   bench/serve.sh <hf-repo> [port] [gpu-fraction] [ram-cap-gb]
# Examples:
#   bench/serve.sh Hcompany/Holo-3.1-4B 8021 0.90 16
#   QUANT=fp8 KV_DTYPE=fp8 bench/serve.sh Hcompany/Holo-3.1-9B 8021 0.90 24
#   KV_DTYPE=fp8 bench/serve.sh Hcompany/Holo-3.1-9B-FP8 8021 0.90 24
#
# Optional env vars:
#   QUANT=fp8            Pass --quantization (omit for pre-quantized FP8/AWQ repos or BF16)
#   KV_DTYPE=fp8         Pass --kv-cache-dtype (default: auto; fp8 saves VRAM on RTX 4090)
#   MAX_LEN=16384        Context length (room for 5x 720p or 3x 1080p frames plus text)
#   MAX_IMAGES=5         Max images per prompt
#   TOOL_PARSER=...      Tool call parser (default: qwen3_coder; set to "none" to disable)
#   REASONING_PARSER=... Reasoning parser (default: qwen3; set to "none" to disable)
#   SPEC_CONFIG=...      JSON for --speculative-config (e.g. '{"method":"ngram","num_speculative_tokens":4}')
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
MAX_LEN=${MAX_LEN:-16384}   # room for 3 full-HD or 5+ 720p screenshots plus text
MAX_IMAGES=${MAX_IMAGES:-5}
QUANT=${QUANT:-}
KV_DTYPE=${KV_DTYPE:-auto}
TOOL_PARSER=${TOOL_PARSER:-qwen3_coder}
REASONING_PARSER=${REASONING_PARSER:-qwen3}
SPEC_CONFIG=${SPEC_CONFIG:-}
NAME=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')

# vLLM's FlashInfer sampler compiles CUDA code on first use, with the system's
# gcc. A gcc newer than the CUDA toolkit supports makes that fail and the server
# die at start (seen with gcc 15 and CUDA 12.9), so use the built-in sampler
# and point nvcc at g++-14 when available (needed for FlashInfer FP8 JIT kernels).
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
if [ -z "${NVCC_PREPEND_FLAGS:-}" ] && [ -x /usr/bin/g++-14 ]; then
  export CC="${CC:-/usr/bin/gcc-14}"
  export CXX="${CXX:-/usr/bin/g++-14}"
  export CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++-14}"
  export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-14"
fi

ARGS=(
  serve "$MODEL"
  --host 127.0.0.1 --port "$PORT"
  --served-model-name "$NAME"
  --gpu-memory-utilization "$GPU_FRACTION"
  --max-model-len "$MAX_LEN"
  --max-num-seqs 2
  --limit-mm-per-prompt "{\"image\": $MAX_IMAGES, \"video\": 0}"
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --chat-template-content-format openai
)

if [ -n "$QUANT" ]; then
  ARGS+=(--quantization "$QUANT")
fi
if [ "$KV_DTYPE" != "auto" ]; then
  ARGS+=(--kv-cache-dtype "$KV_DTYPE")
fi
if [ "$TOOL_PARSER" != "none" ]; then
  ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
fi
if [ "$REASONING_PARSER" != "none" ]; then
  ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi
if [ -n "$SPEC_CONFIG" ]; then
  ARGS+=(--speculative-config "$SPEC_CONFIG")
fi

exec systemd-run --user --scope -p MemoryMax="${RAM_GB}G" -p MemorySwapMax=0 \
  "$VLLM" "${ARGS[@]}"
