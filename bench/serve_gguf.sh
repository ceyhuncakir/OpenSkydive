#!/usr/bin/env bash
# Start a llama.cpp (llama-server) instance for quantized GGUF VLMs such as Holo4-35B-A3B-GGUF.
#
# Usage:
#   bench/serve_gguf.sh <hf-repo[:quant]> [port] [ctx] [ram-cap-gb]
#   bench/serve_gguf.sh <model.gguf> <mmproj.gguf> [port] [ctx] [ram-cap-gb]
#
# Examples:
#   bench/serve_gguf.sh Hcompany/Holo4-35B-A3B-GGUF:Q4_K_M 8021 12288 28
#   bench/serve_gguf.sh ./Holo4-35B-A3B-IQ4_XS.gguf ./mmproj-F16.gguf 8021 12288 28
#
# Optional env vars:
#   LLAMA_SERVER=llama-server   Binary to run
#   KV_TYPE=q8_0                KV cache quantization (q8_0 or f16)
#   EXTRA_ARGS="..."            Extra flags appended to llama-server
set -euo pipefail

MODEL=${1:?usage: serve_gguf.sh <hf-repo[:quant]|model.gguf> [mmproj.gguf] [port] [ctx] [ram-cap-gb]}
LLAMA_SERVER=${LLAMA_SERVER:-llama-server}
KV_TYPE=${KV_TYPE:-q8_0}

if [ ! -f "$MODEL" ] && [[ "$MODEL" == */* ]]; then
  PORT=${2:-8021}
  CTX=${3:-${CTX:-12288}}
  RAM_GB=${4:-28}
  MODEL_ARGS=(-hf "$MODEL")
else
  MMPROJ=${2:?usage: serve_gguf.sh <model.gguf> <mmproj.gguf> [port] [ctx] [ram-cap-gb]}
  PORT=${3:-8021}
  CTX=${4:-${CTX:-12288}}
  RAM_GB=${5:-28}
  MODEL_ARGS=(-m "$MODEL" --mmproj "$MMPROJ")
fi

ARGS=(
  "${MODEL_ARGS[@]}"
  -ngl 99
  -fa on
  --cache-type-k "$KV_TYPE"
  --cache-type-v "$KV_TYPE"
  --jinja
  --host 127.0.0.1
  --port "$PORT"
  -c "$CTX"
  --parallel 1
)

if [ -n "${EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA=($EXTRA_ARGS)
  ARGS+=("${EXTRA[@]}")
fi

exec systemd-run --user --scope -p MemoryMax="${RAM_GB}G" -p MemorySwapMax=0 \
  "$LLAMA_SERVER" "${ARGS[@]}"
