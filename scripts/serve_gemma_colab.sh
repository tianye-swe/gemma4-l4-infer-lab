#!/usr/bin/env bash
set -euo pipefail

# Default config for google/gemma-4-E4B-it on a single Colab L4 (24GB)
# Optional speculative decoding (MTP) draft model:
#   EXTRA_ARGS="--speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-E4B-it-assistant --speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-eagle-topk 1" ./scripts/serve_gemma_colab.sh
MODEL_PATH="${MODEL_PATH:-google/gemma-4-E4B-it}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MEM_FRACTION="${MEM_FRACTION:-0.8}"
REASONING_PARSER="${REASONING_PARSER:-gemma4}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-gemma4}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Auto-switch to float16 on T4 (Turing does not support native BF16 Tensor Cores)
DTYPE_FLAG=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || true)"
  echo "Detected GPU: ${GPU_NAME}"
  if echo "${GPU_NAME}" | grep -qi "T4"; then
    DTYPE_FLAG="--dtype float16"
    echo "T4 detected -> adding ${DTYPE_FLAG}"
  fi
fi

echo "Launching SGLang server:"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  HOST=${HOST} PORT=${PORT}"
echo "  MEM_FRACTION=${MEM_FRACTION}"
echo "  REASONING_PARSER=${REASONING_PARSER}"
echo "  TOOL_CALL_PARSER=${TOOL_CALL_PARSER}"
echo "  EXTRA_ARGS=${EXTRA_ARGS}"

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tp-size 1 \
  --mem-fraction-static "${MEM_FRACTION}" \
  --reasoning-parser "${REASONING_PARSER}" \
  --tool-call-parser "${TOOL_CALL_PARSER}" \
  --trust-remote-code \
  --enable-metrics \
  --log-requests \
  ${DTYPE_FLAG} \
  ${EXTRA_ARGS}
