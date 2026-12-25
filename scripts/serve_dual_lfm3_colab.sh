#!/usr/bin/env bash
set -euo pipefail

# Launch 2 LiquidAI/LFM3-1.7B SGLang workers on a single Colab L4 (24GB)
# for Lv.9: Round-Robin vs Prefix-Aware routing + Failover experiments.
MODEL_PATH="${MODEL_PATH:-LiquidAI/LFM3-1.7B}"
HOST="${HOST:-127.0.0.1}"
PORT1="${PORT1:-8001}"
PORT2="${PORT2:-8002}"
MEM_FRACTION="${MEM_FRACTION:-0.38}"
REASONING_PARSER="${REASONING_PARSER:-qwen3-thinking}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

DTYPE_FLAG=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || true)"
  echo "Detected GPU: ${GPU_NAME}"
  if echo "${GPU_NAME}" | grep -qi "T4"; then
    DTYPE_FLAG="--dtype float16"
    echo "T4 detected -> adding ${DTYPE_FLAG}"
  fi
fi

mkdir -p logs

echo "Launching 2 SGLang workers for ${MODEL_PATH}:"
echo "  worker-1: http://${HOST}:${PORT1} (mem-fraction=${MEM_FRACTION}, log=logs/worker1.log)"
echo "  worker-2: http://${HOST}:${PORT2} (mem-fraction=${MEM_FRACTION}, log=logs/worker2.log)"

python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT1}" \
  --tp-size 1 \
  --mem-fraction-static "${MEM_FRACTION}" \
  --reasoning-parser "${REASONING_PARSER}" \
  --trust-remote-code \
  --enable-metrics \
  --log-requests \
  ${DTYPE_FLAG} \
  ${EXTRA_ARGS} > logs/worker1.log 2>&1 &
PID1=$!

python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT2}" \
  --tp-size 1 \
  --mem-fraction-static "${MEM_FRACTION}" \
  --reasoning-parser "${REASONING_PARSER}" \
  --trust-remote-code \
  --enable-metrics \
  --log-requests \
  ${DTYPE_FLAG} \
  ${EXTRA_ARGS} > logs/worker2.log 2>&1 &
PID2=$!

cleanup() {
  echo "Stopping workers (${PID1}, ${PID2})..."
  kill "${PID1}" "${PID2}" 2>/dev/null || true
  wait "${PID1}" "${PID2}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "Workers started: PID1=${PID1}, PID2=${PID2}"
echo "Test readiness with:"
echo "  curl -s http://${HOST}:${PORT1}/health && curl -s http://${HOST}:${PORT2}/health"
echo "Start router with:"
echo "  python3 scripts/router_demo.py --strategy prefix-aware --backends http://${HOST}:${PORT1},http://${HOST}:${PORT2}"
echo "Press Ctrl+C to stop both workers."

wait -n "${PID1}" "${PID2}"
