#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-LiquidAI/LFM3-1.7B}"
MEM_FRACTION="${MEM_FRACTION:-0.42}"
PORT1="${PORT1:-8001}"
PORT2="${PORT2:-8002}"
MAX_BS="${MAX_BS:-16}"
LOG_DIR="${LOG_DIR:-/content/logs}"
mkdir -p "$LOG_DIR"

echo "Starting worker 1 on :$PORT1 (mem_fraction=$MEM_FRACTION)..."
python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT1" \
  --trust-remote-code \
  --mem-fraction-static "$MEM_FRACTION" \
  --cuda-graph-max-bs-decode "$MAX_BS" \
  --dtype bfloat16 \
  > "$LOG_DIR/worker_${PORT1}.log" 2>&1 &
PID1=$!

echo "Starting worker 2 on :$PORT2 (mem_fraction=$MEM_FRACTION)..."
python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT2" \
  --trust-remote-code \
  --mem-fraction-static "$MEM_FRACTION" \
  --cuda-graph-max-bs-decode "$MAX_BS" \
  --dtype bfloat16 \
  > "$LOG_DIR/worker_${PORT2}.log" 2>&1 &
PID2=$!

echo "$PID1" > "$LOG_DIR/worker_${PORT1}.pid"
echo "$PID2" > "$LOG_DIR/worker_${PORT2}.pid"

for port in "$PORT1" "$PORT2"; do
  echo "Waiting for worker on :$port ..."
  for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "Worker :$port is HEALTHY"
      break
    fi
    sleep 2
  done
done

echo "Dual LFM3 workers ready: PID1=$PID1 (:$PORT1), PID2=$PID2 (:$PORT2)"
