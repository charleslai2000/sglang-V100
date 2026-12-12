#!/usr/bin/env bash
# Launch the v1.0 PoC for E068 (E066 cognitive chain acceptance).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M01="$ROOT/../M01-v100-v100-compat"
PORT="${E068_PORT:-31700}"
EVIDENCE="${SGLANG_E066_TX_EVIDENCE_FILE:-${E068_TX_EVIDENCE_FILE:-/var/tmp/e068-tx-evidence.jsonl}}"
export SGLANG_E066_TX_EVIDENCE_FILE="$EVIDENCE"
export SGLANG_E066_HOLD_PENDING_MS="${SGLANG_E066_HOLD_PENDING_MS:-0}"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_SKIP_FLASHINFER_VERSION_CHECK=1
exec "$M01/tools/run_isolated.sh" -m sglang.launch_server \
  --model-path /var/tmp/lfm3 --trust-remote-code \
  --dtype float16 --attention-backend triton --sampling-backend pytorch \
  --host 127.0.0.1 --port "$PORT" \
  --mem-fraction-static 0.82 --max-running-requests 8 \
  --page-size 1 --context-length 36864 \
  --disable-overlap-schedule --disable-radix-cache \
  --enable-metrics \
  --return-output-ids --return-input-ids \
  --admin-api-key m01-local-profiler \
  "$@"
