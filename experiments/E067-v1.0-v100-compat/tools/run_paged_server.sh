#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
M01="$ROOT/experiments/M01-v100-v100-compat"
PORT="${E067_PORT:-31767}"
EVIDENCE="${SGLANG_E066_TX_EVIDENCE_FILE:-/var/tmp/e067-paged-tx-evidence.jsonl}"
export SGLANG_E066_TX_EVIDENCE_FILE="$EVIDENCE"
export SGLANG_E066_HOLD_PENDING_MS="${SGLANG_E066_HOLD_PENDING_MS:-0}"
export SGLANG_TEST_MICRO_EXTEND_MAX_BATCH_SIZE="${SGLANG_TEST_MICRO_EXTEND_MAX_BATCH_SIZE:-0}"
if [[ "${SGLANG_E067_LIGHTWEIGHT_EVIDENCE:-0}" == "1" ]]; then
  export SGLANG_E068_SCORE_INPUTS_FILE=/dev/null
  unset E067_BATCH_FORWARD_ARM_FILE E067_BATCH_FORWARD_CAPTURE_FILE
  unset E067_BATCH_FORWARD_TARGET_RIDS_FILE E067_BATCH_DECODE_CAPTURE_DIR
  unset M01_SESSION_BOUNDARY_PROBE_DIR
else
  export SGLANG_E068_SCORE_INPUTS_FILE="${SGLANG_E068_SCORE_INPUTS_FILE:-/var/tmp/e067-paged-score-inputs.jsonl}"
  export E067_BATCH_FORWARD_ARM_FILE="${E067_BATCH_FORWARD_ARM_FILE:-/var/tmp/e067-arm}"
  export E067_BATCH_FORWARD_CAPTURE_FILE="${E067_BATCH_FORWARD_CAPTURE_FILE:-/var/tmp/e067-batch-forward.jsonl}"
  export E067_BATCH_FORWARD_TARGET_RIDS_FILE="${E067_BATCH_FORWARD_TARGET_RIDS_FILE:-/var/tmp/e067-batch-target-rids.txt}"
  export E067_BATCH_DECODE_CAPTURE_DIR="${E067_BATCH_DECODE_CAPTURE_DIR:-/var/tmp/e067-batch-decodes}"
  export M01_SESSION_BOUNDARY_PROBE_DIR="$(dirname "$0")/batch_forward_observer"
  export PYTHONPATH="$M01_SESSION_BOUNDARY_PROBE_DIR:${PYTHONPATH:-}"
fi
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_SKIP_FLASHINFER_VERSION_CHECK=1
export SGLANG_ENABLE_RUNNING_REQS_CHECK=1
export SGLANG_ENABLE_TREE_CACHE_SANITY_CHECK=1
export SGLANG_CHECK_KV_PAGE_INVARIANTS=1
export SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY="${SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY:-1}"
GRAPH_ARGS=()
if [[ -n "${E067_CUDA_GRAPH_MAX_BS_DECODE:-}" ]]; then
  if [[ ! "$E067_CUDA_GRAPH_MAX_BS_DECODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "E067_CUDA_GRAPH_MAX_BS_DECODE must be a positive integer" >&2
    exit 2
  fi
  GRAPH_ARGS+=(--cuda-graph-max-bs-decode "$E067_CUDA_GRAPH_MAX_BS_DECODE")
fi
if [[ "${E067_P06_PREFILL_GRAPH_BUCKET:-}" == "16" ]]; then
  GRAPH_ARGS+=(--cuda-graph-config '{"prefill":{"bs":[16]}}')
elif [[ -n "${E067_P06_PREFILL_GRAPH_BUCKET:-}" ]]; then
  echo "E067_P06_PREFILL_GRAPH_BUCKET must be 16" >&2
  exit 2
fi
if [[ "${E067_TRANSIENT_PROBE_PREFILL_BCG:-0}" == "1" ]]; then
  export SGLANG_E067_TRANSIENT_PROBE_PREFILL_BCG=1
else
  export SGLANG_E067_TRANSIENT_PROBE_PREFILL_BCG=0
fi
if [[ "${E067_P06_HYBRID_PREFILL_GRAPH:-0}" == "1" ]]; then
  export SGLANG_E067_P06_HYBRID_PREFILL_GRAPH=1
else
  export SGLANG_E067_P06_HYBRID_PREFILL_GRAPH=0
fi
if [[ "${E067_P06_PREFILL_DISPATCH_STATS:-0}" == "1" ]]; then
  export SGLANG_E067_P06_PREFILL_DISPATCH_STATS=1
else
  export SGLANG_E067_P06_PREFILL_DISPATCH_STATS=0
fi
exec "$M01/tools/run_isolated.sh" -m sglang.launch_server \
  --model-path /var/tmp/lfm3 --trust-remote-code \
  --dtype float16 --attention-backend triton --sampling-backend pytorch \
  --host 127.0.0.1 --port "$PORT" \
  --mem-fraction-static 0.82 --max-running-requests "${E067_MAX_RUNNING_REQUESTS:-32}" \
  --page-size 256 --context-length 36864 \
  --disable-overlap-schedule --disable-radix-cache \
  --max-mamba-cache-size "${E067_MAX_MAMBA_CACHE_SIZE:-64}" \
  --micro-extend-transaction-capacity "${E067_TRANSACTION_CAPACITY:-8}" \
  --max-micro-extend-batch-size "${E067_MAX_BATCH_SIZE:-8}" \
  --micro-extend-max-wait-steps "${E067_MAX_WAIT_STEPS:-16}" \
  --enable-metrics --return-output-ids --return-input-ids \
  --admin-api-key m01-local-profiler \
  "${GRAPH_ARGS[@]}"
