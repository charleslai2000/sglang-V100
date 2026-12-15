#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
TOOLS="$ROOT/experiments/M01-v100-v100-compat/tools"
export PYTHONPATH="$(dirname "$0"):${PYTHONPATH:-}"
export M01_CACHE_TRACE=1
export M01_CACHE_TRACE_FILE="${M01_CACHE_TRACE_FILE:-$ROOT/experiments/M01-v100-v100-compat/evidence/m01-cache-tree-trace.jsonl}"
exec "$TOOLS/run_isolated.sh" "$@"
