#!/usr/bin/env bash
# E064-B matrix: three service workloads per long-context shape.
#   tools/run_matrix.sh "16K:16384:0.5 16K:16384:0.75 32K:32768:0.5 32K:32768:0.75" base
set -u
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=/var/tmp/stubs:$PWD/python
export E059_PYTHON=${E059_PYTHON:-/data/t011/repos/marlin_v100-g002/source/.venv/bin/python}
export E059_MODEL=${E059_MODEL:-/var/tmp/lfm3}
PY=${E064B_PYTHON:-/data/t011/venv/sglang/bin/python}
OUT=${E064B_EVIDENCE:-experiments/E064b-service-perf/evidence}
TAG=${2:-base}
TIER=${E064B_TIER:-L1}
mkdir -p "$OUT"
PORT=31100
for shape in ${1:-16K:16384:0.5 16K:16384:0.75 32K:32768:0.5 32K:32768:0.75}; do
  name=${shape%%:*}; rest=${shape#*:}; ctx=${rest%%:*}; frac=${rest#*:}
  frac_label=$(awk "BEGIN{printf \"%d\", $frac*100}")
  label="${TAG}-${name}${frac_label}-${TIER}"
  PORT=$((PORT + 1))
  echo "=== $(date +%H:%M:%S) $label ctx=$ctx frac=$frac"
  "$PY" experiments/E064b-service-perf/tools/run.py \
    --label "$label" --port "$PORT" --tier "$TIER" --ctx "$ctx" --shared-frac "$frac" \
    --batch 32 --decode-tokens 256 --tokens-per-turn 64 --turns 4 \
    --new-min 256 --new-max 1024 --workloads decode,warm,rotate \
    --env "${E064B_ENV:-SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1}${E064B_ENV_SUFFIX:-}" \
    --out "$OUT/$label.json" >> "/var/tmp/e064b_matrix.log" 2>&1
  echo "=== $(date +%H:%M:%S) $label rc=$?"
done
