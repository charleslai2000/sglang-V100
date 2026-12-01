#!/usr/bin/env bash
# E064 four-variant matrix: A (continuous), B (re-submit), C (streaming session),
# D (continuous + score probe), each on a freshly booted L1 server so every run
# starts from an empty cache.
#
#   tools/run_matrix.sh "32K:32768:0.5 16K:16384:0.5" "A B C D"
set -u
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=/var/tmp/stubs:$PWD/python
export E059_PYTHON=${E059_PYTHON:-/data/t011/repos/marlin_v100-g002/source/.venv/bin/python}
export E059_MODEL=${E059_MODEL:-/var/tmp/lfm3}
PY=${E064_PYTHON:-/data/t011/venv/sglang/bin/python}
ENVK="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1"
OUT=${E064_EVIDENCE:-experiments/E064-reason-loop/evidence}
TAG=${E064_TAG:-L1}
GEN=${E064_GEN:-480}
SESS=${E064_SESSIONS:-32}
mkdir -p "$OUT"
PORT=31000
for shape in ${1:-32K:32768:0.5 16K:16384:0.5}; do
  name=${shape%%:*}; rest=${shape#*:}; ctx=${rest%%:*}; frac=${rest#*:}
  frac_label=$(awk "BEGIN{printf \"%d\", $frac*100}")
  for variant in ${2:-A B C D}; do
    seg_tag=""
    if [ "${E064_SEG_MIN:-32}" != "32" ] || [ "${E064_SEG_MAX:-84}" != "84" ]; then
      seg_tag="-seg${E064_SEG_MIN}-${E064_SEG_MAX}"
    fi
    label="${variant}-${name}${frac_label}-${TAG}${seg_tag}"
    PORT=$((PORT + 1))
    echo "=== $(date +%H:%M:%S) $label ctx=$ctx frac=$frac seg=${E064_SEG_MIN:-32}-${E064_SEG_MAX:-84}"
    "$PY" experiments/E064-reason-loop/tools/run.py \
      --variant "$variant" --label "$label" --port "$PORT" --tier "$TAG" \
      --sessions "$SESS" --ctx "$ctx" --shared-frac "$frac" --gen "$GEN" \
      --seg-min "${E064_SEG_MIN:-32}" --seg-max "${E064_SEG_MAX:-84}" \
      --keep-spans --env="$ENVK" --out "$OUT/$label.json" \
      >> "/var/tmp/e064_matrix.log" 2>&1
    echo "=== $(date +%H:%M:%S) $label rc=$? -> $OUT/$label.json"
  done
done
