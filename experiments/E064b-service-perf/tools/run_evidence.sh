#!/usr/bin/env bash
# E064-B: regenerate every piece of evidence in this milestone.
#
#   bash tools/run_evidence.sh ab        # context-builder A/B, 4 shapes x 3 workloads
#   bash tools/run_evidence.sh tiers     # L1/L2/L3 at 16K/50%
#   bash tools/run_evidence.sh latency   # bs=1 short-turn extend, legacy vs now
#   bash tools/run_evidence.sh residency # 32K/50% at b32 vs b8 (hybrid suffix pinning)
#   bash tools/run_evidence.sh profile   # Kineto windows + per-layer extend probe
#   bash tools/run_evidence.sh ncu       # private-suffix kernel utilization
#
# Servers are booted through experiments/E059-three-tier-eval/tools/harness.py;
# the model, python and store paths come from the environment.
set -u
cd "$(dirname "$0")/.."
cd ../..
REPO=$PWD
export PYTHONPATH=/var/tmp/stubs:$REPO/python
export E059_PYTHON=${E059_PYTHON:-/data/t011/repos/marlin_v100-g002/source/.venv/bin/python}
export E059_MODEL=${E059_MODEL:-/var/tmp/lfm3}
PY=${E064B_PYTHON:-/data/t011/venv/sglang/bin/python}
# Servers must run on the same interpreter that has sglang installed.
SRV=$PY
EV=experiments/E064b-service-perf/evidence
BASE="--batch 32 --decode-tokens 256 --tokens-per-turn 64 --turns 4 \
      --new-min 256 --new-max 1024 --warm-concurrency 8"
port=${E064B_PORT:-31400}

run() {  # label ctx frac workloads [extra...]
  local label=$1 ctx=$2 frac=$3 workloads=$4; shift 4
  $SRV experiments/E064b-service-perf/tools/run.py --label "$label" --port $port \
    --tier ${TIER:-L1} --ctx "$ctx" --shared-frac "$frac" --workloads "$workloads" \
    --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1${E064B_ENV_SUFFIX:-}" \
    --out "$EV/$label.json" "$@" >> /var/tmp/e064b_evidence.log 2>&1
  echo "$label rc=$?"
  port=$((port + 1)); sleep 4
}

shapes() {  # prefix
  run "$1-16K50-L1" 16384 0.5 "decode,warm,rotate" $BASE "${@:2}"
  run "$1-16K75-L1" 16384 0.75 "decode,warm,rotate" $BASE "${@:2}"
  run "$1-32K50-L1" 32768 0.5 "decode,warm,rotate" $BASE "${@:2}"
  run "$1-32K75-L1" 32768 0.75 "decode,warm,rotate" $BASE "${@:2}"
}

case "${1:-}" in
ab)
  E064B_ENV_SUFFIX=";SGLANG_TL_PREFILL_LEGACY_CTX=1" shapes legacy
  E064B_ENV_SUFFIX="" shapes opt
  $SRV experiments/E064b-service-perf/tools/analyze.py \
    --json $EV/analysis.json > $EV/analysis.md
  ;;
tiers)
  run opt-16K50-L1 16384 0.5 "decode,warm,rotate" $BASE
  TIER=L2 run opt-16K50-L2 16384 0.5 "decode,warm,rotate" $BASE
  E059_L3_DIR=${E059_L3_DIR:-/data/workspace/e064b_l3} TIER=L3 \
    run opt-16K50-L3 16384 0.5 "decode,warm,rotate" $BASE
  ;;
latency)  # one request, 32 new tokens, one output token per turn
  for mode in legacy opt; do
    suffix=""; [ "$mode" = legacy ] && suffix=";SGLANG_TL_PREFILL_LEGACY_CTX=1"
    E064B_ENV_SUFFIX=$suffix run "extend1-b1-$mode" 16384 0.5 rotate \
      --batch 1 --decode-tokens 1 --tokens-per-turn 1 --turns 24 \
      --new-min 32 --new-max 32
  done
  ;;
residency)
  run opt-32K50-b32 32768 0.5 decode --batch 32 --decode-tokens 64 --turns 2
  run opt-32K50-b8 32768 0.5 decode --batch 8 --decode-tokens 128 --turns 2
  ;;
profile)
  for spec in "32K75:32768:0.75:decode" "16K50:16384:0.5:warm" "16K50:16384:0.5:rotate"; do
    IFS=: read -r name ctx frac wl <<< "$spec"
    run "prof-$name-$wl" "$ctx" "$frac" "$wl" \
      --batch 32 --decode-tokens 256 --tokens-per-turn 64 --turns 4 \
      --warm-concurrency 8 --profile-dir "$EV/profiles/$name-$wl" \
      --profile-workload "$wl" --profile-steps 24 --profile-after-s 1.5
  done
  ;;
ncu)
  M=sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
smsp__inst_executed.avg.per_cycle_active,launch__occupancy_limit_registers,\
launch__occupancy_limit_shared_mem,launch__occupancy_limit_warps,\
launch__registers_per_thread,launch__waves_per_multiprocessor,\
gpu__time_duration.sum
  for mode in private onepage; do
    flag=""; [ "$mode" = onepage ] && flag="--repeat-page"
    # sudo -E keeps HOME so TileLang's JIT cache is reachable; without it the
    # kernel recompiles as root and nvcc fails under the profiler.
    sudo -n -E env HOME="$HOME" PYTHONPATH="/var/tmp/stubs:$REPO/python" ncu \
      --target-processes all -k main_kernel --launch-skip 1 --launch-count 1 \
      --metrics "$M" "$SRV" experiments/E064b-service-perf/tools/suffix_ncu.py \
      --batch 32 --ctx 32768 --launches 3 $flag \
      > "$EV/profiles/ncu/suffix-32K-$mode.txt" 2>&1
    echo "ncu $mode rc=$?"
  done
  ;;
*)
  echo "usage: $0 {ab|tiers|latency|residency|profile|ncu}" >&2; exit 2 ;;
esac
