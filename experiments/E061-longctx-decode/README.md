# E061 — Long-context, high-concurrency decode on V100 (b32, 32K)

Goal: measure the real b32 decode cost at 1K/8K/16K/32K with shared prefixes,
localize the bottleneck on the existing GPU telemetry, and keep only decode
optimizations that show a net end-to-end gain with unchanged numerics.

Base: `v100-harness@381df86416`. Frozen: FP16 KV, TileLang prefill
(`SGLANG_TL_PREFILL=1`), CUDA graph ON, E054 capacity (`mem-fraction-static
0.82`, FULL 654,080 tokens, `--page-size 256`, `--max-running-requests 32`,
`--cuda-graph-max-bs-decode 32`). Nothing here changes the KV budget, the cache
algorithm, or prefill.

## Result

| workload | before | after | delta |
|---|---|---|---|
| b32 32K, 50% shared | 83.17 ms/step | **42.93** | −48.4% (1.94x) |
| b32 32K, 75% shared | 82.93 ms/step | 41.11 | −50.4% |
| b32 16K | 46.50 | 26.11 | −43.9% |
| b32 8K | 27.51 | 17.77 | −35.4% |
| b32 1K | 12.84 | 10.48 | −18.4% |
| b1 32K | 13.73 | 8.90 | −35.2% |
| client TPOT (b32 32K) | 89.3 ms | 47.1 ms | −47% |

Output throughput at b32/32K goes from 385 to 745 tok/s. TTFT is unchanged
(prefill dominates it and prefill was not touched).

Turned on with `SGLANG_TL_DECODE=1`; the Triton path stays the default and
remains the fallback for every shape the TileLang kernel does not cover.

## Context curve (b32)

| ctx | shared | before ms/step | after ms/step | delta | step/s before | step/s after | out tok/s before | out tok/s after |
|---|---|---|---|---|---|---|---|---|
| 1024 | 0.50 | 12.84 | 10.48 | −18.4% | 77.9 | 95.4 | 2493 | 3054 |
| 8192 | 0.50 | 27.51 | 17.77 | −35.4% | 36.3 | 56.3 | 1163 | 1801 |
| 16384 | 0.50 | 46.50 | 26.11 | −43.9% | 21.5 | 38.3 | 688 | 1226 |
| 32768 | 0.50 | 83.17 | 42.93 | −48.4% | 12.0 | 23.3 | 385 | 745 |
| 32768 | 0.75 | 82.93 | 41.11 | −50.4% | 12.1 | 24.3 | 386 | 778 |

| ctx | shared | TTFT ms before | TTFT ms after | TPOT ms before | TPOT ms after | kv tokens | full% |
|---|---|---|---|---|---|---|---|
| 1024 | 0.50 | 1165 | 1231 | 18.16 | 15.71 | 41472 | 6.3 |
| 8192 | 0.50 | 1247 | 1263 | 33.47 | 23.73 | 159744 | 24.4 |
| 16384 | 0.50 | 1519 | 1399 | 50.72 | 32.75 | 294912 | 45.1 |
| 32768 | 0.50 | 2633 | 2791 | 89.27 | 47.05 | 565248 | 86.4 |
| 32768 | 0.75 | 1973 | 1984 | 86.81 | 45.91 | 311296 | 47.6 |

`kv tokens` is the live FULL-pool occupancy from `/metrics` during the decode
window. At b32/32K/50% it is 565,248 against 1,048,576 nominal
(32 x 32K), i.e. 0.54 — the shared prefix is physically one copy. Every
request's `cached_tokens` equals prefix + history, so no request recomputed its
history. Batch controls (b1/b8) below; the FPM spans report exactly the
`decode_reqs` that ran, so the batch is the real one, not a padded one.

## Batch controls at 32K (50% shared)

| batch | before ms/step | after ms/step | delta | before ms/req | after ms/req |
|---|---|---|---|---|---|
| 1 | 13.73 | 8.90 | −35.2% | 13.735 | 8.897 |
| 8 | 30.30 | 22.21 | −26.7% | 3.788 | 2.776 |
| 32 | 83.17 | 42.93 | −48.4% | 2.599 | 1.342 |

Below ~8K the step is dominated by weight streaming, not attention: at b1/32K
the whole step is 13.73 ms while the context is 32K.

## Where the time went

40 profiled decode steps per run, Kineto, kernels attributed by name
(`benchmark/perf_telemetry/op_budget.py --owner-mode name`):

| run | envelope ms/step | attention ms | share | gemm ms | elementwise ms | norm ms | conv ms | gpu busy |
|---|---|---|---|---|---|---|---|---|
| b32 32K before | 83.95 | 75.27 | 89.7% | 5.93 | 1.09 | 0.45 | 0.10 | 99.3% |
| b32 32K after | 43.52 | 34.72 | 79.8% | 5.93 | 1.15 | 0.45 | 0.10 | 98.8% |
| b8 32K after | 22.97 | 14.46 | 63.0% | 5.59 | 1.14 | 0.42 | 0.06 | 96.8% |
| b1 32K after | 9.32 | 2.02 | 21.7% | 2.80 | 1.07 | 0.42 | 0.05 | 95.9% |

Before: the 11 attention layers launched 440 `_fwd_grouped_kernel_stage1`
kernels in 40 steps, bimodal — 6 FULL layers at **12.42 ms** each and 5 SWA
layers at 0.12 ms each (window 256). So FULL attention was 74.5 of 83.95
ms/step, at 173 GB/s of KV traffic (2.15 GB per layer per step).

After: FULL layers run 12 TileLang kernels per step (partial + combine per
layer) for 34.06 ms, and only the 5 SWA layers still use Triton (0.60 ms).
FULL attention is 2.19x cheaper; the rest of the step is unchanged.

## Why not the existing knobs

| change | b32 32K ms/step | verdict |
|---|---|---|
| `--triton-attention-num-kv-splits 4` | 97.75 (+17.5%) | regression |
| `--triton-attention-num-kv-splits 16` | 83.18 (0.0%) | the computed split count already saturates at 8, the flag is only a cap |
| static KV splits + 16 | 81.17 (−2.4%) | small but real; left for a follow-up, not needed by this change |
| `--enable-lean-attention` / `SGLANG_DISABLE_LEAN_ATTENTION=1` | 83.17 / 83.17 | no-op: the Lean decode branch is guarded by `_is_hip` (ROCm only), so it never runs on V100 |
| `SGLANG_TL_DECODE=1` (this change) | **42.93** (−48.4%) | kept |

Lean is therefore not an applicable lever on this device, and the split-K
tuning space is exhausted at the default.

## Kernel level

Same shape (b32 x 32K, one layer, 2.15 GB of K+V, page 256, GQA 16/4, d128),
isolated:

| kernel | config | ms | GB/s |
|---|---|---|---|
| Triton grouped split-KV | splits 8 (in-graph, from the trace) | 12.42 | 173 |
| TileLang grouped exact split-KV | block_m=64 threads=256 (old default) | 11.18 | 192 |
| TileLang grouped exact split-KV | block_m=32 threads=128 | 8.71 | 247 |
| TileLang grouped exact split-KV | block_m=16 threads=128 | 8.03 | 268 |
| TileLang grouped exact split-KV | **block_m=32 threads=256** | **7.03** | **306** |

Two findings drive the configuration:

* Triton's grouped decode does not reach the Volta tensor cores; the TileLang
  kernel emits `mma_sync_sm70` and is 1.77x faster per layer at the same pages.
* The kernel is **compute** bound, not HBM bound: pointing every row at one
  page (same math, no HBM traffic) moves 11.45 → 9.22 ms, so only ~2.2 ms of
  the 11.45 was memory. `block_m=32` cuts the tensor-core M-tile waste from
  4x to 2x over the real GQA group of 4 and `threads=256` keeps the warps full;
  `block_m=16` cannot fill them, `block_m=64` doubles the waste.

Extra splits do not help (`SGLANG_V100_DECODE_MIN_SPLITS` 2/4/8 measured
8.77/10.10/8.93 ms vs 8.76 for the default) and the knob was removed.

## Correctness

* Oracle (`tools/decode_oracle.py`, fp32 reference over the same pages): uniform,
  ragged `[32768, 12345, 777, 300, 4096, 256, 255, 1]`, page-unaligned
  `[300, 257, 1, 4095]`, and a batch-32 bucket with 29 zero-length rows.
  Worst error 4.4e-4 of absmax, padded rows exactly 0, all finite.
* Server parity (`tools/parity.py`), greedy, identical prompts, same server
  config with `SGLANG_TL_DECODE` off vs on: 576 tokens over 4K/16K/32K at
  batch 8 (plus 64 tokens at batch 4). **0 flips at 4K and 32K**, 1 flip at
  16K (a top-2 swap at one position; the whole sequence was identical up to
  that token). Mean |Δlogprob| on matched positions 2.4e-3–3.0e-3.
* Control: the same measurement repeated with the flag off twice is
  bit-identical (0 flips, Δlogprob 0.0), so the pipeline is deterministic and
  the single flip comes from the kernel's fp16/softmax-order noise on a tie.
* Unit tests: `test/registered/unit/layers/attention/test_paged_decode_tilelang_sm70.py`
  gains the LFM3 geometry case (GQA 16/4, d128, page 256, ragged + zero-length
  rows, block_m=32/threads=256). `2 passed` for the FP16 cases; the FP8/e5m2
  case fails before and after this change because
  `python/sglang/jit_kernel/csrc/sm70_longctx_decode.cu` is not in this tree.

## Startup cost

First attempt compiled the decode kernels lazily inside decode-CUDA-graph
capture: readiness went 65 s → 399 s because each of the 8 captured batch
sizes compiled its own kernel pair mid-capture. The backend now warms every
decode batch size in `__init__`, before capture: readiness is 71 s vs 67 s
baseline (+4 s).

## Implementation

`python/sglang/srt/layers/attention/triton_backend.py`

* `_TL_DECODE_ENABLED` (`SGLANG_TL_DECODE`), model gate `_tl_decode_model_ok`
  (LFM3 + SM70), and `_TL_DECODE_BATCHES = (1, 2, 4, 8, 12, 16, 24, 32)`, the
  batch sizes SGLang captures decode graphs for. Any other batch stays on
  Triton instead of compiling a new kernel.
* `_tl_decode_blocker` accepts only a plain full-context FULL-layer decode:
  no SWA layer, MLA, spec, deterministic mode, logit cap, or non-static
  page pool, and `req_to_token` must span the whole context.
* `_tl_decode_forward` rebuilds the `[rows, context/page]` page table every
  step as graph-captured ops (`req_to_token` gather → `// page_size` → copy),
  reuses one device table/seq buffer per batch size, views the layer's own
  K/V pool as `[pages, page, kv_heads, dim]`, and runs partial + combine.
  Because the gather is inside the graph, one captured graph follows the live
  rows at replay; no host sync, no per-step allocation outside the graph pool.
* `_tl_decode_warm_all` compiles the 8 batch sizes at init.

`python/sglang/srt/layers/attention/tilelang_fa_v100/_kernels_paged_decode.py`

* `get_paged_decode_kernels(..., threads=None)`: explicit thread count for the
  decode path; `block_m * 4` stays the default, plus
  `SGLANG_V100_DECODE_THREADS` for sweeps.

`benchmark/perf_telemetry/profiles.json`: name rules for the TileLang decode
kernel (`main_kernel`) and Lean, so the operator budget can attribute them.

## Remaining bottlenecks

* b32/32K: FULL attention is still 79.8% of the step. The kernel is compute
  bound with a 2x tensor-core M-tile waste (4 real GQA rows in a 32-row tile);
  a decode kernel that packs the M dimension differently is the next lever,
  not more bandwidth.
* b8/b1: weight streaming dominates (b1: gemm 2.80 + gemv 2.24 ms of 9.32),
  so decode-side attention work has little left to win there.
* SWA layers still use the Triton kernel (0.60 ms/step at b32) — negligible.
* Prefill and TTFT are untouched by this experiment.

## Reproduce

Harness: `experiments/E059-three-tier-eval/tools/harness.py` (tier `L1`).

```bash
export PYTHONPATH=/var/tmp/stubs:$PWD/python \
       E059_PYTHON=<serving venv python> E059_MODEL=/var/tmp/lfm3
PY=<test venv python>

# context curve + batch controls (+ optional Kineto profile of the 32K case)
$PY experiments/E061-longctx-decode/tools/probe.py --label final --port 30690 \
  --batch 32 --contexts 1024,8192,16384,32768 --shared-frac 0.5 \
  --extra-case "32768:0.75,32768:0.5:8,8192:0.5:8,32768:0.5:1" \
  --new-tokens 512 --decode-tokens 64 --reps 3 --env=SGLANG_TL_DECODE=1 \
  --profile-dir /var/tmp/e061_profile_tl --profile-steps 40 \
  --out experiments/E061-longctx-decode/evidence/final_tl_decode.json

# variants (one server each)
$PY experiments/E061-longctx-decode/tools/sweep.py \
  --variants experiments/E061-longctx-decode/tools/variants.json --only v_splitk4

# operator budget from a captured trace
python benchmark/perf_telemetry/op_budget.py <trace>.json.gz --profile lfm3 \
  --owner-mode name --out experiments/E061-longctx-decode/evidence/budget-b32-32k-tl.json

# kernel comparison and numerics
$PY experiments/E061-longctx-decode/tools/bench_decode_kernel.py --impl tl --batch 32 --ctx 32768
$PY experiments/E061-longctx-decode/tools/decode_oracle.py
$PY experiments/E061-longctx-decode/tools/parity.py --label on --port 30681 \
  --contexts 8192,32768 --batch 4 --env=SGLANG_TL_DECODE=1 --out evidence/parity_on.json
$PY experiments/E061-longctx-decode/tools/parity.py \
  --compare evidence/parity_off.json evidence/parity_on.json

# tables in this file
python experiments/E061-longctx-decode/tools/summarize.py
```

## Evidence

| file | content |
|---|---|
| `baseline.json` | b32 curve + b1/b8 controls, Triton attention |
| `final_tl_decode.json` | same matrix with `SGLANG_TL_DECODE=1` |
| `profile32k.json`, `budget-b32-32k.json` | profiled b32/32K run and its operator budget (before) |
| `budget-b32-32k-tl.json`, `budget-b8-32k-tl.json`, `budget-b1-32k-tl.json` | operator budgets (after) |
| `v_no_lean.json`, `v_force_lean.json`, `v_splitk4.json`, `v_splitk16.json`, `v_static_splits16.json` | knob variants |
| `parity_off8.json`, `parity_on8.json`, `parity_off_control.json`, `parity_off.json`, `parity_on.json` | logprob/token parity and its determinism control |
| `tl_decode_first_boot.json` | the pre-fix run whose `boot.ready_s = 399.2` shows the capture-time JIT cost |

Kineto traces stay in `/var/tmp/e061_profile*` (1.4–1.6 MB each, not
committed); the committed `budget-*.json` files carry the attribution.

## Boundaries

* Single V100-SXM2-16GB, single rank, LFM3 only. The TileLang decode path is
  gated on `model_type == lfm3` and SM70; it is not a general backend switch.
* FP16 KV only, page size 256, static pool. FP8 KV, page-size-1, MLA and
  speculative decode keep the Triton kernel.
* No new shared-prefix or cache algorithm; the shared prefix is still read once
  per request, only faster.
* Numbers are per-step GPU time from FPM/DeviceTimer spans; client TPOT is
  reported separately and stays ~4–6 ms above the GPU step (IPC/tokenizer).
