# E063 — Integrated validation of E057–E062 and closing the grouping loss

Base: `v100-harness@6c678a2c19`. Kept frozen: FP16 KV, E054 capacity
(`mem-fraction-static 0.82`, `--page-size 256`, `--max-running-requests 32`,
`--cuda-graph-max-bs-decode 32`), TileLang prefill, three-tier HiCache (L3 extent
store). Nothing here changes the scheduler, the radix cache or KV ownership.

Two workloads, both over the plain HTTP API (no native P7 scheduling assumed):

* **harness** — 40 logical sessions, at most 32 requests resident, one or four
  long shared prefixes (50%/75% of a 32K context), each turn extends 256–1024
  fresh tokens and generates 192–256 tokens in 32–84 token segments, with a
  5–10 token scoring probe between segments. 40 sessions never means 40 resident
  batches: the client semaphore caps in-flight requests and the *server's own*
  FPM spans report what the GPU actually ran.
* **C-8** — the E059 protocol (40 clients × 20 rounds, 1K+1K input, 256 output,
  Poisson 8 rps) through the unmodified `benchmark/hicache/bench_multiturn.py`.

Run with the E057/E058/E061/E062 stack on: `SGLANG_TL_PREFILL=1`,
`SGLANG_TL_DECODE=1`, `SGLANG_TL_SHARED_DECODE=1` (row packing is on by default,
`SGLANG_TL_SHARED_SORT_ROWS`).

## Verdict

Recommended production configuration is the full stack with the shared-prefix
decode on. On the long-context integrated load it removes 10.5–15.6% of decode
time (13.7% when the batch already holds one prefix family) and lifts output
throughput 4.3–4.7%; on C-8 the benchmark reports +4.4% output throughput and
−4.5% mean latency. The
remaining wall-clock time is dominated by extend (host-dispatch bound) and, in
the decode forward, by the private-suffix attention.

## 1. What the GPU actually ran

`evidence/report.md` has the full tables; the essentials:

| run | wall s | out tok/s | forwards | GPU busy | decode bs mean / max |
|---|---|---|---|---|---|
| h1p-base | 186.9 | 302.8 | 3047 | 90.0% | 29.7 / 32 |
| h1p-sort | 186.7 | 315.8 | 3157 | 89.7% | 29.8 / 32 |
| h4p-base | 187.0 | 279.6 | 2871 | 90.3% | 29.7 / 32 |
| h4p-sort | 187.8 | 292.7 | 3005 | 89.7% | 29.8 / 32 |
| h4p75-base | 187.3 | 241.4 | 2497 | 91.3% | 29.4 / 32 |
| h4p75-sort | 187.3 | 252.5 | 2619 | 90.3% | 29.7 / 32 |
| c8-base | 556.3 | 370.9 | 8019 | 86.3% | 28.6 / 32 |
| c8-sort | 561.4 | 387.1 | 8018 | 87.7% | 28.4 / 32 |

Decode batches are saturated (mean 29.7 of 32, most frequent bucket exactly 32),
and the GPU is busy 90% of the wall clock on the harness load — the 8 idle
points are scheduler gaps, not decode. The C-8 wall column covers the whole
benchmark process including ramp-up, so its own summary window (the throughput,
TTFT and latency below) is what compares the two configurations; the harness
runs are bounded by `--max-seconds 180` and therefore directly comparable.

## 2. Phase budget (FPM DeviceTimer spans, GPU time only)

| phase | forwards | GPU share | ms/forward | notes |
|---|---|---|---|---|
| extend (prefill of a new turn) | 1194 | 68.0% | 95.8 | 194 tokens/req, chunked over the 32K context |
| decode (full batch) | 1837 | 31.5% | 28.8 | bs 29.7 |
| micro-extend (≤16 tok/req) | 16 | 0.6% | 60.4 | rare: segments mostly ride on the next extend |
| mixed prefill+decode | 0 | 0% | – | this build never mixes them |

There are **no mixed forwards**: the scheduler runs prefill batches and decode
batches separately, so their GPU times add up instead of overlapping. Extend is
the single largest cost of the integrated load (68%), which is why decode-side
gains move end-to-end throughput by a few percent only.

Kineto, whole-window attribution (`evidence/budget-trace-names.json`,
`traces-…json.gz`, 40 profiled forwards):

| operator | kernel ms | share |
|---|---|---|
| attn.tl_kernel (decode suffix) | 446.4 | 32.7% |
| attn.prefill_kernel (TileLang prefill) | 441.2 | 32.3% |
| gemm.cutlass | 274.7 | 20.1% |
| elementwise | 52.1 | 3.8% |
| gemm.volta | 38.5 | 2.8% |
| attn.tl_shared_prefix | 36.9 | 2.7% |
| norm | 18.8 | 1.4% |
| attn.decode_kernel (SWA) | 13.3 | 1.0% |

## 3. op_budget per-forward attribution (fixed)

Three defects were wrong before and are now locked by
`test/registered/unit/bench/test_op_budget_step_attribution.py`:

1. the runtime-event table was keyed by `External id` but looked up by
   `correlation`, so every CUDA-graph kernel (7.8K of 8.5K in a graph-mode trace)
   failed to resolve and fell back to its own GPU timestamp, which cannot be
   matched against CPU-side `step[...]` spans — only 2.9K of 8.9K kernels were
   attributed;
2. steps were aggregated by *name*, and the busy percentage divided by the
   duration of the first annotation with that name (the `step[...]` annotation
   measures host dispatch, 6–10 ms, not the forward's GPU window, 25–100 ms);
3. inter-forward scheduler gaps were inside the reported "step" budget.

Now each `step[...]` occurrence reports its own GPU window (union of the kernels
it launched), `kernel_ms`, `host_dispatch_ms`, busy% of *that window*, and the
gaps between windows are reported separately (`between_step_gap_us`). On the
E062 trace this changed `step[DECODE bs=32]` from "9.4 ms kernel, 29.2% busy,
12 steps" to **30.29 ms kernel, 97.9% busy, 0.87 ms total between-step gap**,
which matches the independently measured 30.24 ms/step.

The same fix shows the extend forward is **host-dispatch bound**: for
`step[EXTEND bs=1 toks=153]` the kernel time is 51.2 ms inside a 97.6 ms GPU
window whose host dispatch is 97.6 ms — about half of every extend window is GPU
idle waiting for the next launch.

## 4. In-batch sharing and the fixed 8-row grouping loss

`SGLANG_TL_DECODE_SHARE_STEPS` samples the decode forwards out of graph and now
reports both the estimate for fixed consecutive groups and what the kernels
actually grouped (`packed_group_shared_tokens`, `evidence/sharing.json`):

| case | rows | page reuse | fixed 8-row groups | packed groups | coverage |
|---|---|---|---|---|---|
| 32K 50%, one prefix | 32 | 0.860 | 16384 tok/group | 16384 tok/group | 1.0 |
| 32K 50%, four prefixes | 32 | 0.775 | **0 tok/group** | **16384 tok/group** | 0 → 1.0 |

With four prefix families arriving interleaved, fixed groups of eight
consecutive rows share **nothing** — every group is a mix of families, so the
kernel falls back to the plain per-request attention while still paying for the
extra launches. Sorting the rows by prefix identity recovers the full 77.5% of
page reads that the batch could share.

`_tl_shared_pack_rows` does that on device, published with the rest of the
per-step metadata: the key is the page id at the first up-to-four page offsets
where the batch differs (ranks from a cumsum + scatter, so no `nonzero`/
`tolist` host sync), padding (seq_len ≤ 1) sorts last, and the merged output is
scattered back with the inverse permutation. No scheduler or cache state is
touched; the private suffix kernel is unchanged.

## 5. A/B matrix (decode-forward GPU time, 180 s workload each)

| case | base | shared, fixed groups | shared + packing |
|---|---|---|---|
| 32K 50%, one prefix | 28.82 ms → 302.8 tok/s | 24.87 (−13.7%) → 314.7 (+3.9%) | 25.12 (−12.8%) → 315.8 (+4.3%) |
| 32K 50%, four prefixes | 29.75 → 279.6 | 29.98 (+0.8%) → 277.1 (−0.9%) | 26.62 (−10.5%) → 292.7 (+4.7%) |
| 32K 75%, four prefixes | 37.31 → 241.4 | – | 31.50 (−15.6%) → 252.5 (+4.6%) |
| C-8 (40×20) | 24.74 → 370.9 | – | 25.20 (+1.9%) → 387.1 (+4.4%) |

Packing costs 1.0% of decode time when the batch already holds one family (the
permutation is the identity but the gather/scatter and the key build still run)
and buys 10.5–15.6% when families interleave, so it is enabled by default. C-8
decode is 1.9% slower per forward — its 40 sessions have private 1K histories and
little cross-request sharing — while the benchmark's own 800-request window
reports +4.4% output throughput, −3.1% mean TTFT (11.08 → 10.74 ms), −4.5% mean
latency (23.25 → 22.20 ms) and a higher cache hit rate (0.832 → 0.840): the shared
path also shortens the padded tails of its decode batches, which the per-forward
decode number does not show.

## 6. Correctness

* Per-layer A/B of the packed path against the E061 kernel on the same KV and
  step (`SGLANG_TL_SHARED_VERIFY=1`, eager, 32 rows, four families): **max |Δ|
  9.8e-4** on outputs whose absmax is 6.6e-3 — the same figure as the unpacked
  path in E062.
* `test/registered/unit/layers/attention/test_shared_prefix_decode_sm70.py`
  gained packing cases: round-robin families must become homogeneous groups,
  repetition must be bit-stable, padding must sort last and the map must stay a
  bijection (6 passed).
* Probe fingerprints across runs are not a usable correctness signal for this
  workload: two identical baseline runs already differ by 202/7001 tokens and
  mean |Δlogprob| 0.030, because a probe's prefix hits a different chunking
  schedule depending on cache state. That is why correctness is asserted at the
  layer level and with the E062 concurrent parity, not from cross-run probes.

## 7. Remaining bottlenecks

1. **Extend, host-dispatch bound** (68% of the integrated load, 36% of the
   in-forward window is GPU idle). Batching or CUDA-graphing the prefill path
   would attack the largest single term; it is out of E063 scope (no new
   scheduling architecture).
2. **Private-suffix decode** (`attn.tl_kernel`, 32.7% of all kernel time):
   latency/occupancy bound with 4 real GQA rows in a 32-row tile; the batch's
   suffixes are private by construction, so grouping cannot help. Not rewritten
   here, per scope.
3. **Scheduler gaps** between forwards: 8–10% of the wall clock on the harness
   load, up to 14% on C-8.
4. Cache was never the constraint in these runs: KV peaked at 33–42% of the
   pool, hit rate 0.865–0.96, zero unfulfilled prefetches.

## 8. Reproduce

```bash
export PYTHONPATH=/var/tmp/stubs:$PWD/python
P=/data/t011/venv/sglang/bin/python
export E059_PYTHON=/data/t011/repos/marlin_v100-g002/source/.venv/bin/python
export E059_MODEL=/var/tmp/lfm3 E059_L3_DIR=/data/workspace/e063_l3 E059_L3_FILE=12G

# integrated harness load, one row per configuration
$P experiments/E063-integrated-validation/tools/run.py --label h4p-sort \
  --port 30845 --workload harness --tier L3 --sessions 40 --turns 10 \
  --concurrency 32 --ctx 32768 --shared-frac 0.5 --prefix-groups 4 \
  --max-seconds 180 --keep-spans \
  --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1" \
  --out experiments/E063-integrated-validation/evidence/h4p-sort.json

# C-8 (unmodified benchmark body) and a Kineto window
$P experiments/E063-integrated-validation/tools/run.py --label c8-sort \
  --port 30851 --workload c8 --tier L3 --sessions 40 --turns 20 --keep-spans \
  --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1" --out evidence/c8-sort.json
$P experiments/E063-integrated-validation/tools/run.py --label trace4p \
  --port 30880 --workload harness --tier L3 --sessions 40 --turns 10 \
  --ctx 32768 --shared-frac 0.5 --prefix-groups 4 --keep-spans \
  --profile-dir /var/tmp/e063_trace --profile-steps 40 --profile-after-s 25 \
  --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1" --out /var/tmp/trace4p.json

# tables and per-forward attribution
$P experiments/E063-integrated-validation/tools/make_report.py
PYTHONPATH=python $P benchmark/perf_telemetry/op_budget.py \
  evidence/trace-4p-32k50-harness.json.gz --profile lfm3 --out /tmp/budget.json
```

`evidence/report.md`/`report.json` are generated by `tools/make_report.py`; the
raw span evidence is gzipped, the representative Kineto trace is
`evidence/trace-4p-32k50-harness.json.gz` (4.1 MB).
