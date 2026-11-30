# E062 — Shared-prefix (Hydragen) decode on V100

Goal: measure how much KV the b32 decode batch actually shares, then evaluate a
Hydragen-style shared-prefix decode at the real LFM3 shape (b32, 16K/32K, 50%/75%
shared) and keep it only if the net end-to-end gain is real and the numerics are
unchanged.

Base: `v100-harness@2cabf058d7` (E061). Frozen: FP16 KV, TileLang prefill, CUDA
graph ON, E054 capacity (`--page-size 256`, `--max-running-requests 32`,
`--cuda-graph-max-bs-decode 32`). No change to the scheduler, the radix cache, the
KV budget or KV ownership.

## Result

Opt-in with `SGLANG_TL_DECODE=1 SGLANG_TL_SHARED_DECODE=1`. Step latency is the
server-side decode-step GPU span (24-token decode at 32 running requests, shared
prefix history pre-warmed in the radix cache):

| case | baseline ms/step | shared ms/step | gain | out tok/s |
|---|---|---|---|---|
| b32 32K, 50% shared | 43.08 | **30.24** | 1.425x (−29.8%) | 743 → 1058 |
| b32 32K, 75% shared | 41.34 | **21.89** | 1.889x (−47.1%) | 774 → 1462 |
| b32 16K, 50% shared | 26.15 | **19.89** | 1.315x (−23.9%) | 1224 → 1609 |
| b32 16K, 75% shared | 25.30 | **15.73** | 1.608x (−37.8%) | 1265 → 2034 |
| b32 16K, **no share** (control) | 28.01 | 28.16 | 0.995x (+0.5%) | 1143 → 1136 |

Zero-sharing 8-row groups (round-robin interleaved prefixes, 4 groups) cost
+2.7% (43.08 → 44.23 ms) because the group cannot be recognised as non-shared
without a host sync; the shared-prefix path is then an empty prefix plus the
normal per-request suffix.

The gain is bounded by the remaining private suffix: at 32K/50% the batch reads
16K shared + 16K private per request, so even a perfect prefix dedup leaves the
private half to be decoded request by request.

## 1. Real in-batch sharing

`SGLANG_TL_DECODE_SHARE_STEPS` samples the decode forwards out of graph and
records, per 8-row group, the longest common *physical* page prefix (identical to
what the kernel uses). Logical reads, distinct pages and shared fraction of reads
are separated from the *history* cache hit rate: a request may have a 100% cached
history yet share nothing with its batch neighbours.

| case | rows | logical pages | distinct pages | page reuse | shared tokens/group | shared fraction of reads |
|---|---|---|---|---|---|---|
| 32K 50%, 1 prefix | 32 | 4192 | 2208 | 0.473 | 16384 × 4 | 0.428 |
| 32K 75%, 1 prefix | 32 | 4192 | 1216 | 0.710 | 24576 × 4 | 0.641 |
| 16K 50%, 1 prefix | 32 | 2144 | 1152 | 0.463 | 8192 × 4 | 0.418 |
| 16K 75%, 1 prefix | 32 | 2144 | 656 | 0.694 | 12288 × 4 | 0.627 |
| 32K, no share | 13 | 1703 | 1703 | 0 | 0 | 0 |
| 32K 50%, 4 aligned prefixes | 32 | 4192 | 2400 | 0.428 | 16384 × 4 | 0.428 |
| 32K 50%, 4 **interleaved** prefixes | 32 | 4192 | 2400 | 0.428 | 0 × 4 | **0** |

Two facts drove the design: coverage is 1.0 (every request is in a group with a
shareable prefix) when the scheduler keeps same-prefix requests adjacent, but
grouping by *row position* alone finds nothing when they interleave — the group
must be decided from physical page identity, which is what the kernel does on
device every step.

## 2. Implementation

* **Metadata once per forward, outside the graph** (`_tl_decode_build_metadata`,
  called from `init_forward_metadata` and `init_forward_metadata_out_graph`):
  one gather of the *page-head* token slot per page
  (`req_to_token[row, 0::page_size] // page_size`, 32×144 int32) instead of the
  36K-wide token table per layer, plus the per-group shared length. Every FULL
  layer reuses it and still fetches its own K/V buffer.
  A captured graph cannot refresh this table: buffers written inside capture
  belong to the graph's private pool, so the table is published from the live
  per-step hook and the captured kernels only read it.
* **Group LCP on device** (`group_shared_pages`): `page_table.view(groups, 8, W)`,
  equality against the group's first row, `cumprod` to the first mismatch, clamped
  to the shortest member's length. Fixed shapes, no host sync.
* **Shared prefix kernel** (`_shared_prefix_partial_kernel`): grid
  `(kv_heads, splits, groups)`; each tile row is `(request slot, GQA head)` so 8
  requests × 4 query heads fill the 32-row tile; exact split-KV over the shared
  range, log2 LSE out.
* **Private suffix** reuses the E061 kernel unchanged through a new `KvStart`
  argument: token 0 of the window is physical position `KvStart`, which is page
  aligned, so no page table is rebuilt.
* **Merge kernel** (`_shared_merge_kernel`): FP32 weighted sum of the prefix and
  suffix partials under one log2-LSE (`exp2(lse - max)`), so the result equals
  the unfused attention; an empty prefix contributes LSE `-2^30` and weight 0.
* Fallbacks: batches that are not a multiple of 8 rows, SWA layers, MLA, spec,
  deterministic mode, non-FP16 or non-static pools keep the E061/Triton path.

## 3. Fine-grained budget (b32, 32K, 50% shared, 12 profiled steps)

| owner | ms/step | share |
|---|---|---|
| attention total | 22.06 | 70.3% |
| · private suffix (`attn.tl_kernel`) | 19.34 | 61.7% |
| · shared prefix (`attn.tl_shared_prefix`) | 2.09 | 6.7% |
| · SWA (window 256, Triton) | 0.60 | 1.9% |
| · merge (`attn.tl_shared_merge`) | 0.03 | 0.1% |
| gemm.cutlass (dense/MoE-free layers) | 5.92 | 18.9% |
| elementwise / norm / conv / other | 2.36 | 7.5% |
| **envelope** | **31.37** | GPU busy 96.7% |

Against E061's own budget at the same shape (43.52 ms envelope, attention 34.72),
the shared path removes 12.7 ms of per-request attention and adds 2.1 ms of
shared-prefix work plus 0.03 ms of merge. Prefix, suffix, merge and metadata are
therefore attributed separately, and the metadata build (out of graph) costs
≈0.15 ms/step (31.37 traced vs 30.24 measured without the profiler).

## 4. Correctness

* Kernel-level oracle against an fp32 gather-and-matmul reference, driving the
  production kernels through the same factory the backend uses
  (`tools/oracle_production.py`, `evidence/oracle-production.json`). 10 shapes
  (rows 8/16/32, 1/2/4 groups, 4K/16K/32K, 0%/50%/75% shared): max |Δ| 2.2e-6 –
  6.0e-6, identical to the E061 kernel's own error on the same inputs
  (2.1e-6 – 6.2e-6) and 4.0e-4 – 5.9e-4 of the fp32 absmax.
* In-server per-layer A/B (`SGLANG_TL_SHARED_VERIFY=1`, eager decode): the new
  path vs the E061 kernel on the same layer, 6 FULL layers × 19 steps × 32
  requests at 32K/50% — max |Δ| 9.8e-4 on outputs whose absmax is 6.6e-3.
* Model-level parity vs the E061 path at the same commit: the plain path is
  bit-identical to E061's recorded tokens/logprobs at 4K/16K/32K (0 flips, Δ=0),
  so the metadata refactor alone changes nothing.
* Concurrent parity (b32, CUDA graph replay, 16K/32K 50% shared, 16 greedy
  tokens × 32 requests): 0/512 greedy flips at both contexts, mean |Δlogprob|
  3.1e-3 / 3.4e-3 — the same band as E061's TL-vs-Triton noise
  (`evidence/parity-conc-compare.json`).
* `test/registered/unit/layers/attention/test_shared_prefix_decode_sm70.py`
  covers the group-LCP metadata (shared prefix, shortest-row clamp, padded
  rows, interleaved no-share) — 4 passed. The E061 decode test was updated for
  the new `KvStart` argument (2 passed); its e5m2 case still fails for the
  pre-existing missing `jit_kernel/csrc/sm70_longctx_decode.cu` in this tree.

## 5. Tuning (b32, 32K, 50% shared)

| knob | ms/step |
|---|---|
| prefix splits 5 (initial) | 31.56 |
| **prefix splits 10 (adopted)** | **30.25** |
| prefix splits 20 | 30.33 |
| prefix `block_n` 128 | 39.54 |
| prefix splits 10 + `block_n` 128 | 39.60 |

5 split CTAs per KV head leave the SMs idle; 20 is past saturation; a 128-wide
shared-memory KV tile costs 30%. The suffix keeps E061's measured optimum
(`block_m=32`, 256 threads, `block_n=64`).

## 6. Reproduce

```bash
export PYTHONPATH=/var/tmp/stubs:$PWD/python
P=/data/t011/venv/sglang/bin/python               # test/harness python
R=/data/t011/repos/marlin_v100-g002/source/.venv/bin/python   # server python
export E059_PYTHON=$R E059_MODEL=/var/tmp/lfm3

# sharing degree (writes per-step page statistics to the server log)
$P experiments/E061-longctx-decode/tools/probe.py --label share --port 30720 \
  --batch 32 --contexts 32768 --shared-frac 0.5 --prefix-groups 4 --interleave \
  --env="SGLANG_TL_DECODE=1;SGLANG_TL_DECODE_SHARE_STEPS=200" --out /tmp/share.json
$P experiments/E062-shared-prefix-decode/tools/share_extract.py /tmp/share.json

# A/B (drop SGLANG_TL_SHARED_DECODE for the baseline)
$P experiments/E061-longctx-decode/tools/probe.py --label sh --port 30721 \
  --batch 32 --contexts 32768 --shared-frac 0.5 --new-tokens 512 \
  --decode-tokens 24 --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1" \
  --out experiments/E062-shared-prefix-decode/evidence/final-shared-32k50.json

# kernel oracle, model-level concurrent parity, table
$P experiments/E062-shared-prefix-decode/tools/oracle_production.py --rows 8 --ctx 16384 --shared-frac 0.5
$P experiments/E062-shared-prefix-decode/tools/parity_concurrent.py --label on --port 30722 \
  --cases "16384:0.5,32768:0.5" --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1" \
  --out evidence/parity-conc-on.json
$P experiments/E062-shared-prefix-decode/tools/report.py
```

## 7. Verdict

GO for the shared-prefix path as an opt-in (`SGLANG_TL_SHARED_DECODE=1`): real
in-batch sharing exists, the step latency drops 24–47% at 16K/32K with unchanged
numerics, and the degenerate cases cost at most 2.7%.

Remaining bottleneck is the private-suffix decode (19.3 of 31.4 ms/step,
344 GB/s effective): it is latency/occupancy bound with only 4 real GQA rows in a
32-row tile, and the batch's suffix pages are private by construction, so the
same grouping trick cannot be applied to it.
