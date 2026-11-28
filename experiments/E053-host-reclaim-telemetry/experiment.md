# E053 — Host duplicate reclaim under write_through + per-request telemetry

Base `v100-harness @ e682a85d23`. Target: LFM3-1.7B, V100-16GB, extent L3,
page 256, `write_through`.

## Actual TreeCore backend

The real serving path runs the **Python** `UnifiedTreeCore`
(`experiments/E053-.../evidence` and the server log):

```
[..] Using the Python TreeCore: PyTorch 2.9.1+cu128 is outside the Rust TreeCore support range
[..] Init Unified Radix Cache. Components: (FULL, SWA, MAMBA). Tree Core: UnifiedTreeCore
[..] Tree cache initialized: ... impl=UnifiedRadixCache hybrid_swa=True hybrid_ssm=True
```

`rust_extensions/torch_build.py` supports torch 2.11–2.14; this box has 2.9.1, so
the Rust extension cannot even be built here (`tch`/`torch-sys` build fails on the
torch ABI). The Rust changes in this milestone are therefore **source-level
semantic parity only** and are reported as unverified-at-runtime, not executed.

## 1. Host FULL duplicate reclaim

`13d1b3263`: a node that keeps its device copy does not need its Host copy to
keep the prefix alive, so the Full host layer is reclaimable under **every**
write policy, not just `write_back`. `2be547bd4`: one pass only frees the
current host-subtree leaves, so the walk is **demand-driven** (bounded to 64
passes, stops when a pass frees nothing). `cfcbbcb23`: SWA/Conv keep their own
lifecycle — only the FULL layer is touched, so a pool's sole copy is never
removed.

Ported to `unified_tree_core.py` (Python, executed) and mirrored in
`rust/sglang-radix-tree` (`unified_tree_core.rs`, `components/full.rs`,
`components/mod.rs` trait signature):

- `drive_host_eviction` reclaims FULL duplicates for `component_type == FULL`
  regardless of `is_write_back`, still gated by
  `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM`.
- `require_host_subtree_leaf = not is_write_back`: a node is skipped while any
  child still holds a host copy, keeping the host set prefix-closed.
- The walk repeats up to `_HOST_DUPLICATE_RECLAIM_MAX_PASSES = 64`, stopping at
  the demand or at no progress; pass 1 still spares imminent-demote device
  leaves, pass 2 takes them.
- Unchanged guards: root is never released, `write_through_pending_id` /
  `load_back_pending_id` in-flight DMA blocks the node (and, transitively, its
  ancestors), `host_lock_ref != 0` blocks it.
- `SGLANG_HOST_RECLAIM_DEBUG=1` adds a rate-limited eligibility report
  (diagnostic only).

## 2. Per-request telemetry (`hicache_request.v1`)

`python/sglang/srt/observability/hicache_request_telemetry.py` (pure, CPU
testable) plus `python/sglang/srt/mem_cache/hicache_request_trace.py` (bounded
rid → facts registry, filled by the tree cache):

- token conservation over `prompt / L1 / L2 / L3`, `newly_prefilled_tokens`;
- `matched_source` vs `restore_source`, with L3 attribution preserved through
  host staging (`l3_via_host`, `l3_via_host_staging`; staging is transport, not a
  source);
- per-pool completion (`completed_pools`, `hybrid_restore_complete`);
- capacity and reclaim (`host_capacity_tokens`, `host_need_tokens`,
  `reclaim_want/released/passes/blocked_reason`), wait and failure reasons;
- two clock domains reported separately (cache trace monotonic-ns,
  request time-stats seconds), never chained;
- durability and `avoidable_recompute_tokens` stay `null` unless the exact
  operation proved the matched prefix, giving `outcome=partial,
  partial_reason=durable_unknown` instead of a guess;
- emission: opt-in (`SGLANG_HICACHE_REQUEST_TELEMETRY=1`), written by a
  scheduler-side JSONL sink (`SGLANG_HICACHE_REQUEST_TELEMETRY_FILE`) and also
  stamped onto the request time stats for `meta_info`; nothing in the scheduler
  reads it back, so scheduling behaviour is unchanged.

## Acceptance (all runs on the real GPU path)

1. Duplicate-pressure reproduction and A/B (`e053_duppressure.py`): 5 distinct
   8K prefixes fill a 21.7K-token host pool, `/flush_cache`, then restore each.
2. Load matrix 1K/4K/8K/16K × 2 rounds (`e053_load.py`), tier hits, recompute,
   TTFT/TPOT/throughput, ids vs the same request's first answer.
3. Telemetry sample + conservation/attribution/honesty inspection.
4. Unit suites for reclaim (9), telemetry (20) and the touched managers.
