# E053 results

Branch `v100-harness`, base `e682a85d23`. LFM3-1.7B FP16, V100-16GB, page 256,
extent L3, `write_through`, `wait_complete`, `--hicache-host-memory-fraction 0.05`
(host FULL pool 21,760 tokens).

## 1. Duplicate-reclaim A/B — the capacity shortfall and its fix

Five distinct 8K prefixes are written (device + host duplicate + L3), the host
pool (21.7K tokens) is overrun by their duplicates, `/flush_cache` drops
device/host, and each prefix is restored. `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`
is the only difference between the arms.

| prefix | reclaim ON (default) |  |  | reclaim OFF |  |  |
|---|---|---|---|---|---|---|
|  | cached | storage | TTFT ms | cached | storage | TTFT ms |
| 0 | 8192 | 8192 | 359.5 | 8192 | 8192 | 360.0 |
| 1 | 8192 | 8192 | 353.1 | **4096** | 4096 | **5794.4** |
| 2 | 8192 | 8192 | 352.0 | **0** | 0 | **8078.3** |
| 3 | 8192 | 8192 | 352.6 | **0** | 0 | **8061.6** |
| 4 | 8192 | 8192 | 353.7 | **0** | 0 | **8064.4** |

With reclaim the staging allocation always succeeds: **5/5 full L3 restores,
0 recomputes**. Without it the host pool has no reclaimable Full-host leaf
(every host copy duplicates a still-resident device copy), so restores are
refused and the requests fall back to recompute: **1/5 full, 1/5 half,
3/5 zero**, i.e. **~23× worse TTFT** (352 ms vs 8.06 s) and 8K tokens of L3
read paid for nothing. This is exactly the r61 control failure mode.

## 2. Load matrix (reclaim ON, `e053_load.py`, 2 rounds each)

| length | TTFT ms | TPOT ms | storage restores | recomputes | ids match |
|---|---|---|---|---|---|
| 1K | 122.5 | 7.09 | 2/2 | 0 | yes |
| 4K | 250.4 | 7.74 | 2/2 | 0 | yes |
| 8K | 418.2 | 8.59 | 2/2 | 0 | yes |
| 16K | 417.4 | 8.58 | 2/2 | 0 | yes |

16K keeps the L3 restore (417 ms) rather than recomputing (≈8 s), and TPOT stays
flat, so the reclaim path does not trade decode latency for capacity.

## 3. Per-request telemetry (`hicache_request.v1`)

Sample record (`evidence/e053_telemetry.jsonl`, L3 restore after `/flush_cache`):

```json
{"schema":"hicache_request.v1","rid":"0457cc…","prompt_tokens":1033,
 "l1_tokens":0,"l2_tokens":0,"l3_tokens":1024,"cached_tokens":1024,
 "newly_prefilled_tokens":9,"matched_prefix_tokens":1033,
 "matched_source":"l3","restore_source":"l3",
 "durable_reusable_prefix_tokens":null,"avoidable_recompute_tokens":null,
 "tier_conservation_valid":true,"outcome":"partial",
 "partial_reason":"durable_unknown","invalid_reason":null, …}
```

- **Token conservation holds**: 1024 cached + 9 newly prefilled = 1033 prompt;
  the 9 new tokens are the appended suffix, so no token is double counted.
- **Attribution**: `matched_source=l3` with `l3_tokens=1024`; when the read is
  staged through host memory the classifier reports `l3_via_host` and
  `restore_source=l3_via_host_staging`, i.e. staging never steals L3 credit.
- **Honesty**: no path in this tree proves a durable reusable prefix for the
  request, so `durable_reusable_prefix_tokens` and `avoidable_recompute_tokens`
  are `null` and the record is `partial/durable_unknown` instead of claiming
  avoidable recompute.
- **Capacity/reclaim** fields are filled only when the staging allocation
  actually measured a shortfall (`host_capacity_tokens`, `host_need_tokens`,
  `reclaim_*`), otherwise `null`.
- **Path**: opt-in (`SGLANG_HICACHE_REQUEST_TELEMETRY=1`) → tree cache fills the
  rid-keyed trace → output streamer builds the object and appends it to
  `SGLANG_HICACHE_REQUEST_TELEMETRY_FILE` (and stamps the request time stats for
  `meta_info`). The exporter-visible route was probed but not delivered: this
  tree's `ReqTimeStatsBase.__getstate__` whitelists state and the reference
  `meta_info["hicache"]` never reached the frontend, so the scheduler-side sink
  is the dependable path and is what the evidence uses.

## 4. Tests

| suite | result |
|---|---|
| `test_host_duplicate_reclaim.py` (new, 9 cases) | 9 passed |
| `test_hicache_request_telemetry.py` (new, 20 cases) | 20 passed |
| `test_output_streamer_{logprobs,customized_info}.py`, `test_setwise_score_mixin.py`, `test_req_time_stats.py` | 109 passed |
| `test_hicache_restore_reliability.py`, `test_request_metrics_exporter.py` | 26 / 17 passed |

The reclaim suite pins: bottom-up release under write_through, deepest-first
order, a 12-level chain yielding its full 12K in one call, stopping at the
demand, a locked leaf blocking its ancestors, a pending storage write blocking,
`write_back` keeping its old order, the skip env, and the TP cross-check digest.

## 5. Honest gaps

- **Rust TreeCore parity is source-only**: torch 2.9.1 is outside the extension's
  2.11–2.14 window, so the crate cannot compile here (`tch`/`torch-sys` ABI), and
  the executed backend is the Python core. The Rust diff mirrors the Python
  semantics (policy gate, prefix-closure guard, demand-driven 64-pass walk) but
  was not run.
- Telemetry stage latencies (`storage_query`, `prefetch_to_ready`) stay empty for
  requests whose restore did not pass through the instrumented prefetch hooks
  (device/host-resident hits), and `request_stage_seconds` needs metrics-enabled
  time stats; the sample above is a full-L3 case.
- The duplicate-pressure A/B is a single machine state per arm (5 prefixes each);
  the direction is unambiguous (5/5 vs 1/5) but not a multi-seed distribution.
