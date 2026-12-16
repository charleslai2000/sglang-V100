# E067-P02: residual throughput and Active Decode capacity

## Scope and identity

This is a performance and capacity follow-up to sealed P01. P01 numerical
failures, the `0.02` tolerance, and the historical unclassified Strict BUSY
event remain unchanged. No production Scheduler or allocator code changed.

- Frozen runtime base: `647807cf95b87d3beea161286a30ac5283565087`.
- The paired runner was executed at `214d9c3a50697e1f5e6243222dc3edbde4bad48f`;
  the only difference from the frozen base is experiment tooling.
- Host: V100-SXM2-16GB, UUID `GPU-eaeb0cc6-58aa-8413-bef3-7fb075992189`.
- LFM3 FP16, C32/T8/B8/W16, page 256, non-overlap, Radix off,
  speculation off, pending hold 0, strict BUSY on.

## P01 residual-path attribution

The accepted fixed-plan C0/C1 run is
`/var/tmp/e067-p01-audit-package/formal/20261216T102457Z-1aa960a40a/`.
Its source was `f0ce00ddc589e746f1907d1eab2e4cc14fc40f38`. Across three rounds,
A median effective output throughput was 731.55 tok/s, C0 299.95 tok/s, and C1
470.04 tok/s. C1 recovered 56.7% over C0 and remained 35.7% below A.

The 795 successful Probe operations in each C0/C1 condition used 105 actual
transaction Forwards, with 96 batch-8 Forwards. The unique-Forward timestamps
sum shared work once:

| Phase | C0 | C1 |
| --- | ---: | ---: |
| dispatch to Forward start | 16.088 s | 1.099 s |
| Forward start to completion (includes worker call and synchronization) | 8.187 s | 8.102 s |
| Forward completion to last member cleanup | 12.302 s | 2.275 s |

The stage observer in `/var/tmp/e067-p01-stage-final/stages.jsonl` measured
96 non-warmup batch-8 Forwards per condition. C0 `sampling_state_prepare` was
155.094 ms mean (P50 152.056 ms); C1 was 0.518 ms mean (P50 0.497 ms).
History replay was 27.931 ms mean in C0 and 0.022 ms in C1. C1 replayed zero
history tokens on the transient fast path in the representative current run.
By contrast, C1's `forward_host_enqueue` remained 47.707 ms mean and explicit
CUDA synchronization 30.933 ms mean in the P01 stage records. The P01
one-Forward Nsight evidence measured scatter/gather kernels at 1.856 ms total;
that was diagnostic evidence for the old per-token penalty path, not a complete
Decode trace or a GPU/host split for the optimized C1 path.

For C1, operation-ready wait sums are latency across operations, not exclusive
Scheduler wall time. The three measured wait-step sums are 1094, 1159, and
1145. The independent simulation predicted 1094, 1159, and 1126. The first two
match; the third is 19 steps higher. Decode boundary entries exist only at
transaction events, while native step-time records are sampled every 40 Decode
Forwards, so the exact per-round Decode Forward totals and batch distribution
cannot be recovered from this ledger.

## Sustained A/C1 pair

Run `20261216T175700Z-6999d2aa63` submits three frozen 32-request plan sets
(96 unique requests total) through 32 SDK workers. The 64 pending jobs remain
in the client thread-pool queue; server `#queue-req` stays zero. Each condition
produced 24,576 output tokens. A and C1 have identical logical IDs, seeds, and
plan digests. The measurement is a sustained-workload comparison, not a
finite-batch optimization claim.

| Condition | Client window | Effective output TPS | Request P50 / P95 | Stable native gen TPS median | Stable sampled running req |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 35.816 s | 686.16 | 11.61 / 12.65 s | 721.10 | 32.00 |
| C1 | 53.734 s | 457.36 | 17.46 / 19.44 s | 478.92 | 28.07 |

The sustained C1 client throughput is 33.35% below A for this paired workload.
The stable server metric is periodically sampled and includes synchronous
Micro-Extend time. CUDA Graph hit rate was zero in both stable sample sets.

C1 reconciles all 795 planned operations to SDK results and server decision and
cleanup rows. It executed 101 unique transaction Forwards: 98 batch-8, two
batch-2, and one batch-7; dispatch reasons were 98 full, two timeout, one idle.
Maximum operation wait was 16 Decode Steps. Ready-to-cleanup latency was P50
263.70 ms, P95 651.14 ms, max 1178.52 ms. Summed once per unique Forward,
dispatch-to-start was 1.078 s, Forward start-to-complete 8.153 s, and
Forward-complete-to-last-cleanup 2.267 s. Ready waiting across members is not
added to these Scheduler wall phases.

## Capacity and refill result

The 68 same-time measured resource snapshots show 32 formal requests at every
sample: 23–24 Decode-active plus 8–9 paused. Transaction capacity and temporary
Req rows are 8/8; ReqPool logical size is 32, physical allocator rows 41
(32 formal + 8 transaction + 1 native padding), and available formal rows are
zero. Mamba has 40 active slots of 64. SWA KV availability in these snapshots
is 19,968–22,784 tokens; full-KV availability is 755,456–758,272 tokens.

`get_num_allocatable_reqs()` is bounded both by the active batch budget and by
`schedulable_available_size()`. Paused requests remain in ordinary ReqPool
occupancy; therefore a new formal request cannot use a Decode vacancy while
the C32 formal rows are resident. The sustained client queue does not become a
server waiting queue because the 32 workers are occupied by their in-flight
requests, including paused requests. The source and same-time snapshots prove
the current admission limit; a queued-server refill experiment was not
possible without exceeding the 32 in-flight client limit or changing the
formal-row ownership/capacity contract.

An occupancy-only refill simulation would target 32 active rows while up to 8
formal requests are paused, or 40 ordinary Req rows plus 8 transaction rows
and one padding row (49 physical rows). This is 8 more formal rows than the
current 41-row allocation. Mamba would rise from 40 to at most 48 active slots
of 64 in that hypothetical; the additional KV and end-to-end throughput are
not measured. The observed stable active Decode deficit is about four rows
(32 target minus 28.07 sampled mean); it is not converted into a TPS estimate.

## Profiling and limits

The valid P02 pair uses lightweight Scheduler ledger and native metrics. Exact
Decode Forward counts, every Decode batch size, and a per-step Decode timing
histogram remain **UNKNOWN** because the native reporter is sampled every 40
Decode Forwards and P02 did not log each Decode batch identity.

The representative P02 stage record is
`20261216T181206Z-4a732a87cb/service-C1/profiled-forward.json`: one real
batch-8 Probe Forward, history replay 0.015 ms with zero replayed tokens,
`forward_host_enqueue` 48.283 ms, explicit CUDA synchronize wait 2.351 ms,
and row-result slicing 2.893 ms. The corresponding Nsight `.nsys-rep` was not
flushed in two controlled attempts. Those attempts and logs are retained but
are not presented as Nsight data. A pure GPU-kernel versus Host/sync split for
the optimized C1 path remains **UNKNOWN**.

The next worthwhile investigation is the optimized Micro-Extend
`TPWorker.forward_batch_generation` host-call/synchronization path, alongside
an architecture review of separating C32 Decode-active capacity from 40
resident formal rows. Neither change is part of this milestone. Production
replacement remains NO-GO; this report does not revise P01 acceptance or
reopen numerical review.

## Reproduction and raw evidence

```bash
experiments/M01-v100-v100-compat/tools/run_isolated.sh \
  experiments/E067-v1.0-v100-compat/tools/e067_p02_sustained.py \
  --conditions A C1
experiments/M01-v100-v100-compat/tools/run_isolated.sh \
  experiments/E067-v1.0-v100-compat/tools/e067_p02_analyze.py \
  --run-dir experiments/E067-v1.0-v100-compat/evidence/p02-sustained/20261216T175700Z-6999d2aa63
```

The raw pair, two profile attempts, profiles' detailed stage records, native
server logs, client responses, transaction ledgers, P01 attribution inputs,
and hashes are indexed in the separate P02 evidence archive.
