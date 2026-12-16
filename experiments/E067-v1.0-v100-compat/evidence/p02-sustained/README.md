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

## P02-R1 Nsight repair and attribution

The original two profile attempts are preserved as failed evidence. Their
root cause was confirmed in source: the runner built an Nsight command but
passed the bare server path to `Popen`; the profile shutdown path also lacked
the `signal` import. CPU mocks now assert the exact normal/profile argv passed
at the `Popen` boundary, nonzero profiler exit, missing report, and export
failure. The repaired runner verifies Nsight 2024.6, actual descendants,
capture range, a parseable `.nsys-rep`, exported SQLite CUDA records, and
process/correlation membership before reporting success.

The first repaired trace (`20261216T185737Z-56cbb03933`) captured one real
batch-8 Probe at mean formal history 17 tokens. It is retained as the short
history sample and is not treated as representative. After matching the P02
full-batch history distribution, one additional profile-only run captured
`20261216T190611Z-ba5dff7905`, Forward
`20261216T190611Z-ba5dff7905-C1-forward-000019`, batch size 8, with member
histories `[111,136,125,133,137,132,147,139]` (mean 132.5 tokens). The
Nsight report and SQLite are local in that run directory; `nsys-analysis.json`
is the compact derived report. Target process PID 505126 is `sglang::schedul`.
All 505 kernel correlation IDs have CUDA Runtime records; all 43 memcpy
records correlate with CUDA Runtime APIs. The report contains 505 target
kernels, 737 target-thread Runtime calls, 43 memcpys and the batch/worker/sync
NVTX ranges.

For the marked 97.190 ms host capture interval, target GPU kernel durations
sum to 76.909 ms and the GPU-busy union is also 76.909 ms (no overlapping
kernel intervals in this capture); 20.281 ms of the interval has no target
kernel activity. Kernel families: the generic `_fwd_kernel` symbol ran 11
times for 70.219 ms, GEMM/Linear symbols 202 times for 5.648 ms, Conv 13
times for 0.104 ms, logits/logprob 0.035 ms, and other kernels 0.903 ms. The
model has 11 attention and 13 Conv layers; the 11-call symbol count aligns
with the attention layers and the configured LFM3 `Lfm3Attention` →
`RadixAttention` → Triton backend path, though Nsight's generic symbol alone
does not provide a Python stack mapping.

The stage recorder reports native prepare/reservation 4.707 ms, sampling
state 1.193 ms, ForwardBatch/geometry 0.859 ms, TPWorker call 59.315 ms,
copy-done wait 0.005 ms, explicit `torch.cuda.synchronize` wait 27.393 ms,
and result slicing 3.794 ms. Nsight records 27.289 ms in
`cudaDeviceSynchronize`, aligned with the explicit sync NVTX interval. The
CUDA Runtime API durations total 36.532 ms, including 2.882 ms
`cudaLaunchKernel`, 2.239 ms `cudaLaunchKernelExC`, 2.178 ms `cuLaunchKernel`,
and 0.828 ms `cudaMemcpyAsync`; these API durations overlap GPU execution and
must not be added to kernel time. The 43 GPU copies total 56.7 μs and 8.19 MB
(mostly device-to-device). The synchronization wait is real observed waiting,
not a proven removable cost. Profiling control itself took 365 ms to start
and 9.325 s to stop/flush; both are excluded from performance conclusions.

This representative capture supports attention work over the transaction
history as the largest remaining GPU cost. A prior short-history capture had
36.100 ms in the same generic symbol at mean history 17; the two captures are
descriptive shape evidence, not a controlled scaling experiment. The next
optimization review should focus first on the existing Extend attention path
for these long histories. This stage does not implement that optimization.

## P02-R1 Decode/Prefill diagnostic pair

Run `20261216T190939Z-8516b811d2` used the same 96-request fixed plans for A
and C1 and completed all 24,576 output tokens in each condition with matching
logical IDs, seeds and plan digests. Default-off Scheduler instrumentation
records the actual `run_batch` mode, size, members, occupancy and wall time
before result processing; transaction stages now carry monotonic boundaries.
The pair is diagnostic-only because per-Forward file logging adds observer
work; it does not re-certify P02 throughput.

| Condition | Client wall | Effective output TPS | Request P50 / P95 | Stable sampled server gen TPS |
| --- | ---: | ---: | ---: | ---: |
| A | 35.555 s | 691.20 | 11.94 / 12.05 s | 701.68 |
| C1 | 59.328 s | 414.24 | 19.14 / 21.35 s | 440.43 |

Actual Scheduler Forward summaries, filtered from first request start to
final response completion (warmup and tail drain excluded):

- A: 765 ordinary Decode Forwards, all batch 32 (24,480 Decode rows); 15
  Prefill Forwards process 96 prompt rows. Summed `run_batch` wall: 30.960 s
  Decode and 0.748 s Prefill.
- C1: 918 ordinary Decode Forwards, mean batch 26.667 (24,480 Decode rows);
  93/918 are batch 32. There are 60 Prefill Forwards processing the same 96
  prompt rows. Summed `run_batch` wall: 38.052 s Decode and 3.198 s Prefill.
- C1 executed 101 unique transaction Forwards: 98×8, 2×2 and 1×7; dispatch
  reasons 98 full, 2 timeout and 1 idle. All 795 operation identities match
  plan, SDK result, server decision and cleanup. Wait maximum is 16 Decode
  Steps. Per-Forward transaction stage sums are in the derived analysis.

The 32-client pool starts with 64 additional jobs on the client side; server
waiting queue remains zero. Across C1 Decode boundaries, 632 steps occur while
client jobs remain queued: 2,354 Decode rows are vacant, 2,313 align with
paused requests, and 41 remain unmatched. After client queue drain while 32
client calls are still in flight, 193 steps have 693 vacancies, 692 matching
paused requests. The final 93 tail steps (client queue empty and fewer than 32
client calls in flight) account for 1,849 vacant Decode rows, 201 paused rows,
and 1,648 other vacancies. These are boundary snapshots and do not prove a
per-token residency history. The matching 68 same-time resource snapshots
show 32 formal rows occupied (23–24 Decode-active, 8–9 paused), T 8/8,
transaction rows 8/8, logical ReqPool 32/physical 41/available 0 and Mamba
40/64. Admission cannot replace a paused request under C32: the in-flight
client call still owns one of 32 client workers, and all formal rows remain
resident. No 32+8 refill or TPS extrapolation was attempted.

The prior official P02 pair remains A 35.816 s / C1 53.734 s, an extra
17.918 s. Its unique transaction Forward phases account for 1.078 s
dispatch-to-start + 8.153 s Forward-start-to-complete + 2.267 s
complete-to-last-cleanup = 11.498 s (64.2%); the remaining 6.420 s is
**UNKNOWN** in that official run. The new diagnostic pair shows Decode
`run_batch` wall +7.091 s and Prefill +2.450 s versus A, but those are from a
different instrumented run and are not arithmetically assigned to the old
17.918 s delta. The diagnostic C1 unique transaction-forward wall is
8.981 s, computed once from each Forward's monotonic start-to-record
interval. The previously quoted 9.023 s was a sum of component timers and
double-counted 43 ms across nested boundaries; component values remain in
`analysis.json` as non-additive measurements.

## Limits and status

Exact Decode batch counts in the original official P02 throughput run remain
unavailable because that run sampled native counters every 40 Decode Forwards.
The separate R1 diagnostic pair has complete per-Forward traces: A 765 Decode
Forwards, C1 918. Its client throughput is observer-affected and is not a
replacement performance baseline. Nsight is one transaction Forward,
not an end-to-end profile; pure GPU vs exposed scheduler/Host time beyond the
captured timeline remains **UNKNOWN**. Resource peaks are selective same-time
snapshots, not continuous occupancy. No production Scheduler, allocator,
admission, capacity, B8/W16, numerical behavior, or P01 decision changed.
The historical Strict BUSY status and production NO-GO are unchanged. P03
TileLang transaction dispatch validation is now in progress.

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
