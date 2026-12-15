# Dynamic Micro-Extend A/B/C Run

## Scope

Actual V100 run, LFM3 FP16, C=32, T=8, maximum batch=8, max wait=16 completed Decode steps; page size 256, overlap/radix disabled. 32 requests × 256 output tokens, independent per-token Probe probability 1/32. No artificial pending hold. Exact randomized plans replayed across A/B/C for each repeat (seeds 6732401–6732403).

## Critical validity correction

The initial 3-repeat run at `/var/tmp/e067-dynamic-ab-verified-2026-12-15` was not eligible for A/B/C comparison: the B same-step test flag was set in clients, not the already-running scheduler. The service-side ledger shows all modes behaved like C. Its preserved reports are diagnostic only and excluded from this evidence.

The corrected run `/var/tmp/e067-dynamic-ab-corrected-2026-12-15` has valid A/C captures; its initial B rows were run with the same-step flag incorrectly shadowed by the wrapper and were superseded. B repeats 0–2 were rerun on a service started with `SGLANG_TEST_MICRO_EXTEND_SAME_STEP=1`, replaying the exact per-repeat plans. Their ledgers cover 266/266, 259/259, and 270/270 pending decisions. Every dispatch reason is `same_step`, wait max=0. Combined batch-size counts: 1:315, 2:297, 3:135, 4:32, 5:10, 6:6; no group exceeded 8 (largest planned group was 6). Every one of 96 requests returned 256 tokens and every planned operation identity matched.

## Valid throughput rows currently available

| Condition | Repeat | Effective output TPS | Mean request TPOT (ms) | Planned/observed Probes |
|---|---:|---:|---:|---:|
| A pure Decode | 0 | 327.05 | 58.47 | 0/0 |
| A pure Decode | 1 | 342.69 | 54.42 | 0/0 |
| A pure Decode | 2 | 274.72 | 77.85 | 0/0 |
| B same-step | 0 | 181.19 | 189.57 | 266/266 |
| B same-step | 1 | 153.42 | 197.20 | 259/259 |
| B same-step | 2 | 208.27 | 144.96 | 270/270 |
| C dynamic | 0 | 205.98 | 145.20 | 266/266 |
| C dynamic | 1 | 204.04 | 146.55 | 259/259 |
| C dynamic | 2 | 181.03 | 167.07 | 270/270 |

The C median is 204.04 TPS / 146.55 ms TPOT. B median is 207.83 TPS / 144.96 ms TPOT. A median is 327.05 TPS / 58.47 ms. These synthetic operation-heavy measurements do not demonstrate a throughput benefit; no benefit is claimed. B repeats replay the same seeds/plans and client ramp as A/C. B was rerun separately under the correct service-level flag, so comparisons are matched by plan/configuration but not by service time window.

## Transaction telemetry

Filtered service-side transaction streams are archived as `B-transactions.jsonl` and `C-transactions.jsonl`. Raw runs and reports remain under `/var/tmp/e067-dynamic-ab-corrected-2026-12-15/`; same-step B rerun reports and raw ledger are in `B-r0`…`B-r2` and `/var/tmp/e067-dynamic-ab-corrected-Btx-r12.jsonl`. Each trial's `transaction-summary.json` deduplicates to one scheduler decision per operation and checks exact planned/observed counts.

For valid B/C repeats, scheduler ledgers contain exactly 266/266, 259/259, and 270/270 decisions. C dispatch counts are 768 full, 18 timeout and 9 idle; B dispatches 795 operations as same-step only. C average Decode wait is 3.99, 4.47, 3.79 steps (maximum 16); B wait is zero. Ready-to-dispatch p50 is 131–176 ms for C and <1 ms for B. Probe end-to-end p50 is 414–445 ms for C and 81–89 ms for B. Process-wide resource peak snapshots: both B and C have 32 formal requests, transaction capacity 8, temporary request rows 8 and one Mamba state slot per active transaction. The snapshot spans each same-mode three-repeat service; it is not repeat-specific.

## Verification status and limitations

- Focused suite after resource-sampler compatibility fix: 39 passed, 15 subtests passed.
- Earlier unit failure found by expanded instrumentation (two test doubles lacked initialized resource-sampler fields); implementation fixed and affected plus full focused tests rerun successfully.
- Existing exact-decode parity/failure-isolation evidence remains in `../e067-batch-decode-parity-run4.json` and `../e067-batch-failure-isolation-run4.json`; not repeated here.
- Original valid C corrected run uses no pending hold. The service-side ledger path was set when the server started; clients alone cannot enable scheduler logging.
- Resource peak is process-wide for each three-repeat service, not broken down by repeat. A final candidate tag is intentionally not created: measured synthetic load does not show a throughput gain, and architecture acceptance remains separate. These results do not authorize ACCEPTED or production replacement.
