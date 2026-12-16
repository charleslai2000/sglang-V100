# E067 SequenceScore prefill divergence follow-up — 2026-12-16

**Status: REWORK remains open. E067 is NOT ACCEPTED; production is NO-GO.**

## Scope and run identity

This follow-up localizes the first batch-versus-singleton compute difference for the reviewed SequenceScore rows. It does not change the approved C32/T8/B8/W16, FP16, page-256, non-overlap configuration or the 0.02 tolerance.

- Actual V100 batch-8 run: `20261216T082909Z-sequence-score-d73d0fdf`.
- Runtime/source commit: `f9d745dae1`; diagnostics and analyzer at final evidence commit `0cad6a87d7`.
- All eight prompts, output prefixes, operation boundaries, transaction spans, and transaction IDs passed the identity check. Exactly one real SequenceScore transaction Forward ran with eight rows; no candidate tokens were supplied.
- HF reference: prompt prefill, formal output token-by-token Decode, then causal transaction-token replay.
- Three fixed-history native singleton runs were completed for RIDs `...-000`, `...-001`, and `...-003`.
- Full raw captures, service logs, SDK results, snapshots, layer tensors, Oracle output, and singleton results are in `sequence-score-consumer/e067-sequence-score-prefill-out-proj-2026-12-16.tar.zst`.

## First observed compute divergence

The corrected analyzer matches the prompt prefill row by its actual Req-pool row and verifies the prompt token slice against the singleton trace. The Mamba physical slot IDs differ between the service and singleton processes, as expected; the state contents are compared only after resolving each request's own mapped slot.

For all three RIDs, at the first LFM3 short-convolution layer:

1. `in_proj` inputs and FP16 outputs match bitwise (32,768 and 98,304 values respectively).
2. Short-convolution projection input matches bitwise (16 × 6,144); its initial state matches bitwise (1 × 2,048 × 6).
3. Short-convolution output and final state match bitwise (16 × 2,048 and 1 × 2,048 × 6).
4. The first observed difference is `model.layers.0.conv.out_proj`: its input matches bitwise (16 × 2,048), but FP16 output differs by one or more representable steps (max absolute delta `0.000244140625`).

| RID | prefill rows | differing output elements | output RMS delta | batch FP32 reference RMS error | singleton FP32 reference RMS error |
|---|---:|---:|---:|---:|---:|
| `...-000` | 3 | 11,181 / 32,768 | 0.00000408446 | 0.00000350615 | 0.00000283360 |
| `...-001` | 3 | 11,216 / 32,768 | 0.00000358222 | 0.00000345253 | 0.00000299775 |
| `...-003` | 4 | 11,287 / 32,768 | 0.00000311941 | 0.00000296705 | 0.00000245069 |

For RID `...-001`, both paths have the same maximum absolute error against the CPU FP32 linear reference (`0.0002428293`); the singleton RMS error is lower. No implementation defect was established in the state mapping or short-convolution kernel. The evidence locates a batch-shape-sensitive FP16 linear projection boundary. It does not justify changing model precision or the acceptance tolerance. The architect must decide whether this numerical boundary is acceptable for E067.

## Actual SequenceScore results

The SDK SequenceScore consumer was exercised on the actual eight-row transaction Forward. Independent HF results at the scored row were:

| RID | SDK score | HF causal reference | absolute error | max transaction-span error | result |
|---|---:|---:|---:|---:|---|
| `...-000` | -22.98851585 | -22.95531654 | 0.03319931 | 0.03319931 | FAIL |
| `...-001` | -25.37906075 | -25.38198853 | 0.00292778 | 0.02770042 | FAIL (span) |
| `...-002` | -27.57917595 | -27.57569504 | 0.00348091 | 0.00348091 | PASS |
| `...-003` | -28.53085899 | -28.50282288 | 0.02803612 | 0.02803612 | FAIL |
| `...-004` | -31.06432724 | -31.04872322 | 0.01560402 | 0.01560402 | PASS |
| `...-005` | -24.62563324 | -24.62368393 | 0.00194931 | 0.00424957 | PASS |
| `...-006` | -31.99322891 | -31.98420143 | 0.00902748 | 0.00902748 | PASS |
| `...-007` | -32.06516266 | -32.07638931 | 0.01122665 | 0.01122665 | PASS |

The singleton SequenceScore comparisons for `...-000`, `...-001`, and `...-003` differ from the batch SDK value by `0.01952744`, `0.00976372`, and `0.02064323`. Thus `...-003` also exceeds 0.02 in the singleton-versus-batch comparison in this run. The native singleton path is not used as a substitute for the independent HF oracle. Earlier repeat outputs are preserved and differ numerically; this run is uniquely identified and is not combined with them.

The diagnostic analyzer's formal-state comparisons show downstream KV/Mamba state differences already at prompt prefill, before the formal Decode output and before any transaction. Transaction-prefix KV identity, Mamba state COW readback, actual batch-8 membership, and SDK operation identity checks pass. No threshold change, dtype change, forced-single-row production path, or unreviewed scheduling change was made.

## Scheduler and W16 regression record

The original architectural counterexample and corrected real run remain preserved under `evidence/w16-capacity/20261216T063155Z-w16-044f0acf/`. The before artifact records the three overdue dispatches at 16, 16, and 17 steps. The after artifact records all 21 operations accounted for exactly once, five actual Forward batches of sizes 7, 1, 7, 1, and 5, and every operation dispatched at wait step 16. A same-time resource snapshot verifies the 32 formal-request plus 8 transaction-row occupancy target. Scheduler idle-path regression coverage is in the committed scheduler tests referenced by the rework diagnosis.

## Reproduction and review files

- Run command: `experiments/M01-v100-v100-compat/tools/run_isolated.sh experiments/E067-v1.0-v100-compat/tools/e067_sequence_score_consumer.py --single-row-indices 0,1,3`.
- Analyzer: `experiments/M01-v100-v100-compat/tools/run_isolated.sh experiments/E067-v1.0-v100-compat/tools/e067_analyze_formal_decode_states.py <run-directory>`.
- Machine-readable state/layer comparison: `sequence-score-consumer/20261216T082909Z-sequence-score-d73d0fdf/formal-decode-state-diagnosis.json` in the archive.
- Original transaction record and server log are included in the archive and referenced by its embedded `evidence-index.json`.

## Regression checks

- `test_micro_extend_dynamic_batching.py`: **12 passed**.
- `test_scheduler_on_idle_load.py`: **5 passed, 3 subtests passed**. The isolated E067 environment does not contain the optional Hugging Face `datasets` package used only by broad test utility imports, so the test process injected an in-memory `datasets` placeholder that raises if any dataset is accessed. No environment package was installed or modified.
- The W16 regression evidence records 21/21 operations at exactly 16 Decode Steps after the fix; the architectural counterexample artifact remains intact.
