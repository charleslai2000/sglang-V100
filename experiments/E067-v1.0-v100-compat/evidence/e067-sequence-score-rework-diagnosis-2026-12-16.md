# E067 SequenceScore rework diagnosis — 2026-12-16

**Status: REWORK remains open. E067 is NOT ACCEPTED; production is NO-GO.**

## Run identity and evidence

- Actual batch-8 service run: `20261216T073037Z-sequence-score-5a49bbce`.
- Batch runtime source was `190547bf4746d3b72e1407628989e4727789b91c`; diagnostic replay tooling is versioned at the final candidate commit.
- All eight prompts, formal output prefixes, operation boundaries, spans, transaction inputs, and operation identities match the approved source plan. The run produced one actual batch-8 SequenceScore Forward.
- Source plan SHA-256: `9d372e5904b51c47e809aee5dca881ab247efdf1fcb17be7a747f044fc4af6ce`.
- Raw request/SDK records, transaction ledger, Forward records, server log, layer/logit tensors, HF Oracle, per-row native singleton records, exact formal KV/Mamba snapshots, and controlled state replays are in `evidence/sequence-score-consumer/e067-sequence-score-state-diagnosis-2026-12-16.tar.gz`.
- Archive SHA-256: `872f3917e9932e6cc6c5f6f4c8a7a6a8ac645820114ccbfa75145812596cf454`.
- Detailed machine-readable analyses: `sequence-score-consumer/20261216T073037Z-sequence-score-5a49bbce/sequence-layer-diagnosis.json` and the two `controlled-replay-diagnosis.json` files under `sequence-score-consumer/controlled-state-replay/`.

## Oracle results

The HF reference uses prompt prefill, formal output token-by-token Decode, and causal transaction replay. The SDK consumer used the real eight-row SequenceScore Forward; Append-style candidates were not used or counted.

| RID | Batch SDK SequenceScore | HF stream reference | Absolute error | Result |
|---|---:|---:|---:|---|
| `...-000` | -22.98851585 | -22.95531654 | 0.03319931 | FAIL |
| `...-001` | -25.35367775 | -25.38198853 | 0.02831078 | FAIL |
| `...-002` | -27.57917595 | -27.57569504 | 0.00348091 | PASS |
| `...-003` | -28.51117706 | -28.50282288 | 0.00835419 | PASS |
| `...-004` | -31.06432724 | -31.04872322 | 0.01560402 | PASS |
| `...-005` | -24.62563324 | -24.62368393 | 0.00194931 | PASS |
| `...-006` | -31.99236679 | -31.98420143 | 0.00816536 | PASS |
| `...-007` | -32.06516266 | -32.07638931 | 0.01122665 | PASS |

The highlighted RID `...-003` reproduced the real SequenceScore consumer with transaction `[310,104,204]`, target token `104` at its first transaction row, and `score_positions=[0]`; it passes the 0.02 tolerance. Its native singleton result was -28.51021576 (batch/singleton delta 0.00096130).

RID `...-000`'s singleton Oracle result was -22.96898842 (HF delta 0.01367188); RID `...-001`'s was -25.36929703 (HF delta 0.01269150). These singleton comparisons do not erase either batch-8 failure.

## State and first observed compute divergence

**A — state after formal Decode:** all eight request histories and operation positions match. For the three singleton-compared rows (`...-000`, `...-001`, `...-003`), prefix lengths are 17, 17, and 18 respectively. Their end-of-Decode KV values differ between the batch service and fixed-history singleton replay in all 11 attention layers; Mamba Conv state also differs (RID `...-000` max absolute 0.0078125, RMS 0.00019403). This establishes an A-boundary state difference but does not identify the first Decode layer/step that created it.

**B — transaction ownership/copy:** every transaction prefix maps to exactly the same physical cache indices as its live request. The deferred Mamba COW source and destination Conv state was bitwise equal. No prefix page was copied or released by the diagnostic.

**C — identical-state Extend replay:** the batch KV and Mamba snapshot for each tested RID was injected into a singleton runner. Readback checks for K, V, Mamba Conv, and temporal state all passed bitwise. For RIDs `...-000` and `...-001`, the first captured difference was `model.layers.0.conv.in_proj`: its input was bitwise equal, while its FP16 output differed by max 0.00048828125 (RMS 6.6601e-6; 30 of 6144 values differ for RID `...-000`). CPU FP32 projection references differed by only 2.98e-7 max for RID `...-000`; FP16 errors were balanced (2610 elements closer to FP32 on batch, 2564 on singleton, 970 ties). The difference accumulates through later layers.

The controlled singleton SequenceScore differed from the batch SDK result by 0.01562119 for RID `...-000` and 0.01976967 for RID `...-001`, both within 0.02. This is evidence of a batch-shape-sensitive FP16 compute boundary with identical inputs. It does not explain the full batch-versus-HF error by itself, and the first divergence within formal Decode remains unlocalized. No production precision change or single-row workaround was made.

At D, the fixed-state RID `...-000` last hidden state differs by max 0.03515625 (RMS 0.00942129), full logits by max 0.04882813 (RMS 0.00857575), target-token logit by 0.015625, and target logsumexp by only 0.00000381. Its batch/singleton input-token logprob delta is 0.01562119 and final SDK batch result is `-22.98851585`. RID `...-001` hidden/logits max deltas are 0.03710938/0.046875, target-logit delta 0.00415039, logsumexp delta 0.01561928, and input-token logprob delta 0.01976967. Full tensors and per-row scalars are in the controlled replay records.

## Earlier diagnostic runs

All earlier run directories remain preserved. `064741` had incomplete layer capture; `065126` lacked KV value capture; `065723`, `070135`, and `070513` predate complete state capture; `071639` and `072425` captured sliding-window KV with the wrong index mapping and must not be used for state-difference conclusions. The authoritative KV/state comparison is the corrected `073037` run only.

## Related scheduler verification

The W16 max-wait regression and Scheduler idle-path checks are in the existing rework evidence: `evidence/w16-capacity/20261216T063155Z-w16-044f0acf/` (21 operations each dispatched at wait step 16, including a same-time peak of 32 formal requests plus T=8 transaction rows) and the committed scheduler test results referenced by the rework candidate. The later commits only add opt-in diagnostic capture/replay tooling; they do not change W16, scheduler dispatch, or normal idle semantics.
