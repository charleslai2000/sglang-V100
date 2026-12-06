# E066 — Scheduler-owned Micro-Extend / Cognitive Runtime

## Verdict

**NOT ACCEPTED.** Output budgeting is verified on V100; same-RID scoring shows material production-vs-oracle errors. Scheduler-owned normal finish/release completed, but a direct numeric strict-idle report and first per-layer state divergence were not captured.

## 2026-12-06 targeted closeout

### OBSERVED

- Target: Tesla V100-SXM2-16GB, LFM3 FP16, page_size=1, non-overlap scheduling, Radix Cache disabled.
- Committed implementation base `9c116c5498` (`fix: cap cognitive output budget and align score oracle`). Formal output length is `len(req.output_ids)`; appended_tokens is tracking-only. CandidateScore uses a distinct conditioning context `[108,109]` and labels `[104,105]`.
- Fresh SDK V100 run `/tmp/e066_rid3_sdk.json`, RID `e066-controller-68aa7591082f438cb01dbc9f58fd6e97`, captured to initially empty `/tmp/e066_score_inputs_rid3.jsonl`: exactly three scoring records, all same RID, with captured formal IDs and operation inputs. Probe included `[103]`; CandidateScore conditioning `[108,109]`, labels `[104,105]`; SequenceScore positions mapped causally to targets `[106,107]`.
- Complete SDK response: 128 response token IDs = 128 SglExt token IDs = Usage completion_tokens 128; finish `length`; expected five operations returned and Append IDs were checked once/in-order by the harness.
- Independent Teacher Forcing ModelRunner Oracle on these exact IDs: Probe `[-14.018899,-15.113626]` vs Scheduler Micro-Extend `[-13.792268,-15.198518]`, max abs error **0.226631**; CandidateScore `[-11.619539,-12.585360]` vs `[-12.961912,-13.854246]`, max abs **1.342373**; SequenceScore `[-16.151266,-13.192694]` vs `[-17.705526,-15.401171]`, max abs **2.208477**. No equivalence claim.
- Native `/generate` token-ID logprobs on exact captured Probe/CandidateScore inputs returned Probe `[-14.004457,-15.100161]` and CandidateScore `[-11.618070,-12.586820]`. These closely match the independent Oracle (max deltas 0.01444 and 0.00146), but differ materially from production Micro-Extend. Native SequenceScore was not successfully aligned to causal predictor positions; its response is not evidence for SequenceScore parity.
- Separate normal Scheduler completion run `/tmp/e066_idle_sdk.json`: 128 response/SglExt IDs and Usage 128. Lifecycle events show normal finish handling, release to Req rows 4/4 and Mamba slots 4/4, final output send offset 128, then batch-result completion. The serving process remained alive for >15 seconds after the response; `/health` succeeded and no strict memory assertion appeared in its log. The strict idle path calls `_check_all_pools()`, `_check_req_pool()`, and byte-accounting verification. A direct numeric checker output was not captured; claim limited to no detected assertion and observed owner availability.
- The Oracle initially OOMed while the serving service still occupied GPU memory. It ran successfully after the server was stopped; all work stayed within authorized V100. GPU is now free (0 MiB).

### INFERRED

- Native Generate agreement with ModelRunner for Probe/CandidateScore, against the materially different Scheduler values, localizes the discrepancy to the production Micro-Extend execution/readout path rather than stale RID, candidate conditioning semantics, or the reference values. This does not identify the exact responsible forward input/state.
- SequenceScore's same-RID large mismatch establishes a real issue beyond the prior CandidateScore context correction. Actual per-layer FULL/SWA/Conv snapshots and Forward metadata at the first differing transaction stage were not captured; no state-corruption root cause is claimed.

### UNRESOLVED

- Instrument the first transaction-stage divergence with exact ForwardBatch metadata and actual FULL/SWA/Conv state snapshots, then repair and repeat the three-way comparison. Do not broaden the cancellation matrix or scheduling architecture.
- Capture a direct numeric strict Scheduler Idle checker report on a subsequent verification run. Existing evidence establishes normal release and no observed assertion, not an archived all-pool checker result.

## Bounded conclusion

The output budget and full SDK token accounting pass on real V100. Fresh single-RID operation inputs are verified, but three-way numeric evidence disproves scoring equivalence for all three operations (production max absolute errors: Probe 0.226631, CandidateScore 1.342373, SequenceScore 2.208477). Normal finish/release restores all Req rows and Mamba slots; strict idle checking produced no observed assertion, but direct numeric output is absent. E066 remains **NOT ACCEPTED**.
