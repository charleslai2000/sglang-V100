# E066 — Scheduler-owned Micro-Extend / Cognitive Runtime

## Verdict

**NOT ACCEPTED.** Real V100 runs now establish single-RID Append publication, score input capture, and correct 128-token budget/Usage accounting after fixing a deferred-finish deadlock. However, the same-RID independent score Oracle still shows material errors, the final fixed-budget run's Oracle capture file was contaminated by stale records and therefore cannot supply valid matching evidence, and a normal scheduler-owned full lifecycle Idle/resource snapshot was not recorded. Do not present E066 as accepted.

## 2026-12-06 targeted closeout

### OBSERVED

- Branch `v100-harness`, base commit `b240f74cc7`; GPU Tesla V100-SXM2-16GB, LFM3 FP16, page_size=1, non-overlap, Radix disabled.
- Removed the redundant `len(cognitive_runtime.appended_tokens)` term from both `Req.next_output_finishes_by_length()` and `Req.update_finish_state()`. Formal output length is now `len(req.output_ids)` only; `appended_tokens` remains tracking-only.
- CandidateScore oracle semantics now match production: run the candidate labels as the query IDs and score their probabilities from the final-position distribution after the distinct conditioning `token_ids` context. E066's plan now conditions on `[108,109]` and scores `[104,105]`, avoiding the previous error of using candidate labels as the conditioning sequence. Probe/Score/SequenceScore remain distinct transaction inputs and outputs.
- Real SDK run `/tmp/e066_fixed_sdk.json` (RID `e066-controller-b216e62986bf4d7aa32309b5b64bedab`) with the Cognitive final boundary 120 and OpenAI max_tokens 128 produced 128 IDs and Usage 128, but exceeded the Cognitive-specific boundary. Scheduler trace showed the Req remained in `FINALIZING` while finish was deferred, and Decode continued to 128; the `final_after_output_tokens=120` condition had been only a phase transition, not a hard stop.
- Fixed `Req.update_finish_state()` so reaching max_new_tokens while a CognitiveRuntime exists establishes the length finish immediately, independent of the finalizer flag. On the follow-up real SDK run `/tmp/e066_final_sdk_fixed.json`, Cognitive boundary and OpenAI max_tokens were both set to 128: `finish_reason=length`, response IDs=128, SglExt IDs=128, Usage=128. Scheduler lifecycle recorded `cognitive_length_budget_reached` at output_ids_len=128/finished_len=128, owner release to Req rows 4/4 and Mamba slots 4/4, then `final_output_published` at send offset 128. Append pairs occur exactly once and in order; the operation result list contains the expected five operations; transient IDs were absent from response text. Service was stopped normally and GPU memory returned to 0 MiB.
- Same-RID SDK/Teacher-Forcing comparison on a preceding full-budget-128 run (`/tmp/e066_fixed_sdk.json`; run itself was real V100, but the independent Oracle ran after stopping the server) measured max absolute errors: Probe 0.22663, CandidateScore 1.34237, SequenceScore 2.20848. This Oracle input capture had correct matching RID and validated input span, candidate labels and targets. It is discrepancy evidence, not equivalence.
- A different SDK run with the revised CandidateScore conditioning context has not been completed against a clean same-RID Oracle capture. `/tmp/e066_score_inputs_final.jsonl` contained six lines from an earlier RID; final Oracle correctly refused it. The attempt to create another capture was blocked by a server launch that did not remain available. No final numeric score-equivalence claim is made.
- Independent V100 ModelRunner transaction sweep (`/tmp/e066_modelrunner_recheck.log`) exercised repeated Probe/Discard and Append/Commit, short spans, SWA boundary and post-eviction cases. Across cases, candidate logits matched independent EXTEND exactly (max abs 0), selected final candidate log-probabilities matched exactly, resumed Decode logits matched exactly (max abs 0 and next-token equal); SequenceScore errors ranged 0.00546–0.04637. Discard resource snapshots returned exactly to their pre-transaction values. Commit cases consumed the expected reservation. Terminal direct-runner snapshot had 3/4 rows, 3/4 Conv slots, FULL free 584451, SWA free 3319 because the synthetic resident Req was intentionally still allocated; this is not a Scheduler Idle acceptance check.
- Focused tests passed: 20 tests across Cognitive runtime, Micro-Extend, causal score alignment, and OutputStreamer logprobs (one pre-existing pytest unknown `asyncio_mode` warning). `py_compile` and `git diff --check` passed.

### INFERRED

- The original extreme SDK output length (1000/1150 IDs with Usage 128) was caused by the Cognitive finalizer path repeatedly deferring the max-token finish after entering `FINALIZING`. The lifecycle log established that output_ids kept growing with `finished_reason=None` while `defer_terminal_state_to_finalizer` repeated; immediate hard finish at the request's length budget corrected the real output and Usage mismatch to 128/128.
- The prior fixed-budget-128 numerical errors indicate the operation readout does not yet match the standalone full-history EXTEND Oracle. Direct-runner correctness is strong evidence for the tested isolated transaction implementation, but it does not replace the production same-RID comparison.

### UNRESOLVED

- Run the revised candidate-conditioning plan on V100 with a freshly truncated, single-RID JSONL capture; compare all three score outputs to independent Teacher Forcing on those exact captured IDs. Current run's stale mixed-RID capture is explicitly invalid.
- Complete normal Scheduler-owned completion followed by strict owner-level Idle/resource accounting for the fixed build. Current release evidence is lifecycle snapshots from the Req finish handler, and the separate direct-runner sweep is not the scheduler Idle check.
- Keep acceptance blocked until the exact-context score comparison and strict resource closeout pass. The branch remains uncommitted for these post-`b240f74cc7` edits.

## Bounded conclusion

On the specified single V100/LFM3 FP16/page_size=1/non-overlap/Radix-disabled path, the Scheduler now treats formal Append IDs as output length once, enforces the actual output budget during deferred Cognitive finalization, and the real SDK returned internally consistent IDs and Usage for a 128-token run. Isolated transaction tests show exact candidate-logit and resumed Decode parity and bounded SequenceScore error. Exact same-RID production scoring equivalence after the revised CandidateScore conditioning, and strict Scheduler Idle closeout, remain unverified; E066 is therefore **NOT ACCEPTED**.
