# E066 Scheduler request lifecycle — status

## Verdict
**NOT ACCEPTED / score oracle unresolved.** The ordinary Abort Finish Handler regression is fixed and the matched plain-Abort V100 run passes strict idle checks. SequenceScore now uses causal target-token alignment, and Probe requires explicit text and candidate IDs; a real same-Req V100 SDK request returned non-empty Probe/CandidateScore/SequenceScore results, completed normally, and did not leak transient input IDs. An independent Teacher Forcing check passed for separate deterministic ModelRunner input, but an exact-token oracle comparison for the SDK scores remains unresolved; no numerical equivalence claim is made for the SDK run.

## Scoring closeout — 2026-12-05

### OBSERVED
- `python/sglang/srt/managers/micro_extend_scheduler.py` now sets input-logprob targets to `[ids[1:], ids[-1:]]`, matching SGLang's causal logprob convention. The final EXTEND row predicts a next token, not an input token, so its placeholder is not part of SequenceScore.
- `sequence_score_rows(prefix, span_stop, positions)` maps absolute target-token positions to the previous causal input-logprob row and rejects cached-prefix and final-next-token targets. The runtime test plan positions are converted from the explicit extension's relative target positions to absolute request positions.
- Probe now rejects empty text or missing candidates and reads candidate conditional logprobs from the logits at the end of the Probe text. Missing score tensors and empty SequenceScore requests fail rather than returning empty arrays. The SDK helper asserts all three operations return non-empty numeric arrays.
- Real V100 SDK run RID `e066-controller-a28aa60651bb4a61bb6765b4acd035a4` on `/var/tmp/lfm3`, Tesla V100-SXM2-16GB, FP16, Triton, page_size=1, Radix disabled, non-overlap, CUDA graphs disabled: one Chat Completions Req returned `finish_reason=length`, 1004 output token IDs, and five operation results. Probe `[-13.7922678, -15.1985178]`, CandidateScore `[-10.0231113, -9.0934238]`, SequenceScore `[-17.7055264, -15.4011707]` at absolute target positions `[4499,4500]`. Append IDs `[101,102,110,111]` were present at the output tail; transient IDs were absent from response text. Server log `/tmp/e066-final-server2.log` reached ready, `/health` returned 200, and no Scheduler exception/pool-leak signature appeared. Service exited; GPU memory returned to 0 MiB.
- Separate direct ModelRunner deterministic full-sequence EXTEND comparisons in `/tmp/e066_final_teacher_forcing2.log` showed max candidate-logit error 0.0, final-position candidate-token logprob error 0.0, input-token logprob error 0.0, and full-sequence SequenceScore max absolute error 0.04637 across short, SWA-boundary, post-eviction, commit/discard cases. Decode argmax matched in all cases. This comparison used its own synthetic sequence, not the SDK request's prompt and operation spans.
- `experiments/E066/tools/teacher_forcing_score_oracle.py` is an independent full-sequence EXTEND runner. Exact SDK prompt reconstruction via the LFM3 tokenizer and Cognitive test prefix produced 4491 tokens after accounting for the final whitespace separator and matched SDK `prompt_tokens=4491`. The oracle then failed before scoring because the current standalone runner allocator could not allocate KV for the reconstructed sequence. No comparison values were produced, so no partial or inferred oracle agreement is claimed.
- Added `test/registered/unit/managers/test_cognitive_score_alignment.py`; focused E066 suites passed: 19 passed, with one existing unknown `asyncio_mode` warning. `py_compile` and `git diff --check` passed.

### INFERRED
- The separate ModelRunner experiment supports the causal target-row mapping on the tested V100/page_size=1/no-Radix setup. It does not validate the exact SDK values, since those operations ran in a different token context.
- The SDK run supports same-request completion, Append visibility, and non-leak behavior for the specific executed input. Healthy service and aggregate Idle checks do not alone establish the exact release disposition of every resource owner.

### UNRESOLVED
- Obtain the exact operation-context teacher-forced logits and compare them numerically to the SDK's Probe, CandidateScore, and SequenceScore outputs. The prepared oracle reconstructs the prompt count but currently fails KV allocation; independent direct-runner results cannot fill this evidentiary gap.
- `test_invariant_checker.py` collection remains blocked by missing environment dependency `datasets` (`ModuleNotFoundError`); no dependency was installed.

## Cancellation and Abort evidence (prior runs)

### OBSERVED
- Frozen `cc184f9efe` baseline passed matched V100 ordinary Abort; pre-fix E066 source returned Abort then failed strict pool accounting. The ordinary completed-request Finish Handler dispatch was restored in `batch_result_processor.py`.
- Matched post-fix plain Abort RID `e066-abort-plain-fixed-20261205-1341` returned `finish_reason=abort`, `/health` 200, no strict Idle invariant failure. Ordinary length and stop completions remained healthy.
- Prior Cognitive full-operation and SSE runs completed one request with terminal operation results and no detected Probe/Score input leakage.
- Prior external duplicate-Abort runs covered pending Micro-Extend and Cognitive Decode; each yielded one client terminal Abort response and one recorded Req release/state deletion. Deterministic injected cancellation/failure paths covered prepare/forward/readout/commit/discard/resume and remain distinct from externally posted AbortReq tests.
- No allocator/invariant relaxation, cache clearing, or capacity adjustment was used. Prior owner-level release evidence and logs are preserved in earlier E066 records under `/tmp`.

### INFERRED
- The Finish Handler repair addresses the observed ordinary Abort leak: ordinary finished Reqs must run `_handle_finish_state_updated_req()` to release KV ownership; matched post-fix V100 evidence passed where pre-fix B failed.

### UNRESOLVED
- Full externally posted Abort timing matrix and independent invariant-checker unit collection remain incomplete. The scoring closeout did not expand cancellation testing.

## Bounded conclusion
For Tesla V100, FP16 LFM3, page_size=1, non-overlap and Radix-disabled operation, the implementation now applies causal score alignment and rejects empty Probe input/results. A real same-Req SDK request returned three non-empty score lists and completed without detected transient-input leakage. Separate full-sequence Teacher Forcing comparisons passed on a deterministic ModelRunner sequence (max SequenceScore error 0.04637, selected final candidate logprob error 0.0), but the SDK-oriented oracle produced large deltas (2.17070/3.19927/3.39687) and exact prompt/token-span identity is not established. E066 remains **NOT ACCEPTED** until those discrepancies are resolved against exact inputs. No claims are made for other page sizes, overlap, Radix-enabled execution, models, or hardware.
