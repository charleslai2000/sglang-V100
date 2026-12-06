# E066 Scheduler request lifecycle — status

## Verdict
**NOT ACCEPTED.** This round fixed the finished-output path so committed Append IDs are published once in order, and the SDK test now checks each Append sequence exactly once. However, the real SDK run still reports an output-token/Usage inconsistency (`response_token_ids` length 1000 versus `Usage.completion_tokens=132` with `max_tokens=128`). Exact scoring input capture also was not active for the successful run; the captured run is incomplete/invalid because it recorded different formal output suffix state than the SDK response reconstruction. No score-oracle equivalence is claimed. Strict resource and normal-completion closeout must be rerun after resolving the output/Usage accounting.

## Output/score targeted closeout — 2026-12-06

### Final targeted rerun after fixes

#### OBSERVED
- Same-RID capture and SDK response for `e066-controller-13a71b203efa47cd978daba898ca5d91` ran on Tesla V100-SXM2-16GB, LFM3 FP16, page_size=1, non-overlap, Radix disabled. Scheduler captured Probe/CandidateScore/SequenceScore formal IDs and operation spans. Captured candidate operation IDs were `[104,105]`; SequenceScore targets were `[4499,4500]` -> `[106,107]`.
- Append tokens remain present exactly once and in order in the SDK-returned IDs: `[101,102]` at `[2,3]`, `[110,111]` at `[10,11]`. Completion Usage is now exactly 128, and `finish_reason=length`; the server request itself respects `max_tokens=128`.
- Removed the secondary `appended_token_ids` publication path. Append Commit's `req.output_ids` is now the one formal output source. Scheduler length accounting includes committed Append tokens; Chat Serving caps Cognitive max output budget by the OpenAI max token request.
- A real same-RID Teacher Forcing run consumed captured `formal_token_ids` and operation spans; prompt reconstruction is no longer used as its input gate. The Oracle completed but did **not** match production scores: max absolute errors Probe=0.53239, CandidateScore=5.06148, SequenceScore=1.75360. These values are discrepancies, not equivalence evidence. The Oracle checks RID, operation IDs, forward IDs, candidate order, target positions, and result cardinality.
- The initial explanation that mutable tokenizer chunk aliases caused the 1000-ID mismatch was not sufficient: after snapshotting non-incremental chunk IDs, the response still contained 1150 IDs while Usage remained 128. Therefore that edit is not accepted as a root-cause fix and must not be used to claim output reconciliation. Sglext and `response_token_ids` agreed on the same 1150-ID list. The first duplicated/malformed publication boundary remains unresolved.
- Focused CPU suites passed: 13 tests (`test_cognitive_score_alignment.py`, `test_micro_extend.py`, `test_output_streamer_logprobs.py`). `py_compile` and `git diff --check` passed. Oracle process completed and exited; validation service was stopped and GPU returned to 0 MiB.

#### INFERRED
- CandidateScore's production path selects causal input-token logprob rows over the candidate operation span, while Probe selects final-position candidate conditional logprobs and SequenceScore selects causal rows at requested target positions. The Oracle encodes those as distinct scoring paths; observed numerical deltas mean at least one forward/logprob alignment or captured-context assumption still differs from the production path.
- The `response_token_ids`/Usage mismatch is not merely duplicate `appended_token_ids`: Append tokens are unique, but the returned SDK ID list is much longer than the terminal Scheduler/Usage count. Its first divergence must be isolated at Scheduler output snapshots, TokenizerManager response yields, or Chat Serving chunk collection before this output contract can be accepted.

#### UNRESOLVED
- Locate and correct the earliest point where response token IDs diverge from the same RID's formal `req.output_ids`; validate the entire sequence (order and multiplicity) against Scheduler final output and Usage, under both Append insertion and `max_tokens` enforcement.
- Resolve the real V100 Teacher Forcing discrepancies for all three scoring semantics against the captured same-RID IDs; do not use direct-runner comparisons from other contexts as a substitute.
- Run final normal completion followed by strict resource/Idle checks for the repaired build. The runs above verify the service exited and GPU memory returned to zero, but do not replace strict Scheduler owner-level Idle accounting.

### OBSERVED
- A targeted attempt to remove final `appended_token_ids` emission produced a real SDK response where all four Append IDs were absent. This disproves the assumption that these IDs were already in `req.output_ids`; the experiment was reverted. Baseline final Append emission is required to publish separately tracked committed IDs, and the latest SDK response contains `[101,102]` and `[110,111]` exactly once, in order. No output-streamer code change remains.
- SDK harness now checks `[101,102]` and `[110,111]` individually for exactly one occurrence and checks their order. Latest real V100 run completed (`finish_reason=length`), included each sequence once at positions 2 and 10, and did not include Probe/Score IDs in response text. `response_token_ids` contained 1000 IDs, while Usage reported 132 completion tokens for `max_tokens=128` (difference 868). The harness records this mismatch and fails the success validation; this is not a pass.
- Added opt-in scheduler-side JSONL score-input capture including RID, operation ID, exact origin/output/formal/cursor IDs, operation IDs, forward span/IDs, candidates, and score positions. Required-capture mode fails closed if records cannot be written. A real captured V100 SDK run (RID `e066-controller-7e70648d993a4848b701b599ca3a4534`) produced the three operation records: Probe forward `[1608,103]`, CandidateScore `[12091,104,105]`, SequenceScore `[4560,106,107]`; SequenceScore targets `[4499,4500]`. SDK response token IDs for that same RID do not reconstruct the captured exact origin IDs: a Teacher Forcing attempt stopped on exact-ID validation. Local tokenizer reconstruction has the same length (4491) but differs at token index 4462 (`67` vs captured `124902`). Therefore this is a genuine unresolved prompt identity discrepancy, not an oracle score result.
- Focused output-streamer test collection was attempted but blocked by missing `datasets` (`ModuleNotFoundError`); no dependency was installed. `py_compile` and `git diff --check` passed for modified source/harness at the time of verification.

### INFERRED
- TokenizerManager derives completion Usage from `len(state.output_ids)` (`tokenizer_manager.py` finalization); Chat Serving copies `content['output_ids']` into the SDK extension (`serving_chat.py`). The observed 132 vs 1000 divergence means the frontend accumulator/return path is inconsistent with the final tokenizer state; the exact mutation/copy point remains unidentified.
- The current exact-input score capture/oracle path needs one successful same-run capture whose `formal_token_ids`, candidate IDs, forward spans, and score positions validate against the SDK result; prior prompt-token-count-only oracle comparisons remain invalid evidence.

### UNRESOLVED
- Why `max_tokens=128` yielded `Usage.completion_tokens=132` while `response_token_ids` contained 1000 IDs; fix and reverify token output, stop behavior, and Usage.
- Complete same-RID exact-context Teacher Forcing comparison. The latest capture shares RID with SDK result, but origin token IDs differ from local tokenizer reconstruction at index 4462. Oracle correctly stops before comparing scores; exact chat-template/prompt identity remains unresolved.
- Re-run successful completion plus strict Idle resource checks after the output/accounting repair.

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
