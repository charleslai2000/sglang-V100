# E068 final white-box check (pre-registered)

## Question

On the frozen `f2ec9bb243` execution chain, does Micro-Extend preserve native cumulative sampling/penalty state across pause/resume and commit deterministic append tokens before sampling the next token? Do Probe/Score candidate and sequence scores read logits before sampling penalties?

## Fixed scope and conditions

V100, LFM3 FP16, c1, page_size=1, non-overlap, Radix disabled, speculation disabled, PP=1, deterministic input, `repetition_penalty=1.1`. No lifecycle-matrix rerun, cache redesign, random sampling, paging, or concurrency work.

## Procedure

1. Inspect native `SamplingBatchInfo` / `BatchedPenalizerOrchestrator` lifecycle and `forward_batch_generation(is_verify=True)` semantics.
2. Preserve the request's formal consumed-token history when rebuilding resume sampling state, using native penalizer accumulation/filter/merge APIs. Append uses an is-verify forward; only after Commit, add the pending and deterministic input tokens to formal penalty history and sample the final-position logits using that state. Discard does not change formal history and resumes with the pending token still unconsumed.
3. Capture and compare the complete native repetition-penalty state at decode pause and after resume; on append, compare the resulting state against the exact formal token history, not merely greedy output. Use a fixed deterministic sequence containing repeated token IDs so the test distinguishes history loss.
4. Route Probe/Score through native `forward_batch_generation(is_verify=True)` and verify candidate/sequence values against the predeclared raw-logit path (native input-logprob pipeline / full-vocabulary teacher forcing with fixed 256-token chunks). Preserve the prior `0.0201931` penalty-control observation and its strict-threshold failure; do not widen tolerance or choose an oracle after seeing results.
5. Run only focused service regression and resource-conservation checks for these two changes; record all outcomes, including failures.

## Measurements

- Exact equality of full repetition-penalty accumulator rows before pause and after resume; after append, equality against a replay of the formal consumed-token sequence, including repeated token IDs.
- SDK Probe/CandidateScore/SequenceScore values, raw-logit reference deltas, and the unchanged penalty-control result.
- Focused service result, idle token/running/queue metrics, GPU/process cleanup.

No broader architectural acceptance is implied.
