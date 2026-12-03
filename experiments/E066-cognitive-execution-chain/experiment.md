# E066 Cognitive Execution Chain

## Question
Can one ordinary SGLang request execute one bounded CognitiveReasoning step on LFM3/V100: deterministic output prefix through prefill/extend, LLM-authored Statement, an incremental completion boundary, an in-request probe, and continued output without exposing probe tokens?

## Experimental object
- Baseline commit: `8067503b6c80e745b19c6685b40c23cf8e024982`.
- Model: `/var/tmp/lfm3` (LFM3-1.7B), V100-SXM2-16GB, FP16, Triton attention backend.
- Inputs: unchanged `experiments/prompts/system-01.md` and `experiments/prompts/user-01.md`; operation FR-224 from `experiments/E065-operation-execution/operations.json`.
- Scope: one request, one Operation, one Statement completion probe. No c32, no scheduler/throughput sweep, and no general ProbePolicy.

## Procedure
1. Build the CognitiveOutput grammar with the root type, Reasoning Element, and first Infon header fixed. Prefill/extend those IDs without sampling them and advance the same XGrammar matcher.
2. Sample Statement content normally; incrementally consume committed token IDs and detect a complete single-line or fenced-Markdown Statement.
3. At completion, suspend the same request and append a temporary probe question only to an isolated probe branch; acquire finite raw candidate logprobs.
4. Restore/retain main FULL KV, SWA, linear/conv state, grammar, and sampling state; compare no-probe and resumed logits at the next main-path position. Do not emit or commit probe tokens.
5. Continue deterministically with the next CognitiveOutput delimiter/header, then allow model-generated continuation. Verify final response with the ordinary OpenAI SDK and keep `message.content` raw CognitiveOutput.

## Measurements
Record sampled/append/probe token IDs separately; matcher state and parsed Statement boundary; KV/state snapshot identity and post-restore logits delta against no-probe control; recomputed historical tokens (must be zero); new extend/decode token counts; probe candidates/raw logprobs; and end-to-end phase latencies. Distinguish OBSERVED, INFERRED, and UNRESOLVED.

## Acceptance
Accept only if the real V100 c1 run completes all five steps on one request, probe output is absent from formal output, the main path state comparison is within a declared numeric tolerance, no historical context is recomputed, and ordinary OpenAI SDK behavior remains compatible. Report any failed condition without claiming acceptance.
