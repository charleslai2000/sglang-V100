# E066-A — In-request deterministic token append

## Question
Can one OpenAI Chat Completions request on LFM3/V100 execute: deterministic CognitiveOutput prefix prefill → sampled Statement tokens → incremental Lexer boundary → deterministic same-request token append through EXTEND → further sampled decode?

## Experimental object
- Baseline: `91c41e0cce43ca6adc39c77dd2bccfbd3bca45d0`, branch `v100-harness`.
- GPU/model: Tesla V100-SXM2-16GB, `/var/tmp/lfm3` LFM3-1.7B, FP16, Triton attention and linear-attention.
- Input: unchanged `experiments/prompts/system-01.md`, `user-01.md`, FR-224 from `experiments/E065-operation-execution/operations.json`.
- c1 only. Overlap disabled, speculation absent, CUDA Graph disabled. No Probe.

## Procedure
1. Render the original chat prompt and deterministic CognitiveReasoning/Reasoning/FR-N2 Infon prefix with the serving assistant-prefix helper; initialize XGrammar over the exact prefix IDs before admitting the request.
2. Scheduler consumes only newly committed sampled IDs using a request-owned incremental Lexer.
3. When the first Infon Statement closes, append a fixed next Infon header into the same Req, advance the same matcher, and schedule a short EXTEND batch beginning at `kv_committed_len`.
4. Continue ordinary decode on that request. Compare all same-sequence logits against a single-pass prefill oracle using a dedicated controlled script. Capture the real request prompt/append/completion token IDs, then run a controlled in-process V100 oracle: full sequence in one prefill versus prefill-before-append plus resumed EXTEND with the same model weights, positions, and cache state; compare logits at the append boundary and subsequent sampled positions with a declared tolerance.

## Measurements
Record initial/append/sampled Token IDs; Lexer and boundary positions; per-forward token counts and latency; c1 output text/SDK behavior; Append-vs-normal-Prefill logit max/mean error and tolerance; errors and failed conditions.

## Acceptance
Accept only after a real V100 c1 request exhibits initial deterministic prefill, generated Statement, Lexer event, same-request deterministic EXTEND, resumed sampling, and an Append-vs-single-Prefill logits comparison within a declared tolerance, with raw SDK response text and no client subrequest.