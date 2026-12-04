# E066 — Unified Micro-Extend Engine

## Question
Can one resident c1 LFM3 request run a planned multi-token EXTEND against private transactional KV/Conv resources and either commit all generated state or discard it without mutating request-visible output, sampling state, shared cache ownership, or decode correctness?

## Experimental object
- Baseline: `91c41e0cce43ca6adc39c77dd2bccfbd3bca45d0`, branch `v100-harness`.
- GPU/model: Tesla V100-SXM2-16GB, `/var/tmp/lfm3`, FP16, Triton attention/linear-attention.
- c1 only; speculation algorithm NONE, overlap and CUDA Graph disabled.
- Stable deterministic token IDs captured from the prompt plus explicit append/probe/scoring sequences; no CognitiveOutput, Lexer, or XGrammar.

## Procedure
1. Trace EAGLE/Ngram resource planning, `KVLocPlan`, verify `ForwardBatch` construction, Mamba intermediate-state handling, and post-forward commit/release.
2. Implement one request-local Micro-Extend transaction. It must reserve FULL/SWA slots without cache eviction, Radix insertion, or writes into a shared partial tail page; preserve the main-path SWA window; COW Conv/Mamba state; and prepare a standard EXTEND forward over only uncached tokens (including the pending sampled token when required).
3. Share execution/readout across Append, TransientProbe, and SequenceScore. Commit promotes all temporary resources and request cursors; Discard frees them and leaves formal output/sampling/cache state unchanged. Temporary writes must never enter Radix Cache.
4. Run deterministic V100 sequences across page and SWA boundaries. Compare candidate and sequence scores against direct unbranched EXTEND/PREFILL, then resume decode after both Commit and Discard.
5. Repeat commit/discard and cancellation/error paths; snapshot FULL/SWA allocator, ReqPool, Mamba/Conv slots, request lengths, output IDs, and logits. Record increment tokens and forward latency.

## Acceptance
Accept only when all six user criteria pass on the real V100 c1 production execution path, including numerical/logprob tolerances, boundary cases, repeated lifecycle recovery, cancellation/error cleanup, and post-transaction Decode parity. No batch scheduling or CUDA Graph work in this phase.
