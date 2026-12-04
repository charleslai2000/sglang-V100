# E066 Results

## Verdict
**IN PROGRESS — not accepted.** CognitiveOutput-specific Append/Lexer execution is disconnected; independent CognitiveOperation protocol work remains. `micro_extend.py` is a transaction prototype, not an integrated engine. No Micro-Extend V100 forward or acceptance matrix has run.

## Host and runtime verified
- Baseline `91c41e0cce43ca6adc39c77dd2bccfbd3bca45d0`, branch `v100-harness`. Host `v100-svr1`; Tesla V100-SXM2-16GB was idle (0 MiB) at inspection.
- Recovered existing environment `/data/t011/venv/sglang/bin/python`: Python 3.12.3, Torch 2.9.1+cu128 (CUDA 12.8), Triton 3.5.1; SGLang imports from this working tree. No dependencies were installed or changed.
- Targeted tests rerun in that environment: `test_micro_extend.py` plus `test_operation_protocol.py` — **18 passed**, with the existing unknown `asyncio_mode` pytest config warning.

## Target configuration and concrete integration blocker
- Historical successful E066 startup log identifies this target: LFM3 (`Lfm3ForCausalLM`), c1, `page_size=1`, `swa_full_tokens_ratio=0.8`, `mem_fraction_static=0.65`, `max_running_requests=1`, context 8192, overlap disabled. The same startup reported Mamba cache 10,708 slots, Conv State 3.19 GB, SWA KV 148,515 tokens. Do not conflate this with E065's `page_size=256` run.
- LFM3 declares 5 sliding-attention and 13 short-conv layers, sliding window 256, `conv_L_cache=7`. Its hybrid backend obtains `mamba_cache_indices` by calling `req_to_token_pool.get_mamba_indices(forward_batch.req_pool_indices)`; it does not take a per-batch override. Thus allocating a temporary Req row alone cannot route the independently allocated Conv slot into the worker forward: the row-to-Mamba mapping must also be correctly established and then committed or cleaned up.
- For this target, `SWATokenToKVPoolAllocator.alloc_extend()` requires `page_size > 1`; its `alloc()` at page_size 1 allocates both full and SWA slots. A generic temporary allocation of a long candidate would consume/map SWA for the historical prefix rather than preserve the main request's effective 256-token window. Existing `alloc_extend_swa_tail()` is also page_size>1 only. A target-specific allocator transaction is therefore missing; the current helper cannot safely allocate target resources.
- `ScheduleBatch.prepare_for_extend()` goes through the regular stateful allocation/cache path, unsuitable for Discard. `ForwardBatch.init_new()` and model execution consume the normal ScheduleBatch fields; no supported transactional ForwardBatch or result promotion/recovery route exists.

## Code and verification state
- `micro_extend.py` contains cursor/mode/Commit-Discard primitives plus tentative private row/KV/Mamba reservation; `test_micro_extend.py` tests those local contracts. It is not connected to a request dispatcher, `ScheduleBatch`, standard `ForwardBatch` execution, logits/logprob extraction, Commit promotion, or Decode recovery.
- The reservation helper rejects page_size>1 shared partial tails and evicted SWA prefixes; that avoids some aliasing but does not solve the verified page_size=1 target's SWA window semantics or row-to-Conv mapping. Do not use it as a production path.
- No real EXTEND forward, Commit/Discard decode continuation, CandidateScore/SequenceScore parity, SWA/page boundary, cancellation/error cleanup, leak check, numerical parity, or latency measurement was run. No GPU performance claim is supported.
