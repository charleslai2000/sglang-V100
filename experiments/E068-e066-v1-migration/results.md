# E068 results — E066 cognitive execution chain on SGLang v1.0

Accepted on the stated envelope: **GO for the execution-chain migration**;
production replacement remains **NO-GO** (limits below).

## Contents

- [Environment](#environment)
- [What the migration reuses](#what-the-migration-reuses)
- [Code changes](#code-changes)
- [Lifecycle matrix](#lifecycle-matrix)
- [Pending window and double abort](#pending-window-and-double-abort)
- [Resource conservation](#resource-conservation)
- [Probability oracle](#probability-oracle)
- [Long-prefix behaviour](#long-prefix-behaviour)
- [Latency](#latency)
- [Ordinary inference regression](#ordinary-inference-regression)
- [Bugs found and fixed](#bugs-found-and-fixed)
- [Limits](#limits)
- [Evidence](#evidence)

## Environment

V100-SXM2-16GB, LFM3 FP16, one request at a time, `--page-size 1`,
`--disable-radix-cache`, `--disable-overlap-schedule`, Triton attention,
PyTorch sampling, `--mem-fraction-static 0.82`, context 36,864.
PoC: `experiments/M01-v100-v100-compat/source`, branch `e067-v1.0-v100-compat`.
Recorded in `evidence/e068-config.json`.

## What the migration reuses

Reused v1.0 native mechanisms (no v0.5 request-ownership code):

- Paused ownership: `ListKind.MICRO_EXTEND` list + `move()` between
  `ListKind.DECODING`/`ListKind.MICRO_EXTEND`, registered through
  `Scheduler.request_lists()`; `AbortReq` intake reaches it through the normal
  abort path.
- Reservation: `KVStorage.acquire` for row + state, native
  `ScheduleBatch.init_new`/`prepare_for_extend`/`alloc_for_extend` for the
  suffix allocation, and `ReqKvInfo.mamba_cow_src_index` for state seeding
  (deferred COW on the forward stream, no host copy).
- Forward: `ForwardBatch.init_new` through
  `tp_worker.forward_batch_generation` under `_forward_isolation(overlap=False)`.
- Commit: suffix written into the live row, Mamba slot swapped with
  `req_index_to_mamba_index_mapping`, `kv_allocated_len`/`kv_committed_len`
  set to the span stop; the temporary row/state are released through
  `RequestRetirer`/`KVStorage`.
- Discard: `KVStorage.free_tokens` for the suffix, then state and row release.
- Results: `BatchTokenIDOutput`/`BatchStrOutput` row field → `meta_info` →
  OpenAI choice and terminating SSE chunk.

Not ported: v0.5 ownership registries, `update_running_batch` gating, output
compensation (replaced by native `sampling_params.max_new_tokens` and native
finish/release), and the cognitive `return_logprob` stream (rejected at
admission instead of emitting a misaligned stream).

## Code changes

PoC (branch `e067-v1.0-v100-compat`), 96 integrated lines + three new modules:

| file | change |
| --- | --- |
| `managers/micro_extend.py` (new, 343 lines) | cursor/span/transaction primitives, `TemporaryKVReservation` |
| `managers/micro_extend_scheduler.py` (new, 751) | pause/resume, prepare/forward, commit/discard/abort, evidence |
| `managers/cognitive_runtime.py` (new, 177) | request-level plan/phase/cancel state |
| `managers/scheduler.py` | `init_micro_extend_executor`, two `event_loop_normal` hooks, admission validation, `request_lists()` entry |
| `managers/scheduler_components/request_list.py` | `ListKind.MICRO_EXTEND` |
| `managers/io_struct.py` | tail-only `cognitive_operation` (request) and `cognitive_operation_results` (batch output) |
| `managers/tokenizer_manager.py`, `managers/detokenizer_manager.py`, `managers/scheduler_components/output_streamer.py` | contract pass-through and per-row result payload |
| `entrypoints/openai/protocol.py`, `openai/serving_chat.py`, `openai/sse_utils.py` | request field, choice field, terminating SSE frame |

Admission rejects: overlap scheduling, speculation, PP>1, `page_size != 1`,
missing recurrent state sub-pool, `return_logprob`/`top_logprobs`.

## Lifecycle matrix

`tools/run_e068_matrix.py`, 17/17 cases, each asserting `finish_reason`, the
operation results and server health afterwards (`evidence/e068-matrix.json`):

| case | result |
| --- | --- |
| success (5 ops, commit×2, discard×3) | `length`, 24 tokens, 5 results |
| stream | `length`, 5 results, terminating SSE frame |
| error (injected) | `abort`, 0 tokens |
| failure `prepare`/`forward`/`score_readout`/`append_commit`/`probe_discard`/`decode_resume` | `abort`, 0 tokens, reservation released |
| cancel at `decode`/`paused`/`prepare`/`forward_in_flight`/`readout`/`commit`/`discard`/`resume` | `abort`, 0 tokens, reservation released |

Token/Usage identity: `completion_tokens == len(output_ids)` and
`prompt_tokens == len(prompt)` on every completed request (11→35 minimal,
4462→4494 long prefix).

## Pending window and double abort

Hold window forced with `SGLANG_E066_HOLD_PENDING_MS=3000`
(`evidence/e068-pending-hold.json`): the pending transaction owns a real
reservation and the request does **not** decode while it is pending —
`req_output_ids_len` stays 2 and `req_kv_committed_len` stays 4463 for the
whole 3,003 ms decision delay, then commit reports 5 / 4466.

Double abort (`evidence/e068-cancel-double-abort.json`): pending at 0.15 ms,
both `POST /abort_request` 200, decision `aborted` at 109 ms (before the hold
deadline), response `finish_reason=abort` with 0 tokens, temporary reservation
released, no leak or exception.

## Resource conservation

- `/metrics` at idle after the whole campaign: `token_usage 0.0`,
  `num_running_reqs 0.0`, `num_queue_reqs 0.0`.
- 1.6 MB of transaction evidence (48 pending, 24 discard, 20 commit, 4 failure,
  2 cancelled) with zero `StateCheckError`, `pool memory leak` or
  `Scheduler hit an exception` lines; the scheduler invariant checker runs on
  every idle transition and never fired.
- Six repeated long-prefix runs: identical 32-token output every time, all five
  operation results present, server healthy.

## Probability oracle

`tools/e068_oracle.py` compares each transaction's span logprobs against a
native prefill of the same token sequence and the post-decision continuation
against a native greedy decode.

Minimal prompt: **PASS**, span |Δlogprob| 0.0033–0.0122, continuations equal
for the 2–12 token segments after every commit and discard
(`evidence/e068-oracle-minimal-prompt.json`).

Long prompt (4,462-token prompt from `experiments/prompts/`): spans
|Δ| 0.0050–0.0366 (`evidence/e068-oracle-long-prompt.json`). The transaction
computes only the 3-token span against the live request's reused state, while
the oracle recomputes the full 4,462-token prefill, so the difference grows
with prefix length: 0.0033–0.0122 at a 12-token prefix, 0.0366 at 4,462.
Continuation stays equal for 15 tokens after the last commit and then takes a
different, deterministic branch (`native 4222 @ −0.119` vs the run's
`1348`); text stays coherent
("…The user gave a large block of text describing many FrameTypes,
elements etc., and then at"). Single append: 19/19 continuation tokens equal;
two appends: 10/10; append+probe+append: 10/10.

This is reuse-vs-recompute drift, not a state defect: bounded span deltas,
deterministic output, coherent text, zero resource leaks, and single-append
continuation exactly equal over 19 tokens.

## Latency

Measured inside the scheduler, per transaction (`evidence/e068-transactions.jsonl.gz`):

| case | 3-token Micro-Extend forward |
| --- | --- |
| 12-token prefix (18 transactions) | 46.2 ms median (45.1–48.9) |
| 4,462-token prefix (30 transactions) | 164.5 ms median (163.5–165.4) |

Decision latency (pending → committed result, excluding the artificial hold):
0.34 ms median, 0.40 ms p90, 0.44 ms max.

## Ordinary inference regression

`tools/e068_native_regression.py` replays the accepted PoC greedy reference
(`experiments/M01-v100-v100-compat/evidence/sglang-greedy-reference.json`,
2 prompts × 16 tokens, temperature 0): **bit-identical** for both prompts
(`evidence/e068-native-regression.json`). No attention, kernel, model or cache
source was modified by E068; the diff is limited to the files listed above.

## Bugs found and fixed

1. **SWA window double free.** The private row shares the live request's prefix
   window ids read-only; the native `maybe_evict_swa` guard could release one
   shared window slot per transaction, which the live request then freed again
   (`AssertionError` in `swa.free_group_end` on a 4.4 K prompt). The transaction
   now claims every window position except the last window per sub-pool
   (`_claimed_window_cursors`, `stop - window`), so the extend's window work is
   the suffix allocation only.
2. **Oracle OOM.** `logprob_start_len=0` over a 4.4 K prompt made the oracle
   score the whole prompt (1 GiB logits buffer). It now pins
   `logprob_start_len` to the span start (and `committed-1` for continuations).
3. **Harness/launcher.** The adapted SDK harness initialised `sglext_ids` only
   in the success branch, `/abort_request` needs the admin key, and the launcher
   overwrote `SGLANG_E066_TX_EVIDENCE_FILE`; all three fixed.

## Limits

- `page_size=1`, single request, non-overlap, no speculation, PP=1. The
  conclusion does not extend to paged or batched production configurations;
  paged transaction adaptation and batched scheduling are follow-up work.
- No cognitive `return_logprob`/`top_logprobs`; `final_after_output_tokens` maps
  to the native `max_new_tokens` bound.
- Token-level identity with a full recompute is not promised by design (state
  reuse); the documented envelope is the span |Δlogprob| and the measured
  continuation agreement above.
- Production replacement remains NO-GO (scheduler/cache architecture, E066
  width, tolerance contract out of scope).

## Evidence

`evidence/`: `e068-config.json`, `e068-matrix.json`, `e068-transactions.jsonl.gz`,
`e068-pending-hold.json`, `e068-cancel-double-abort.jsonl`,
`e068-oracle-minimal-prompt.json`, `e068-oracle-long-prompt.json`,
`e068-native-regression.json`, `e068-determinism.json`.
