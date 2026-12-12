# E068 — E066 cognitive execution migrated to SGLang v1.0

## Scope

Port the accepted E066 request-local cognitive execution chain to the v1.0
runtime in `experiments/M01-v100-v100-compat/source` (branch
`e067-v1.0-v100-compat`) without touching the frozen v0.5 baseline.

Acceptance target: V100, LFM3 FP16, concurrency 1, `--page-size 1`,
non-overlap scheduling, radix cache disabled, speculation disabled, PP=1.

## What is reused from E066

* `RequestTokenCursor` / `ExtendSpan` / `MicroExtendTransaction` (Commit or
  Discard exactly once) and the three modes: Append, TransientProbe,
  SequenceScore.
* Request-level cognitive runtime (plan steps, phases, cancellation events,
  lifecycle records).
* OpenAI-compatible `cognitive_operation` request extension and
  `cognitive_operation_results` response field.
* The E066 SDK harness, score oracle and cancellation evidence.

## What is rebuilt on v1.0 native mechanisms

* Paused ownership: a new `ListKind.MICRO_EXTEND` request list, `move()` from
  `ListKind.DECODING`; no private request registries.
* Reservation: `KVStorage.acquire` (row + state) and the native
  `ScheduleBatch.prepare_for_extend`/`alloc_for_extend` tail allocation; the
  recurrent state is seeded with the native deferred COW
  (`ReqKvInfo.mamba_cow_src_index`) instead of a host copy.
* Forward: `ScheduleBatch.init_new` + `prepare_for_extend` +
  `ForwardBatch.init_new` through `tp_worker.forward_batch_generation`, with
  `is_prefill_only` for Probe/Score and normal sampling for Append.
* Abort: normal `AbortReq` handling first; the executor only discards its own
  temporary reservation, then `RequestRetirer` releases the request.
* Results: `BatchTokenIDOutput`/`BatchStrOutput` row field threaded to
  `meta_info`, exposed on the OpenAI choice and SSE chunk.

Not ported: v0.5 request ownership maps, `update_running_batch` gating and
output compensation.

## Evidence plan

1. Offline oracle for `RequestTokenCursor`/transaction guards.
2. Single-request service runs: Append then Decode, Probe/Score then Decode,
   pending cancel, double abort, injected failures.
3. Token/Usage identity against a native request; strict resource conservation
   (rows, state slots, token slots back to baseline after each scenario).
4. Measured Micro-Extend latency per operation.
5. Frozen Attention regression: ordinary decode path unchanged.

## Limits

`page_size=1` acceptance does not generalize to paged production configs;
paged transaction adaptation and batched scheduling are follow-up work.
