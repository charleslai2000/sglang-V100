# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""Scheduler-owned Micro-Extend operations at a synchronous Decode boundary."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import torch

from sglang.srt.managers.io_struct import MicroExtendReqOutput
from sglang.srt.mem_cache.common import ComponentType
from sglang.srt.managers.micro_extend import (
    MicroExtendMode,
    MicroExtendTransaction,
    RequestTokenCursor,
    allocate_temporary_kv_reservation,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


@dataclass
class PendingCognitiveTransaction:
    req: object
    step: object
    operation: dict
    tx: MicroExtendTransaction
    reservation: object
    result: object
    span: object
    prefix: int
    created_at: float
    forward_completed_at: float
    decision_not_before: float = 0.0


@dataclass
class MicroExtendResult:
    mode: str
    next_token_id: Optional[int] = None
    token_logprobs: Optional[list[float]] = None
    score_positions: Optional[list[int]] = None


def sequence_score_rows(prefix: int, span_stop: int, score_positions):
    """Map absolute target-token positions to causal input-logprob rows."""
    rows = []
    for position in score_positions:
        if not prefix < position < span_stop:
            raise ValueError(f"score position {position} is not a scored target in the uncached span")
        rows.append(position - prefix - 1)
    return rows


class SchedulerMicroExtendExecutor:
    """Serialize same-request operations with normal scheduler Decode work."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self._pending: dict[str, list] = {}
        self._live_reqs: dict[str, object] = {}
        self._batch_reqs: dict[str, object] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self.pending_cognitive: dict[str, PendingCognitiveTransaction] = {}
        self._lock = threading.RLock()

    def submit(self, request):
        if self.scheduler.enable_overlap:
            return [(
                MicroExtendReqOutput(
                    rid=request.rid,
                    operation_id=request.operation_id,
                    success=False,
                    message="Micro-Extend requires non-overlap scheduling",
                ),
                request,
            )]
        # Never execute a second model forward from ingest_requests(): the
        # previous batch may still be in flight or awaiting result processing.
        # Defer every operation to after_batch_result, which owns the safe
        # synchronous request boundary and serializes normal Decode with this
        # request's temporary forward.
        with self._lock:
            self._pending.setdefault(request.rid, []).append(request)
        return []

    def cache_batch_result_reqs(self, batch):
        with self._lock:
            self._batch_reqs.update((req.rid, req) for req in batch.reqs)

    def _synchronize_batch_after_append(self, req) -> None:
        """Make the next non-overlap Decode start at the committed KV boundary."""
        target_len = int(req.kv.kv_committed_len)
        batches = []
        seen = set()
        for batch in (self.scheduler.running_batch, self.scheduler.last_batch):
            if batch is None or id(batch) in seen or not batch.spec_algorithm.is_none():
                continue
            seen.add(id(batch))
            try:
                index = next(i for i, item in enumerate(batch.reqs) if item.rid == req.rid)
            except StopIteration:
                continue
            if batch.seq_lens is None or batch.seq_lens_cpu is None:
                raise RuntimeError("Append Commit found a batch without concrete sequence lengths")
            current = int(batch.seq_lens_cpu[index].item())
            if current > target_len:
                raise RuntimeError(
                    f"Append Commit cannot move batch length backwards: batch={current}, KV={target_len}"
                )
            seq_lens = batch.seq_lens.clone()
            seq_lens[index] = target_len
            batch.seq_lens = seq_lens
            seq_lens_cpu = batch.seq_lens_cpu.clone()
            seq_lens_cpu[index] = target_len
            batch.seq_lens_cpu = seq_lens_cpu
            if batch.orig_seq_lens is not None:
                orig_seq_lens = batch.orig_seq_lens.clone()
                orig_seq_lens[index] = target_len
                batch.orig_seq_lens = orig_seq_lens
            batch.seq_lens_sum = int(seq_lens_cpu.sum().item())
            batches.append(
                {
                    "forward_mode": batch.forward_mode.name,
                    "index": index,
                    "old_seq_len": current,
                    "new_seq_len": target_len,
                }
            )
        if not batches:
            raise RuntimeError("Append Commit did not find the owning live ScheduleBatch")
        if any(item["new_seq_len"] != target_len for item in batches):
            raise RuntimeError("Append Commit failed to synchronize owning batch sequence length")
        path = os.environ.get("SGLANG_E066_BATCH_STATE_FILE")
        if path:
            with open(path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "rid": req.rid,
                            "stage": "append_batch_sync",
                            "target_len": target_len,
                            "batches": batches,
                        }
                    )
                    + "\n"
                )
                f.flush()

    def capture_batch_state(self, req, stage, *, transaction=None, forward_batch=None):
        """Opt-in E066 evidence for Req/batch/forward cursor alignment."""
        path = os.environ.get("SGLANG_E066_BATCH_STATE_FILE")
        if not path or getattr(req, "cognitive_runtime", None) is None:
            return

        def values(tensor):
            return None if tensor is None else tensor.detach().cpu().tolist()

        batches = []
        seen = set()
        for name, batch in (
            ("running", self.scheduler.running_batch),
            ("last", self.scheduler.last_batch),
            ("current", self.scheduler.cur_batch_for_debug),
        ):
            if batch is None or id(batch) in seen:
                continue
            seen.add(id(batch))
            try:
                index = next(i for i, item in enumerate(batch.reqs) if item.rid == req.rid)
            except StopIteration:
                continue
            batches.append({
                "name": name,
                "forward_mode": getattr(batch.forward_mode, "name", str(batch.forward_mode)),
                "req_pool_indices": values(batch.req_pool_indices),
                "seq_lens": values(batch.seq_lens),
                "seq_lens_cpu": values(batch.seq_lens_cpu),
                "orig_seq_lens": values(batch.orig_seq_lens),
                "input_ids": values(batch.input_ids),
                "out_cache_loc": values(batch.out_cache_loc),
                "req_index": index,
            })
        row = req.kv.req_pool_idx
        prefix = int(req.kv.kv_committed_len)
        record = {
            "rid": req.rid,
            "stage": stage,
            "req": {
                "origin_len": len(req.origin_input_ids),
                "output_len": len(req.output_ids),
                "seqlen": req.seqlen,
                "kv_committed_len": prefix,
                "kv_allocated_len": int(req.kv.kv_allocated_len),
                "already_computed": int(req.already_computed),
                "extend_end": int(req.extend_end),
                "req_pool_idx": row,
            },
            "transaction": None if transaction is None else {
                "prefix": int(transaction.prefix),
                "span": {
                    "start": int(transaction.span.start),
                    "stop": int(transaction.span.stop),
                },
                "operation_ids": list(transaction.operation.get("token_ids", ())),
                "forward_token_ids": list(transaction.tx.forward_token_ids),
                "sampled_token_id": (
                    None if transaction.result.next_token_ids is None
                    else int(transaction.result.next_token_ids[0].item())
                ),
                "temporary_req_pool_idx": transaction.reservation.req_pool_index,
                "allocated_kv_indices": values(transaction.reservation.allocated_indices),
            },
            "forward": None if forward_batch is None else {
                "input_ids": values(forward_batch.input_ids),
                "positions": values(forward_batch.positions),
                "seq_lens": values(forward_batch.seq_lens),
                "orig_seq_lens": values(forward_batch.orig_seq_lens),
                "req_pool_indices": values(forward_batch.req_pool_indices),
                "out_cache_loc": values(forward_batch.out_cache_loc),
                "extend_prefix_lens": values(forward_batch.extend_prefix_lens),
                "extend_seq_lens": values(forward_batch.extend_seq_lens),
            },
            "live_row_kv_at_committed": (
                None if row is None or prefix >= self.scheduler.req_to_token_pool.req_to_token.shape[1]
                else int(self.scheduler.req_to_token_pool.req_to_token[row, prefix].item())
            ),
            "batches": batches,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()

    def after_batch_result(self, batch):
        responses = []
        with self._lock:
            for req in batch.reqs:
                self._batch_reqs.pop(req.rid, None)
                if not req.finished() and not req.is_retracted and req.kv.req_pool_idx is not None:
                    self._live_reqs[req.rid] = req
                else:
                    self._live_reqs.pop(req.rid, None)
                requests = self._pending.pop(req.rid, [])
                for request in requests:
                    if req.finished() or req.kv.req_pool_idx is None:
                        responses.append((
                            MicroExtendReqOutput(
                                rid=request.rid,
                                operation_id=request.operation_id,
                                success=False,
                                message=(
                                    "request is not live at Decode boundary: "
                                    f"finished={req.finished()} retracted={req.is_retracted} "
                                    f"req_pool_idx={req.kv.req_pool_idx} "
                                    f"committed_len={req.kv.kv_committed_len} "
                                    f"output_len={len(req.output_ids)} "
                                    f"finish_reason={req.finished_reason!r}"
                                ),
                            ),
                            request,
                        ))
                    else:
                        responses.extend(self._run_one(req, request))
        return responses

    def run_pending(self):
        return []

    def _capture_transaction_evidence(self, transaction, decision: str) -> None:
        path = os.environ.get("SGLANG_E066_TX_EVIDENCE_FILE")
        if not path:
            return
        req = transaction.req
        now = time.monotonic()
        record = {
            "rid": req.rid,
            "operation_id": transaction.step.operation_id,
            "mode": transaction.operation.get("mode"),
            "decision": decision,
            "forward_tokens": int(transaction.span.length),
            "forward_latency_ms": max(
                0.0,
                (transaction.forward_completed_at - transaction.created_at) * 1000.0,
            ),
            "decision_latency_ms": max(
                0.0, (now - transaction.forward_completed_at) * 1000.0
            ),
            "forward_span": [int(transaction.span.start), int(transaction.span.stop)],
            "req_kv_committed_len": int(req.kv.kv_committed_len),
            "req_output_ids_len": len(req.output_ids),
            "pending_token_id": (
                int(req.output_ids[-1]) if req.output_ids else None
            ),
            "swa_evicted_seqlen": int(
                req.kv.get_evicted_seqlen(ComponentType.SWA)
            ),
            "sliding_window_size": int(self.scheduler.sliding_window_size),
            "temporary_reservation_owned": bool(
                transaction.reservation is not None
                and transaction.reservation.owns_temporary_resources
            ),
            "input_token_ids": [int(token) for token in req.origin_input_ids]
            + [int(token) for token in req.output_ids],
            "append_token_ids": [
                int(token) for token in transaction.operation.get("token_ids", ())
            ],
            "pending_token_id": int(req.output_ids[-1]) if req.output_ids else None,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()

    def discard_pending_cognitive(
        self, transaction: PendingCognitiveTransaction, *, remove_pending: bool = True
    ) -> None:
        self._capture_transaction_evidence(transaction, "discard")
        req = transaction.req
        if transaction.reservation is not None:
            transaction.reservation.release()
        if transaction.tx.state.name == "OPEN":
            transaction.tx.discard()
        if remove_pending:
            self.pending_cognitive.pop(req.rid, None)
        req.cognitive_runtime.pending_operation = None
        req.cognitive_runtime.safe_point_at = time.monotonic()
        req.cognitive_runtime.record(req, "micro_extend_cancel_discarded")
        req.cognitive_runtime.record(req, f"micro_extend_resource_release:{time.monotonic():.9f}")

    def resolve_pending_cognitive(self):
        pending = list(self.pending_cognitive.values())
        responses = []
        for transaction in pending:
            req = transaction.req
            runtime = req.cognitive_runtime
            if runtime.cancel_requested.is_set() or req.to_finish is not None:
                runtime.safe_point_at = time.monotonic()
                runtime.record(req, "micro_extend_safe_point")
                self.discard_pending_cognitive(transaction, remove_pending=False)
                if req.to_finish is None:
                    from sglang.srt.managers.schedule_batch import FINISH_ABORT

                    req.to_finish = FINISH_ABORT(runtime.cancel_reason or "request cancelled")
                req.update_finish_state(0)
                self.scheduler.finish_pending_cognitive_abort(req, transaction)
                self.pending_cognitive.pop(req.rid, None)
                continue
            if time.monotonic() < transaction.decision_not_before:
                continue
            runtime.safe_point_at = time.monotonic()
            runtime.record(req, "micro_extend_safe_point")
            try:
                result = self._commit_pending_cognitive(transaction)
                if runtime.cancel_requested.is_set():
                    self.discard_pending_cognitive(transaction, remove_pending=False)
                    if req.to_finish is None:
                        from sglang.srt.managers.schedule_batch import FINISH_ABORT

                        req.to_finish = FINISH_ABORT(runtime.cancel_reason or "request cancelled")
                    req.update_finish_state(0)
                    runtime.record(req, f"micro_extend_resource_release:{time.monotonic():.9f}")
                    self.scheduler.finish_pending_cognitive_abort(req, transaction)
                    self.pending_cognitive.pop(req.rid, None)
                    continue
            except BaseException as exc:
                if transaction.reservation is not None:
                    transaction.reservation.release()
                self.discard_pending_cognitive(transaction, remove_pending=False)
                req.set_finish_with_abort(
                    f"Cognitive runtime operation {transaction.step.operation_id} failed: {exc}",
                    status_code=500,
                    err_type="InternalServerError",
                )
                req.update_finish_state(0)
                self.scheduler.batch_result_processor.finish_pending_cognitive_abort(req)
                self.pending_cognitive.pop(req.rid, None)
                continue
            self.pending_cognitive.pop(req.rid, None)
            runtime.pending_operation = None
            runtime.phase = runtime.phase.__class__.DECODE
            runtime.record(req, f"cognitive_resume_ready:{transaction.step.operation_id}")
            runtime.record(req, f"micro_extend_resource_release:{time.monotonic():.9f}")
            runtime.record(req, f"micro_extend_safe_point_complete:{time.monotonic():.9f}")
            self.scheduler.output_streamer.stream_output([req], req.return_logprob)
            responses.extend(result)
        return responses

    def run_cognitive_steps(self, req, steps):
        """Run due test-plan operations while the Scheduler owns a live Decode Req."""
        runtime = getattr(req, "cognitive_runtime", None)
        if runtime is None:
            return []
        results = []
        for step in steps:
            if req.finished() or req.kv.req_pool_idx is None:
                raise RuntimeError("Cognitive operation reached a non-resident request")
            runtime.phase = runtime.phase.__class__.PAUSED_FOR_MICRO_EXTEND
            runtime.record(req, f"pause_decode:{step.operation_id}")
            if step.cancel_at in {"paused", "prepare"}:
                runtime.request_cancel(f"injected cancellation at {step.cancel_at}")
            if step.cancel_at == "decode":
                runtime.request_cancel("injected cancellation at decode")
            runtime.phase = runtime.phase.__class__.MICRO_EXTEND_RUNNING
            cancel_event = threading.Event()
            self._cancel_events[req.rid] = cancel_event
            prefix = int(req.kv.kv_committed_len)
            pending_count = len(req.origin_input_ids) + len(req.output_ids) - prefix
            # Plan positions index target tokens in the explicit extension;
            # the pending sampled token is already present in req.output_ids.
            score_positions = tuple(
                prefix + pending_count + position for position in step.score_positions
            )
            operation = {
                "cancel_after_ms": step.cancel_after_ms,
                "failure_point": step.failure_point,
                "mode": (
                    MicroExtendMode.SEQUENCE_SCORE.value
                    if step.score_kind == "candidate"
                    else step.mode
                ),
                "token_ids": step.token_ids,
                "score_positions": score_positions,
                "candidate_token_ids": step.candidate_token_ids,
                "operation_id": step.operation_id,
            }
            try:
                runtime.raise_if_cancelled()
                if step.cancel_at == "decode":
                    runtime.request_cancel("injected cancellation at decode")
                    runtime.raise_if_cancelled()
                if getattr(step, "inject_error", False):
                    raise RuntimeError("injected cognitive runtime operation failure")
                if step.failure_point in {
                    "prepare", "forward", "score_readout", "append_commit", "probe_discard"
                }:
                    operation["failure_point"] = step.failure_point
                else:
                    operation["failure_point"] = None
                operation["cancel_at"] = step.cancel_at
                prepared = self.execute(
                    req, operation, internal=True, defer_decision=True
                )
                transaction = PendingCognitiveTransaction(
                    req=req,
                    step=step,
                    operation=operation,
                    tx=prepared["tx"],
                    reservation=prepared["reservation"],
                    result=prepared["result"],
                    span=prepared["span"],
                    prefix=prepared["prefix"],
                    created_at=prepared["created_at"],
                    forward_completed_at=prepared["forward_completed_at"],
                )
                self.pending_cognitive[req.rid] = transaction
                pending_evidence = os.environ.get("SGLANG_E066_TX_EVIDENCE_FILE")
                if pending_evidence:
                    with open(pending_evidence, "a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "rid": req.rid,
                            "operation_id": step.operation_id,
                            "mode": operation["mode"],
                            "decision": "pending",
                            "forward_tokens": int(transaction.span.length),
                            "forward_latency_ms": max(
                                0.0,
                                (transaction.forward_completed_at - transaction.created_at) * 1000.0,
                            ),
                            "forward_span": [int(transaction.span.start), int(transaction.span.stop)],
                            "req_kv_committed_len": int(req.kv.kv_committed_len),
                            "output_ids_len": len(req.output_ids),
                            "pending_token_id": int(req.output_ids[-1]) if req.output_ids else None,
                            "temporary_reservation_owned": bool(
                                transaction.reservation is not None
                                and transaction.reservation.owns_temporary_resources
                            ),
                        }) + "\n")
                        f.flush()
                hold_ms = int(os.environ.get("SGLANG_E066_HOLD_PENDING_MS", "0"))
                transaction.decision_not_before = time.monotonic() + hold_ms / 1000.0
                runtime.pending_operation = step.operation_id
                runtime.phase = runtime.phase.__class__.PAUSED_FOR_MICRO_EXTEND
                runtime.record(req, f"micro_extend_forward_complete:{step.operation_id}")
                return results
            except BaseException as exc:
                if runtime.cancel_requested.is_set():
                    req.set_finish_with_abort(runtime.cancel_reason or "request cancelled")
                else:
                    req.set_finish_with_abort(
                        f"Cognitive runtime operation {step.operation_id} failed: {exc}",
                        status_code=500,
                        err_type="InternalServerError",
                    )
                runtime.phase = runtime.phase.__class__.FINALIZING
                runtime.record(req, f"operation_error:{step.operation_id}")
                break
        return results

    def cancel(self, rid: str, operation_id: Optional[str] = None):
        responses = []
        with self._lock:
            cancel_event = self._cancel_events.setdefault(rid, threading.Event())
            cancel_event.set()
            pending = self.pending_cognitive.get(rid)
            if pending is not None:
                pending.req.cognitive_runtime.request_cancel("request cancelled")
                if pending.req.to_finish is None:
                    from sglang.srt.managers.schedule_batch import FINISH_ABORT
                    pending.req.to_finish = FINISH_ABORT("request cancelled")
            for frame_info in __import__("sys")._current_frames().values():
                frame = frame_info
                while frame is not None:
                    scheduler = frame.f_locals.get("self")
                    if scheduler is self.scheduler:
                        for name in ("batch", "tmp_batch"):
                            batch = frame.f_locals.get(name)
                            if batch is not None:
                                for req in batch.reqs:
                                    if req.rid == rid and getattr(req, "cognitive_runtime", None):
                                        req.cognitive_runtime.request_cancel("request cancelled")
                                        if req.to_finish is None:
                                            from sglang.srt.managers.schedule_batch import FINISH_ABORT
                                            req.to_finish = FINISH_ABORT("request cancelled")
                    frame = frame.f_back
            requests = self._pending.get(rid, [])
            retained = []
            for request in requests:
                if operation_id is None or request.operation_id == operation_id:
                    responses.append((
                        MicroExtendReqOutput(
                            rid=rid,
                            operation_id=request.operation_id,
                            success=False,
                            message="operation cancelled",
                        ),
                        request,
                    ))
                else:
                    retained.append(request)
            if retained:
                self._pending[rid] = retained
            else:
                self._pending.pop(rid, None)
        return responses

    def _run_one(self, req, request):
        try:
            result = self.execute(
                req,
                {
                    "mode": request.mode,
                    "token_ids": request.token_ids or (),
                    "score_positions": request.score_positions or (),
                    "candidate_token_ids": request.candidate_token_ids or (),
                },
            )
            response = MicroExtendReqOutput(
                rid=request.rid,
                operation_id=request.operation_id,
                success=True,
                result={
                    "mode": result.mode,
                    "next_token_id": result.next_token_id,
                    "token_logprobs": result.token_logprobs,
                    "score_positions": result.score_positions,
                },
            )
        except BaseException:
            import traceback

            response = MicroExtendReqOutput(
                rid=request.rid,
                operation_id=request.operation_id,
                success=False,
                message=traceback.format_exc(),
            )
        return [(response, request)]

    def _find_live_req(self, rid: str):
        scheduler = self.scheduler
        batches = (
            getattr(scheduler, "running_batch", None),
            getattr(scheduler, "last_batch", None),
            getattr(scheduler, "cur_batch_for_debug", None),
        )
        for req in getattr(scheduler, "waiting_queue", ()):
            if req.rid == rid and not req.finished():
                return req
        req = self._batch_reqs.get(rid)
        if req is not None and not req.finished():
            return req
        # The synchronous non-overlap loop may not publish a batch into
        # running_batch/last_batch until its result processing has completed.
        # During that interval, the resident request is owned by the current
        # batch in the scheduler stack frame.
        for frame_info in __import__("sys")._current_frames().values():
            frame = frame_info
            while frame is not None:
                if frame.f_locals.get("self") is scheduler:
                    for name in ("batch", "tmp_batch"):
                        batch = frame.f_locals.get(name)
                        if batch is not None:
                            for req in batch.reqs:
                                if req.rid == rid and not req.finished():
                                    return req
                frame = frame.f_back
        for batch in batches:
            if batch is None:
                continue
            for req in batch.reqs:
                if req.rid == rid and not req.finished():
                    return req
        return None

    def _commit_pending_cognitive(self, transaction: PendingCognitiveTransaction):
        req = transaction.req
        step = transaction.step
        runtime = req.cognitive_runtime
        if step.failure_point == "decode_resume":
            raise RuntimeError("injected failure at decode_resume")
        if transaction.operation.get("cancel_at") == "resume":
            runtime.request_cancel("injected cancellation at resume")
            return []
        if transaction.reservation is None:
            operation_result = {
                "operation_id": step.operation_id,
                "mode": step.mode,
                "result": [],
                "score_positions": list(transaction.operation.get("score_positions", ())),
            }
            req.cognitive_operation_results.append(operation_result)
            runtime.operation_results.append(operation_result)
            runtime.operation_seq += 1
            runtime.record(req, f"{step.mode}:{step.operation_id}")
            return []
        if step.failure_point == "score_readout":
            raise RuntimeError("injected failure at Micro-Extend score readout")
        if step.failure_point == "append_commit":
            raise RuntimeError("injected failure at Append Commit")
        if transaction.operation.get("cancel_at") == "commit":
            runtime.request_cancel("injected cancellation at Append Commit")
            return []
        if transaction.operation["mode"] == MicroExtendMode.APPEND.value:
            result = transaction.result
            if result.next_token_ids is None:
                raise RuntimeError("normal sampler returned no Append token")
            token_id = int(result.next_token_ids[0].item())
            self.capture_batch_state(req, "append_commit_before", transaction=transaction)
            transaction.reservation.commit(req=req, forward_span=transaction.span)
            additions = tuple(transaction.operation.get("token_ids", ()))
            req.output_ids.extend(additions)
            req.refresh_fill_ids()
            req.kv.kv_allocated_len = req.kv.kv_committed_len = transaction.span.stop
            req.already_computed = req.extend_end = transaction.span.stop
            req.output_ids.append(token_id)
            req.refresh_fill_ids()
            self._synchronize_batch_after_append(req)
            if os.environ.get("SGLANG_E066_EVICT_SWA_AFTER_APPEND") == "1":
                from sglang.srt.mem_cache.common import free_swa_out_of_window_slots

                free_swa_out_of_window_slots(
                    req,
                    transaction.span.stop,
                    sliding_window_size=int(self.scheduler.sliding_window_size),
                    page_size=int(self.scheduler.token_to_kv_pool_allocator.page_size),
                    req_to_token_pool=self.scheduler.req_to_token_pool,
                    token_to_kv_pool_allocator=self.scheduler.token_to_kv_pool_allocator,
                    supports_prefix_sharing=False,
                )
            runtime.appended_tokens.extend(additions)
            self._capture_transaction_evidence(transaction, "commit")
            self.capture_batch_state(req, "append_commit_after", transaction=transaction)
            runtime.operation_seq += 1
            runtime.record(req, f"append_commit:{runtime.operation_seq}")
            operation_result = {
                "operation_id": step.operation_id,
                "mode": step.mode,
                "result": None,
                "score_positions": None,
            }
        else:
            if transaction.operation.get("cancel_at") == "discard":
                runtime.request_cancel("injected cancellation at Probe Discard")
                return []
            if step.failure_point == "probe_discard":
                raise RuntimeError("injected failure at Probe Discard")
            self._capture_transaction_evidence(transaction, "discard")
            transaction.reservation.release()
            selected = []
            output = transaction.result.logits_output
            scores = (
                output.input_token_logprobs.detach().float().cpu().tolist()
                if output.input_token_logprobs is not None else None
            )
            candidate_ids = tuple(transaction.operation.get("candidate_token_ids", ()))
            score_positions = tuple(transaction.operation.get("score_positions", ()))
            if candidate_ids:
                if output.next_token_logits is None:
                    raise RuntimeError("candidate scoring requires final-position logits")
                log_probs = torch.log_softmax(output.next_token_logits[-1].float(), dim=-1)
                selected = [float(log_probs[token_id].item()) for token_id in candidate_ids]
            elif score_positions:
                if scores is None:
                    raise RuntimeError("SequenceScore requested but input logprobs are missing")
                selected = [
                    scores[row]
                    for row in sequence_score_rows(
                        transaction.prefix, transaction.span.stop, score_positions
                    )
                ]
            operation_result = {
                "operation_id": step.operation_id,
                "mode": step.mode,
                "result": selected,
                "score_positions": list(score_positions),
            }
        req.cognitive_operation_results.append(operation_result)
        runtime.operation_results.append(operation_result)
        runtime.operation_seq += 1
        runtime.record(req, f"{step.mode}:{step.operation_id}")
        device = self.scheduler.device
        row = torch.tensor([req.kv.req_pool_idx], dtype=torch.int64, device=device)
        self.scheduler.future_map.publish(
            row,
            torch.tensor([req.kv.kv_committed_len], dtype=torch.int64, device=device),
        )
        self.scheduler.future_map.stash_bonus_tokens(
            row,
            torch.tensor([req.output_ids[-1]], dtype=torch.long, device=device),
        )
        runtime.phase = runtime.phase.__class__.DECODE
        return []

    def execute(
        self, req, operation: dict, *, internal: bool = False, defer_decision: bool = False
    ):
        scheduler = self.scheduler
        runtime = getattr(req, "cognitive_runtime", None) if internal else None
        mode = MicroExtendMode(operation["mode"])
        if scheduler.enable_overlap or not scheduler.spec_algorithm.is_none():
            raise RuntimeError("Micro-Extend requires non-overlap, speculation NONE")
        if getattr(scheduler.disaggregation_mode, "value", scheduler.disaggregation_mode) not in ("null", "none"):
            raise RuntimeError("Micro-Extend excludes disaggregated execution")
        if req.finished() or req.is_retracted or req.kv.req_pool_idx is None:
            raise RuntimeError(
                "Micro-Extend requires a live resident request: "
                f"finished={req.finished()} retracted={req.is_retracted} "
                f"req_pool_idx={req.kv.req_pool_idx} "
                f"finish_reason={req.finished_reason}"
            )
        worker = scheduler.tp_worker
        model_runner = worker.model_runner
        if getattr(worker.pp_group, "world_size", 1) != 1:
            raise RuntimeError("Micro-Extend currently requires PP=1")
        pool = scheduler.req_to_token_pool
        allocator = scheduler.token_to_kv_pool_allocator
        if allocator.page_size != 1 or getattr(pool, "mamba_pool", None) is None:
            raise RuntimeError("Micro-Extend requires the verified page_size=1 hybrid target")

        prefix = int(req.kv.kv_committed_len)
        sampled = tuple(req.origin_input_ids) + tuple(req.output_ids)
        if len(sampled) != prefix + 1:
            raise RuntimeError(f"request cursor mismatch: sampled={len(sampled)} committed={prefix}")
        additions = tuple(int(t) for t in operation.get("token_ids", ()))
        candidate_ids = tuple(int(t) for t in operation.get("candidate_token_ids", ()))
        score_positions = tuple(int(p) for p in operation.get("score_positions", ()))
        if mode is MicroExtendMode.TRANSIENT_PROBE:
            if not additions:
                raise ValueError("Probe requires non-empty token_ids text")
            if not candidate_ids:
                raise ValueError("Probe requires candidate_token_ids to return conditional probabilities")
        if mode is MicroExtendMode.SEQUENCE_SCORE and not candidate_ids and not score_positions:
            raise ValueError("SequenceScore requires candidate_token_ids or score_positions")
        failure_point = operation.get("failure_point")
        cursor = RequestTokenCursor(sampled, prefix)
        tx = MicroExtendTransaction.begin(
            mode,
            cursor,
            append_token_ids=additions,
            score_positions=score_positions,
        )
        tx.own(lambda: None)
        span = tx.forward_span
        if not span.length:
            if defer_decision:
                return {
                    "tx": tx,
                    "reservation": None,
                    "result": None,
                    "span": span,
                    "prefix": prefix,
                    "created_at": time.monotonic(),
                    "forward_completed_at": time.monotonic(),
                }
            if failure_point in {"forward", "score_readout", "probe_discard"}:
                raise RuntimeError(f"injected failure at {failure_point}")
            return MicroExtendResult(mode.value, token_logprobs=[], score_positions=list(score_positions))
        reservation = allocate_temporary_kv_reservation(
            req=req,
            req_to_token_pool=pool,
            allocator=allocator,
            append_len=span.length,
            sliding_window_size=scheduler.sliding_window_size,
        )
        tx.own(reservation.release)
        try:
            if internal and runtime is not None:
                runtime.raise_if_cancelled()
            if failure_point == "prepare":
                raise RuntimeError("injected failure at Micro-Extend prepare")
            if defer_decision:
                reservation_created_at = time.monotonic()
            if internal and operation.get("cancel_at") in {"paused", "prepare", "micro_extend_prepare"}:
                runtime.request_cancel("injected cancellation at Micro-Extend prepare")
            if failure_point is None and runtime is not None and not defer_decision:
                runtime.raise_if_cancelled()
            device = model_runner.device
            row = reservation.req_pool_index
            ids = torch.tensor(tx.forward_token_ids, dtype=torch.int64, device=device)
            evidence_path = os.environ.get("SGLANG_E066_SCORE_INPUTS_FILE")
            evidence_required = os.environ.get("SGLANG_E066_SCORE_INPUTS_REQUIRED") == "1"
            if evidence_required and mode is not MicroExtendMode.APPEND and not evidence_path:
                raise RuntimeError("E066 score input capture is required but no output path is configured")
            if evidence_path and mode is not MicroExtendMode.APPEND:
                record = {
                    "rid": req.rid,
                    "operation_id": operation.get("operation_id"),
                    "mode": mode.value,
                    "origin_input_ids": [int(x) for x in req.origin_input_ids],
                    "output_ids": [int(x) for x in req.output_ids],
                    "sampled_pending_token_ids": [int(x) for x in sampled],
                    "formal_token_ids": [int(x) for x in req.origin_input_ids]
                    + [int(x) for x in req.output_ids],
                    "operation_token_ids": list(operation.get("token_ids", ())),
                    "tx_cursor_token_ids": list(tx.cursor.token_ids),
                    "forward_span": {"start": span.start, "stop": span.stop},
                    "forward_token_ids": list(tx.forward_token_ids),
                    "candidate_token_ids": list(candidate_ids),
                    "score_positions": list(score_positions),
                }
                try:
                    with open(evidence_path, "a", encoding="utf-8") as evidence_file:
                        evidence_file.write(json.dumps(record) + "\n")
                        evidence_file.flush()
                except OSError:
                    if evidence_required:
                        raise
            # SGLang's input-logprob rows are causal: the hidden state for
            # input token i predicts input token i+1. The final row predicts
            # the next token after the supplied span and is not an input-token
            # score, so its target is an unused placeholder.
            input_logprob_targets = torch.cat((ids[1:], ids[-1:]))
            seq_len = span.stop
            seq_lens = torch.tensor([seq_len], dtype=torch.int64, device=device)
            from sglang.srt.managers.schedule_batch import ScheduleBatch
            from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

            sb = ScheduleBatch.init_new(
                reqs=[req], req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator, tree_cache=scheduler.tree_cache,
                model_config=scheduler.model_config, enable_overlap=False,
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
            sb.sampling_info = SamplingBatchInfo.from_schedule_batch(
                sb, scheduler.model_config.vocab_size
            )
            raw_scores = mode is not MicroExtendMode.APPEND
            fwd = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=1,
                input_ids=ids,
                req_pool_indices=torch.tensor([row], dtype=torch.int64, device=device),
                seq_lens=seq_lens,
                out_cache_loc=reservation.allocated_indices,
                seq_lens_sum=seq_len,
                orig_seq_lens=seq_lens.to(torch.int32),
                req_pool_indices_cpu=torch.tensor([row], dtype=torch.int64),
                return_logprob=raw_scores,
                is_prefill_only=raw_scores,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False,
                rids=[req.rid],
                lora_ids=[req.lora_id],
                sampling_info=sb.sampling_info,
                extend_num_tokens=span.length,
                extend_seq_lens=torch.tensor([span.length], dtype=torch.int32, device=device),
                extend_prefix_lens=torch.tensor([span.start], dtype=torch.int32, device=device),
                extend_prefix_lens_cpu=[span.start],
                extend_seq_lens_cpu=[span.length],
                extend_logprob_start_lens_cpu=[0] if raw_scores else None,
                extend_start_loc=torch.zeros(1, dtype=torch.int32, device=device),
                top_logprobs_nums=[0],
                token_ids_logprobs=[None],
                extend_input_logprob_token_ids_gpu=input_logprob_targets,
                temperature=torch.ones((1, 1), dtype=torch.float32, device=device),
                top_p=torch.ones((1,), dtype=torch.float32, device=device),
                positions=torch.arange(span.start, span.stop, dtype=torch.int32, device=device),
                num_token_non_padded=torch.tensor(span.length, dtype=torch.int32, device=device),
                global_num_token_non_padded_cpu=span.length,
            )
            fwd.kv_index_translator = model_runner.kv_index_translator
            fwd.kv_loc_plan = model_runner.kv_index_translator.own_plan(fwd)
            fwd.kv_loc_plan.bind(fwd, model_runner.kv_index_translator)
            if mode is MicroExtendMode.APPEND:
                self.capture_batch_state(
                    req,
                    "append_forward",
                    transaction=type("AppendSnapshot", (), {
                        "prefix": prefix,
                        "span": span,
                        "operation": operation,
                        "tx": tx,
                        "result": type("ForwardResult", (), {"next_token_ids": None})(),
                        "reservation": reservation,
                    })(),
                    forward_batch=fwd,
                )
            cancel_after_ms = operation.get("cancel_after_ms")
            if internal and cancel_after_ms is not None:
                def inject_cancel():
                    time.sleep(cancel_after_ms / 1000.0)
                    self._cancel_events.setdefault(req.rid, threading.Event()).set()
                    req.cognitive_runtime.request_cancel(
                        "injected cancellation during GPU forward"
                    )
                threading.Thread(target=inject_cancel, daemon=True).start()
            forward_started_at = time.monotonic()
            with forward_context(
                ForwardContext(attn_backend=model_runner.attn_backend),
                forward_batch=fwd,
            ):
                if failure_point == "forward":
                    raise RuntimeError("injected failure at Micro-Extend forward")
                result = worker.forward_batch_generation(
                    batch=None, forward_batch=fwd, is_verify=raw_scores
                )
            if result.copy_done is not None:
                result.copy_done.synchronize()
            torch.cuda.synchronize(device)
            runtime = getattr(req, "cognitive_runtime", None) if internal else None
            forward_completed_at = time.monotonic()
            if defer_decision:
                return {
                    "tx": tx,
                    "reservation": reservation,
                    "result": result,
                    "span": span,
                    "prefix": prefix,
                    "created_at": forward_started_at,
                    "forward_completed_at": forward_completed_at,
                }
            if internal and operation.get("cancel_at") == "readout":
                runtime.request_cancel("injected cancellation at Readout")
            if internal and operation.get("cancel_at") == "forward_in_flight":
                runtime.request_cancel("injected cancellation during GPU forward")
            output = result.logits_output
            scores = (
                output.input_token_logprobs.detach().float().cpu().tolist()
                if output.input_token_logprobs is not None else None
            )
            if failure_point == "score_readout":
                raise RuntimeError("injected failure at Micro-Extend score readout")
            if mode is MicroExtendMode.APPEND:
                if result.next_token_ids is None:
                    raise RuntimeError("normal sampler returned no Append token")
                token_id = int(result.next_token_ids[0].item())
                if failure_point == "append_commit":
                    raise RuntimeError("injected failure at Append Commit")
                if internal and operation.get("cancel_at") == "commit":
                    runtime.request_cancel("injected cancellation at Append Commit")
                if runtime is not None:
                    runtime.raise_if_cancelled()
                if internal and self._cancel_events.get(req.rid, threading.Event()).is_set():
                    raise RuntimeError("request cancellation reached pre-commit safe point")
                reservation.commit(req=req, forward_span=span)
                req.output_ids.extend(additions)
                req.refresh_fill_ids()
                req.kv.kv_allocated_len = req.kv.kv_committed_len = span.stop
                req.already_computed = req.extend_end = span.stop
                req.output_ids.append(token_id)
                req.refresh_fill_ids()
                self._synchronize_batch_after_append(req)
                if internal:
                    runtime = req.cognitive_runtime
                    runtime.appended_tokens.extend(additions)
                    runtime.phase = runtime.phase.__class__.RESUME_DECODE
                    runtime.operation_seq += 1
                    runtime.record(req, f"append_commit:{runtime.operation_seq}")
                else:
                    req.update_finish_state(1)
                    scheduler.batch_result_processor._maybe_update_reasoning_tokens(
                        req, [token_id]
                    )
                if not internal and req.finished():
                    scheduler.batch_result_processor._prepare_kv_cache_release(req)
                    from sglang.srt.mem_cache.common import release_kv_cache

                    release_kv_cache(req, scheduler.tree_cache, checkpoint=req.finished_reason is None)
                    req.time_stats.set_completion_time()
                if not req.finished() and not internal:
                    index = torch.tensor([req.kv.req_pool_idx], dtype=torch.int64, device=device)
                    scheduler.future_map.publish(
                        index, torch.tensor([span.stop + 1], dtype=torch.int64, device=device)
                    )
                    from sglang.srt.managers.overlap_utils import RelayPayload

                    scheduler.future_map.stash(
                        index,
                        RelayPayload(bonus_tokens=torch.tensor([token_id], dtype=torch.long, device=device)),
                    )
                if not internal:
                    scheduler.output_streamer.stream_output([req], req.return_logprob)
                return MicroExtendResult(mode.value, next_token_id=token_id)

            if internal and operation.get("cancel_at") == "discard":
                runtime.request_cancel("injected cancellation at Probe Discard")
            if runtime is not None:
                runtime.raise_if_cancelled()
            if internal and self._cancel_events.get(req.rid, threading.Event()).is_set():
                raise RuntimeError("request cancellation reached pre-discard safe point")
            reservation.release()
            if failure_point == "probe_discard" and mode is MicroExtendMode.TRANSIENT_PROBE:
                raise RuntimeError("injected failure at Probe Discard")
            selected = []
            if mode is MicroExtendMode.TRANSIENT_PROBE and not candidate_ids:
                raise ValueError("Probe requires candidate_token_ids to return conditional probabilities")
            if candidate_ids:
                if output.next_token_logits is None:
                    raise RuntimeError("candidate scoring requires final-position logits")
                log_probs = torch.log_softmax(output.next_token_logits[-1].float(), dim=-1)
                selected = [float(log_probs[token_id].item()) for token_id in candidate_ids]
            elif score_positions:
                if scores is None:
                    raise RuntimeError("SequenceScore requested but input logprobs are missing")
                # score_positions identify target-token positions. The causal
                # predictor is the preceding input token's logprob row.
                selected = [
                    scores[row] for row in sequence_score_rows(prefix, span.stop, score_positions)
                ]
            return MicroExtendResult(mode.value, token_logprobs=selected, score_positions=list(score_positions))
        except BaseException:
            reservation.release()
            raise
