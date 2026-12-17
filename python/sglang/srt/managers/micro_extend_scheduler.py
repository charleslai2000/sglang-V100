# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""Scheduler-owned Micro-Extend operations at a synchronous Decode boundary.

The executor owns no request identity map: a paused request lives in its own
``ReqList`` (``ListKind.MICRO_EXTEND``), aborts go through the normal
``RequestRetirer``, and the forward is a native ``ScheduleBatch`` extend over a
private row built by ``prepare_for_extend``.
"""
from __future__ import annotations

import atexit
import copy
import json
import logging
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Optional

import torch

from sglang.srt.managers.cognitive_runtime import (
    CognitiveReqPhase,
    CognitiveRuntimeState,
)
from sglang.srt.managers.micro_extend import (
    FatalMicroExtendResourceError,
    MicroExtendMode,
    MicroExtendTransaction,
    RequestTokenCursor,
    TemporaryKVReservation,
    _storage_allocator,
    is_fatal_resource_error,
    sequence_score_rows,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

_EVIDENCE_ENV = "SGLANG_E066_TX_EVIDENCE_FILE"
_HOLD_ENV = "SGLANG_E066_HOLD_PENDING_MS"
_STAGE_TIMING_ENV = "SGLANG_E067_STAGE_TIMING_FILE"
_RESUME_AGGREGATE_ENV = "SGLANG_E067_RESUME_AGGREGATE_FILE"
_RESUME_AGGREGATE_ARM_ENV = "SGLANG_E067_RESUME_AGGREGATE_ARM_FILE"
_BATCHED_PROBE_RESUME_ENV = "SGLANG_E067_BATCHED_PROBE_RESUME"
_REPLAY_TRANSIENT_SAMPLER_ENV = "SGLANG_E067_REPLAY_TRANSIENT_SAMPLER_HISTORY"
_REPLAY_TOKEN_PENALTY_ENV = "SGLANG_E067_REPLAY_TOKEN_PENALTY_HISTORY"
_CUDA_PROFILE_HISTORY_ENV = "SGLANG_E067_CUDA_PROFILE_MIN_HISTORY"
_TORCH_PROFILE_FILE_ENV = "SGLANG_E067_TORCH_PROFILE_FILE"
_TORCH_PROFILE_MIN_HISTORY_ENV = "SGLANG_E067_TORCH_PROFILE_MIN_HISTORY"

logger = logging.getLogger(__name__)


def _replay_transient_sampler_history() -> bool:
    """Enable the frozen pre-optimization path for paired C0 measurements."""
    return os.environ.get(_REPLAY_TRANSIENT_SAMPLER_ENV) == "1"


def _raise_if_fatal_resource_error(exc: BaseException) -> None:
    """Never downgrade corrupt row/KV/state ownership to a request failure."""
    if isinstance(exc, FatalMicroExtendResourceError):
        raise exc
    if isinstance(exc, BaseExceptionGroup):
        for item in exc.exceptions:
            _raise_if_fatal_resource_error(item)


@dataclass(frozen=True)
class _ExtendBatchGeometry:
    batch_size: int
    token_starts: tuple[int, ...]
    token_stops: tuple[int, ...]
    logprob_offsets: tuple[int, ...]
    logprob_counts: tuple[int, ...]
    total_input_logprobs: int
    extend_lens: tuple[int, ...]
    prefix_lens: tuple[int, ...]
    logprob_start_lens: tuple[int, ...]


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
    input_logprobs: Optional[list[float]] = None
    decision_not_before: float = 0.0
    # Sampled sequence (origin + outputs) at the moment the step started; the
    # oracle rebuilds the exact teacher-forcing input from it.
    formal_token_ids: tuple[int, ...] = ()
    sampling_params: dict = field(default_factory=dict)
    forward_batch: object = None
    sampling_state_batch: object = None
    pause_repetition_state: Optional[torch.Tensor] = None
    committed_penalty_history: tuple[int, ...] = ()
    committed_repetition_state: Optional[torch.Tensor] = None
    resume_published_ns: int = 0


@dataclass
class MicroExtendResult:
    mode: str
    next_token_id: Optional[int] = None
    token_logprobs: Optional[list[float]] = None
    score_positions: Optional[list[int]] = None


@dataclass
class ReadyMicroExtendOperation:
    req: object
    step: object
    ready_sequence: int
    decode_boundary: int
    waited_decode_steps: int = 0
    ready_at_monotonic: float = field(default_factory=time.monotonic)


@dataclass
class _PreparedMicroExtend:
    req: object
    step: object
    operation: dict
    tx: MicroExtendTransaction
    temp_req: object
    reservation: object
    span: object
    prefix: int
    sampling_state_batch: object
    pause_repetition_state: Optional[torch.Tensor]
    formal_token_ids: tuple[int, ...]
    sampling_params: dict
    created_at: float
    forward_completed_at: float = 0.0


class MicroExtendReqList(KeyedReqList):
    """Paused requests: their AbortReq ends them through the normal retirer."""

    def __init__(self, kind: ListKind, scheduler) -> None:
        super().__init__(kind)
        self._scheduler = scheduler

    def abort(self, recv_req) -> None:
        for req in [r for r in self if recv_req.matches(r.rid)]:
            self._scheduler.micro_extend_executor.abort_request(
                req,
                finished_reason=recv_req.finished_reason,
                decision="aborted",
            )


class SchedulerMicroExtendExecutor:
    """Serialize same-request operations with normal scheduler Decode work."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.paused = MicroExtendReqList(ListKind.MICRO_EXTEND, scheduler)
        self.pending: dict[str, PendingCognitiveTransaction] = {}
        self.ready: dict[str, ReadyMicroExtendOperation] = {}
        self._ready_sequence = 0
        self._ready_dispatch_metadata: dict[tuple[str, str], dict] = {}
        self._lock = threading.RLock()
        self._evidence_path = os.environ.get(_EVIDENCE_ENV)
        self._resource_peak = {"formal_requests": 0, "transaction_capacity": 0,
                               "transaction_req_rows": 0, "transaction_state_slots": 0}
        self._resource_peak_written = False
        self._resume_profile_path = os.environ.get(_RESUME_AGGREGATE_ENV)
        self._resume_profile_arm_path = os.environ.get(_RESUME_AGGREGATE_ARM_ENV)
        self._resume_profile = {} if self._resume_profile_path else None
        self._resume_profile_active = bool(
            self._resume_profile is not None and not self._resume_profile_arm_path
        )
        if self._resume_profile is not None:
            atexit.register(self._flush_resume_profile)

    def _resume_profile_enabled(self):
        if getattr(self, "_resume_profile", None) is None:
            return False
        if not getattr(self, "_resume_profile_active", False):
            arm_path = getattr(self, "_resume_profile_arm_path", None)
            if arm_path:
                self._resume_profile_active = os.path.exists(arm_path)
        return getattr(self, "_resume_profile_active", False)

    def resume_profile_snapshot(self):
        if not self._resume_profile_enabled():
            return None
        return {
            "run_id": os.environ.get("E067_RUN_ID"),
            "forwards": {
                forward_id: {
                    **forward,
                    "members": sorted(
                        forward["members"].values(),
                        key=lambda row: (row["rid"], row["operation_id"]),
                    ),
                }
                for forward_id, forward in sorted(self._resume_profile.items())
            },
        }

    def _record_resume_profile(
        self, forward_id, req, operation_id, values, attributes=None
    ):
        profile = self._resume_profile
        if not self._resume_profile_enabled():
            return
        key = str(forward_id or f"unbatched:{operation_id}")
        forward = profile.setdefault(key, {"members": {}})
        member = forward["members"].setdefault(
            str(operation_id),
            {"rid": req.rid, "operation_id": operation_id, "stages_ms": {}},
        )
        if attributes:
            member.update(attributes)
        for name, elapsed_ns in values.items():
            scale = 1 if name.endswith("_count") else 1e6
            member["stages_ms"][name] = member["stages_ms"].get(name, 0.0) + (
                elapsed_ns / scale
            )

    def _flush_resume_profile(self):
        profile = self._resume_profile
        if profile is None:
            return
        try:
            path = os.path.abspath(self._resume_profile_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            record = {"event": "micro_extend_resume_aggregate", **self.resume_profile_snapshot()}
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(record, stream, separators=(",", ":"))
                stream.write("\n")
        except Exception:
            logger.warning("Failed to flush Micro-Extend resume aggregate", exc_info=True)

    # -- request admission --

    def attach_runtime(self, req, contract) -> None:
        """Validate and attach the request-local cognitive runtime."""
        scheduler = self.scheduler
        if scheduler.enable_overlap:
            raise NotImplementedError(
                "cognitive_operation requires --disable-overlap-schedule"
            )
        if not scheduler.spec_algorithm.is_none():
            raise NotImplementedError("cognitive_operation excludes speculation")
        if scheduler.pp_group is not None and scheduler.pp_group.world_size != 1:
            raise NotImplementedError("cognitive_operation requires PP=1")
        allocator = scheduler.token_to_kv_pool_allocator
        if allocator.page_size > 1 and not hasattr(
            allocator, "full_to_swa_index_mapping"
        ):
            raise NotImplementedError(
                "paged Micro-Extend requires the native FULL-to-SWA page mapping"
            )
        if scheduler.req_to_token_pool.state_sub_pool is None:
            raise NotImplementedError(
                "cognitive_operation requires a recurrent state sub-pool"
            )
        # Appended tokens are committed after the step's sampler, so a token
        # logprob stream would need per-token top-k carried from the
        # transaction forward. Not part of the accepted E066 scope: reject
        # instead of returning a misaligned logprob stream.
        if req.return_logprob or req.logprob.top_logprobs_num:
            raise NotImplementedError(
                "cognitive_operation does not support return_logprob/top_logprobs"
            )
        if int(getattr(scheduler.req_to_token_pool, "transaction_reserved_rows", 0)) <= 0:
            raise RuntimeError(
                "cognitive_operation requires a positive "
                "--micro-extend-transaction-capacity"
            )
        runtime = CognitiveRuntimeState.from_request(contract)
        req.cognitive_runtime = runtime
        req.cognitive_operation_results = []
        # The runtime test plan ends the request at its declared output budget;
        # the native sampler enforces it as the effective completion length.
        if runtime.final_after_output_tokens is not None:
            params = req.sampling_params
            if params.max_new_tokens is None:
                params.max_new_tokens = runtime.final_after_output_tokens
            else:
                params.max_new_tokens = min(
                    params.max_new_tokens, runtime.final_after_output_tokens
                )
        runtime.record(req, "admitted")

    def request_lists(self) -> dict:
        return {ListKind.MICRO_EXTEND: self.paused}

    # -- scheduler hooks --

    def after_batch_result(self, batch) -> None:
        """Enqueue boundary-triggered operations and drain eligible ready groups.

        A ready request stays paused in the normal request-list ownership model,
        but owns no transaction row/state/KV until dispatch selects its group.
        Only completed Decode batches advance the waiting-step clock.
        """
        is_decode = bool(
            batch is not None
            and batch.reqs
            and batch.forward_mode.is_decode()
        )
        if not hasattr(self, "ready"):
            # Keep scheduler hook behavior explicit for lightweight legacy
            # test doubles and during staged executor construction.
            self.ready = {}
            self._ready_dispatch_metadata = {}
            self._ready_sequence = 0
            self._decode_boundary_sequence = 0
        if not hasattr(self, "_decode_boundary_sequence"):
            self._decode_boundary_sequence = 0
        if is_decode:
            self._decode_boundary_sequence += 1
            # A Decode result advances only the ready entries that existed at
            # the start of this boundary. Newly-triggered operations start at 0.
            for entry in self.ready.values():
                entry.waited_decode_steps += 1
            decode_members = [
                req
                for req in batch.reqs
                if not getattr(req, "_micro_extend_transaction", False)
            ]
            for req in decode_members:
                runtime = getattr(req, "cognitive_runtime", None)
                if (
                    runtime is None
                    or req.rid in self.pending
                    or req.rid in self.ready
                    or req.finished()
                    or not req.kv.holds_kv
                ):
                    continue
                due = runtime.due_steps(len(req.output_ids))
                if due:
                    self._enqueue_ready(req, due[0], batch)
        self._dispatch_ready(source_batch=batch)

    def _enqueue_ready(self, req, step, source_batch) -> None:
        # Permit another cumulative resource snapshot after the next drain.
        self._resource_peak_written = False
        runtime = req.cognitive_runtime
        runtime.phase = CognitiveReqPhase.PAUSED_FOR_MICRO_EXTEND
        runtime.pending_operation = step.operation_id
        runtime.record(req, f"micro_extend_ready:{step.operation_id}")
        self._ready_sequence += 1
        self._sample_resource_peak()
        self.ready[req.rid] = ReadyMicroExtendOperation(
            req=req,
            step=step,
            ready_sequence=self._ready_sequence,
            decode_boundary=self._decode_boundary_sequence,
        )
        self._pause(req, source_batch)

    def _transaction_slots_available(self) -> int:
        pool = self.scheduler.req_to_token_pool
        quota = int(getattr(pool, "transaction_reserved_rows", 0))
        in_use = int(getattr(pool, "_transaction_capacity_in_use", 0))
        return max(0, quota - in_use)

    def has_due_ready_blocked_by_capacity(self) -> bool:
        """Whether another Decode would violate the oldest Ready wait bound."""
        if not self.ready or self._transaction_slots_available() > 0:
            return False
        from sglang.srt.runtime_context import get_schedule

        max_wait_steps = int(get_schedule().micro_extend_max_wait_steps)
        from sglang.srt.environ import envs

        test_wait_cap = envs.SGLANG_TEST_MICRO_EXTEND_MAX_WAIT_STEPS.get()
        if test_wait_cap >= 0:
            max_wait_steps = test_wait_cap
        return any(
            entry.waited_decode_steps >= max_wait_steps
            for entry in self.ready.values()
        )

    def wait_for_pending_capacity(self) -> None:
        """Bound polling while a due Ready group waits for a held decision."""
        now = time.monotonic()
        deadlines = [
            transaction.decision_not_before
            for transaction in self.pending.values()
            if transaction.decision_not_before > now
        ]
        if deadlines:
            time.sleep(min(0.01, max(0.0, min(deadlines) - now)))
        else:
            # A capacity leak or a decision that becomes eligible at this
            # boundary must not turn the scheduler's intake loop into a spin.
            time.sleep(0.001)

    def _has_executable_decode(self) -> bool:
        for req in list(self.scheduler.running_reqs):
            if req.rid in self.ready or req.rid in self.pending:
                continue
            if not req.finished() and req.kv.holds_kv:
                return True
        return False

    def _dispatch_ready(self, source_batch) -> None:
        if not self.ready:
            return
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_schedule

        max_batch_size = int(get_schedule().max_micro_extend_batch_size)
        max_wait_steps = int(get_schedule().micro_extend_max_wait_steps)
        same_step_mode = envs.SGLANG_TEST_MICRO_EXTEND_SAME_STEP.get()
        test_wait_cap = envs.SGLANG_TEST_MICRO_EXTEND_MAX_WAIT_STEPS.get()
        if test_wait_cap >= 0:
            max_wait_steps = test_wait_cap
        test_batch_cap = envs.SGLANG_TEST_MICRO_EXTEND_MAX_BATCH_SIZE.get()
        if test_batch_cap > 0:
            max_batch_size = min(max_batch_size, test_batch_cap)
        if max_batch_size <= 0 or max_wait_steps < 0:
            raise RuntimeError(
                "max_micro_extend_batch_size must be positive and "
                "micro_extend_max_wait_steps must be non-negative"
            )

        for entry in list(self.ready.values()):
            req = entry.req
            runtime = req.cognitive_runtime
            if req.finished() or not req.kv.holds_kv:
                self.ready.pop(req.rid, None)
                if not req.finished():
                    self._abort(req, "Micro-Extend request lost its live KV while Ready")
                continue
            if runtime.cancel_requested.is_set():
                self.ready.pop(req.rid, None)
                self._abort(req, runtime.cancel_reason or "request cancelled")

        while self.ready:
            available = self._transaction_slots_available()
            if available <= 0:
                return
            groups: dict[object, list[ReadyMicroExtendOperation]] = {}
            for entry in self.ready.values():
                group_key = self._operation_group(entry.step)
                if same_step_mode:
                    group_key = (group_key, entry.decode_boundary)
                groups.setdefault(group_key, []).append(entry)
            ordered_groups = sorted(
                groups.values(), key=lambda group: min(x.ready_sequence for x in group)
            )
            overdue = [
                entry
                for entry in self.ready.values()
                if entry.waited_decode_steps >= max_wait_steps
            ]
            reason = None
            selected = None
            if same_step_mode:
                selected = ordered_groups[0]
                reason = "full" if len(selected) >= max_batch_size else "same_step"
            elif overdue:
                oldest = min(overdue, key=lambda item: item.ready_sequence)
                selected_key = self._operation_group(oldest.step)
                if same_step_mode:
                    selected_key = (selected_key, oldest.decode_boundary)
                selected = groups[selected_key]
                reason = (
                    "full"
                    if len(selected) >= max_batch_size
                    else "same_step"
                    if max_wait_steps == 0
                    else "timeout"
                )
            else:
                full = [group for group in ordered_groups if len(group) >= max_batch_size]
                if full:
                    selected = full[0]
                    reason = "full"
                elif not self._has_executable_decode():
                    selected = ordered_groups[0]
                    reason = "idle"
            if selected is None:
                return

            selected = sorted(selected, key=lambda item: item.ready_sequence)
            members = selected[: min(max_batch_size, available)]
            if reason == "full" and len(members) < max_batch_size:
                reason = "capacity"
            self._forward_batch_sequence = getattr(
                self, "_forward_batch_sequence", 0
            ) + 1
            run_id = os.environ.get("E067_RUN_ID", f"pid-{os.getpid()}")
            forward_batch_id = (
                f"{run_id}-forward-{self._forward_batch_sequence:06d}"
            )
            forward_members = [
                {"rid": entry.req.rid, "operation_id": entry.step.operation_id}
                for entry in members
            ]
            dispatch_at = time.monotonic()
            for entry in members:
                self.ready.pop(entry.req.rid, None)
                self._ready_dispatch_metadata[(entry.req.rid, entry.step.operation_id)] = {
                    "_ready_wait_steps": entry.waited_decode_steps,
                    "_ready_started_at": entry.ready_at_monotonic,
                    "_dispatch_at": dispatch_at,
                    "_ready_wait_seconds": max(
                        0.0, dispatch_at - entry.ready_at_monotonic
                    ),
                    "_dispatch_reason": reason,
                    "_execution_batch_size": len(members),
                    "_execution_batch_id": forward_batch_id,
                    "_execution_batch_members": forward_members,
                    "_decode_boundary": entry.decode_boundary,
                }
            try:
                if len(members) == 1:
                    self._run_step(members[0].req, members[0].step, source_batch)
                else:
                    self._run_group(
                        [(entry.req, entry.step) for entry in members],
                        source_batch,
                    )
            except BaseException as exc:
                _raise_if_fatal_resource_error(exc)
                for entry in members:
                    if not entry.req.finished():
                        self._fail(entry.req, exc)
            finally:
                for entry in members:
                    self._ready_dispatch_metadata.pop(
                        (entry.req.rid, entry.step.operation_id), None
                    )
            # A successful group may hold all T slots as Pending. Looping again
            # rechecks the physical quota before selecting another compatible group.

    def on_idle(self) -> None:
        """Dispatch queued work when no ordinary Decode can run."""
        self._dispatch_ready(source_batch=None)

    @staticmethod
    def _operation_group(step) -> str:
        if (
            step.inject_error
            or (step.failure_point and step.failure_point != "score_readout")
            or step.cancel_at
            or step.cancel_after_ms is not None
        ):
            return f"isolated:{step.operation_id}"
        if step.mode == MicroExtendMode.APPEND.value:
            return "append"
        if step.mode == MicroExtendMode.TRANSIENT_PROBE.value:
            return "transient_probe"
        if step.score_kind == "candidate":
            return "candidate_score"
        return "sequence_score"

    def _operation_for_step(self, req, step) -> dict:
        prefix = int(req.kv.kv_committed_len)
        pending_count = len(req.origin_input_ids) + len(req.output_ids) - prefix
        operation = {
            "mode": (
                MicroExtendMode.SEQUENCE_SCORE.value
                if step.score_kind == "candidate"
                else step.mode
            ),
            "step": step,
            "token_ids": step.token_ids,
            "score_positions": tuple(
                prefix + pending_count + position for position in step.score_positions
            ),
            "candidate_token_ids": step.candidate_token_ids,
            "operation_id": step.operation_id,
            "failure_point": step.failure_point,
            "cancel_at": step.cancel_at,
            "cancel_after_ms": step.cancel_after_ms,
        }
        operation.update(
            self._ready_dispatch_metadata.get((req.rid, step.operation_id), {})
        )
        return operation

    def _run_group(self, members, source_batch) -> None:
        rows = []
        for req, step in members:
            runtime = req.cognitive_runtime
            runtime.phase = CognitiveReqPhase.PAUSED_FOR_MICRO_EXTEND
            runtime.pending_operation = step.operation_id
            runtime.record(req, f"pause_decode:{step.operation_id}")
            if step.cancel_at in {"paused", "prepare"}:
                runtime.request_cancel(f"injected cancellation at {step.cancel_at}")
            if step.cancel_at == "decode":
                runtime.request_cancel("injected cancellation at decode")
            runtime.phase = CognitiveReqPhase.MICRO_EXTEND_RUNNING
            operation = self._operation_for_step(req, step)
            if step.inject_error:
                self.ready.pop(req.rid, None)
                self._fail(req, RuntimeError("injected cognitive runtime operation failure"))
                continue
            try:
                operation["step"] = step
                rows.append(self._begin_transaction(req, operation))
            except BaseException as exc:
                self.ready.pop(req.rid, None)
                _raise_if_fatal_resource_error(exc)
                self._fail(req, exc)
        if not rows:
            return
        # Advance only owners whose actual transaction row and state reservation
        # succeeded. Failed RIDs are terminated by _fail and must not replay.
        for row in rows:
            claimed = row.req.cognitive_runtime.take_due_steps(len(row.req.output_ids))
            if not claimed or claimed[0] is not row.step:
                raise RuntimeError(
                    f"due cognitive step changed while reserving {row.req.rid}"
                )
            metadata = self._ready_dispatch_metadata.get(
                (row.req.rid, row.step.operation_id), {}
            )
            row.operation.update(metadata)
        try:
            outputs = self._prepare_group(rows)
        except BaseException as exc:
            _raise_if_fatal_resource_error(exc)
            for row in rows:
                self._fail(row.req, exc)
            return
        for row, output in zip(rows, outputs):
            if isinstance(output, BaseException):
                try:
                    self._release_prepared(row)
                except BaseException as cleanup_error:
                    _raise_if_fatal_resource_error(cleanup_error)
                    output = ExceptionGroup(
                        "Micro-Extend row readout and cleanup failed",
                        [output, cleanup_error],
                    )
                _raise_if_fatal_resource_error(output)
                self._fail(row.req, output)
                continue
            try:
                if row.operation.get("failure_point") == "score_readout":
                    raise RuntimeError("injected failure at Micro-Extend score readout")
                if row.operation.get("cancel_at") == "readout":
                    row.req.cognitive_runtime.request_cancel(
                        "injected cancellation at Readout"
                    )
                    raise RuntimeError("injected cancellation at Readout")
                transaction = PendingCognitiveTransaction(
                    req=row.req,
                    step=row.step,
                    operation=row.operation,
                    tx=row.tx,
                    reservation=row.reservation,
                    result=output["result"],
                    span=row.span,
                    prefix=row.prefix,
                    created_at=output["created_at"],
                    forward_completed_at=output["forward_completed_at"],
                    input_logprobs=output["input_logprobs"],
                    formal_token_ids=row.formal_token_ids,
                    sampling_params=row.sampling_params,
                    forward_batch=output["forward_batch"],
                    sampling_state_batch=row.sampling_state_batch,
                    pause_repetition_state=row.pause_repetition_state,
                )
                self._publish_pending(transaction, source_batch)
            except BaseException as exc:
                try:
                    self._release_prepared(row)
                except BaseException as cleanup_error:
                    _raise_if_fatal_resource_error(cleanup_error)
                    exc = ExceptionGroup(
                        "Micro-Extend transaction setup and cleanup failed",
                        [exc, cleanup_error],
                    )
                _raise_if_fatal_resource_error(exc)
                self._fail(row.req, exc)

    def resolve_pending(self) -> None:
        """Decide every pending transaction after AbortReq intake."""
        resume_group = []
        resume_group_forward_id = None

        def flush_resume_group():
            nonlocal resume_group, resume_group_forward_id
            if resume_group:
                self._resume_probe_group(resume_group)
            resume_group = []
            resume_group_forward_id = None

        for transaction in list(self.pending.values()):
            req = transaction.req
            runtime = req.cognitive_runtime
            fallback_reason = self._batch_probe_resume_fallback_reason(transaction)
            batch_resume_eligible = fallback_reason is None
            forward_id = getattr(transaction, "operation", {}).get(
                "_execution_batch_id"
            )
            if resume_group and (
                not batch_resume_eligible
                or forward_id != resume_group_forward_id
            ):
                flush_resume_group()
            resolve_entered_ns = time.monotonic_ns() if self._resume_profile_enabled() else 0
            if resolve_entered_ns and transaction.resume_published_ns:
                self._record_resume_profile(
                    transaction.operation.get("_execution_batch_id"),
                    req,
                    transaction.step.operation_id,
                    {
                        "publish_to_resolve_entry": (
                            resolve_entered_ns - transaction.resume_published_ns
                        )
                    },
                )
            try:
                if req.finished() or not req.kv.holds_kv:
                    self._discard(transaction, "aborted")
                    if not req.finished():
                        self.scheduler.request_retirer.abort(req)
                    continue
                if runtime.cancel_requested.is_set():
                    self._abort_transaction(
                        transaction,
                        runtime.cancel_reason or "request cancelled",
                        decision="cancelled",
                    )
                    continue
                if time.monotonic() < transaction.decision_not_before:
                    continue
                deferred_resume = (
                    self._decide(transaction, defer_resume=True)
                    if batch_resume_eligible
                    else self._decide(transaction)
                )
                if deferred_resume is not None:
                    if not resume_group:
                        resume_group_forward_id = forward_id
                    resume_group.append(deferred_resume)
                    if resolve_entered_ns:
                        self._record_resume_profile(
                            forward_id,
                            req,
                            transaction.step.operation_id,
                            {
                                "resolve_entry_to_decision_before_group_resume": (
                                    time.monotonic_ns() - resolve_entered_ns
                                )
                            },
                            attributes={
                                "resume_route": "batched_probe",
                                "resume_batch_size": None,
                            },
                        )
                elif resolve_entered_ns:
                    self._record_resume_profile(
                        forward_id,
                        req,
                        transaction.step.operation_id,
                        {
                            "resolve_entry_to_decision_and_resume_complete": (
                                time.monotonic_ns() - resolve_entered_ns
                            )
                        },
                        attributes={
                            "resume_route": "per_request",
                            "resume_fallback_reason": fallback_reason,
                        },
                    )
            except BaseException as exc:
                import traceback

                _raise_if_fatal_resource_error(exc)
                logger.exception("Cognitive runtime decision failed")
                try:
                    self._abort_transaction(
                        transaction,
                        f"Cognitive runtime operation "
                        f"{transaction.step.operation_id} failed: "
                        f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                        decision="failure",
                    )
                except BaseException as abort_error:
                    _raise_if_fatal_resource_error(abort_error)
                    logger.exception("Cognitive abort failed")
        flush_resume_group()
        # A resolved transaction may have returned T while compatible Ready
        # work was queued. Give already-eligible work its synchronous scheduler
        # turn before get_next_batch_to_run can launch another Decode. The
        # caller ingests AbortReqs before entering this method.
        self._dispatch_ready(source_batch=None)

    @staticmethod
    def _can_batch_probe_resume(transaction) -> bool:
        return SchedulerMicroExtendExecutor._batch_probe_resume_fallback_reason(
            transaction
        ) is None

    @staticmethod
    def _batch_probe_resume_fallback_reason(transaction) -> Optional[str]:
        if os.environ.get(_BATCHED_PROBE_RESUME_ENV) != "1":
            return "feature_disabled"
        operation = getattr(transaction, "operation", {})
        req = transaction.req
        params = req.sampling_params
        checks = (
            (operation.get("mode") == MicroExtendMode.TRANSIENT_PROBE.value, "non_probe"),
            (operation.get("_execution_batch_id") is not None, "missing_forward_id"),
            (transaction.forward_batch is not None, "missing_forward_batch"),
            (not req.return_logprob, "return_logprob"),
            (not req.logprob.top_logprobs_num, "top_logprobs"),
            (req.grammar is None, "grammar"),
            (req.custom_logit_processor is None, "custom_logit_processor"),
            (not req.return_sampling_mask, "sampling_mask"),
            (req.multimodal_inputs is None, "multimodal"),
            (getattr(params, "frequency_penalty", 0.0) == 0.0, "frequency_penalty"),
            (getattr(params, "presence_penalty", 0.0) == 0.0, "presence_penalty"),
            (getattr(params, "min_new_tokens", 0) == 0, "min_new_tokens"),
            (getattr(params, "no_repeat_ngram_size", 0) == 0, "no_repeat_ngram"),
            (getattr(params, "logit_bias", None) is None, "logit_bias"),
        )
        return next((reason for valid, reason in checks if not valid), None)

    # -- step execution --

    def _run_step(self, req, step, batch) -> None:
        runtime = req.cognitive_runtime
        runtime.phase = CognitiveReqPhase.PAUSED_FOR_MICRO_EXTEND
        runtime.pending_operation = step.operation_id
        runtime.record(req, f"pause_decode:{step.operation_id}")
        if step.cancel_at in {"paused", "prepare"}:
            runtime.request_cancel(f"injected cancellation at {step.cancel_at}")
        if step.cancel_at == "decode":
            runtime.request_cancel("injected cancellation at decode")
        mode = MicroExtendMode(step.mode)
        runtime.phase = CognitiveReqPhase.MICRO_EXTEND_RUNNING
        operation = self._operation_for_step(req, step)
        if step.inject_error:
            raise RuntimeError("injected cognitive runtime operation failure")
        operation["step"] = step
        prepared = self._begin_transaction(req, operation)
        prepared.step = step
        claimed = runtime.take_due_steps(len(req.output_ids))
        if not claimed or claimed[0] is not step:
            self._release_prepared(prepared)
            raise RuntimeError(
                f"due cognitive step changed while reserving {req.rid}"
            )
        try:
            output = self._prepare_group([prepared])[0]
            if isinstance(output, BaseException):
                raise output
        except BaseException:
            self._release_prepared(prepared)
            raise
        transaction = PendingCognitiveTransaction(
            req=req,
            step=step,
            operation=operation,
            tx=prepared.tx,
            reservation=prepared.reservation,
            result=output["result"],
            span=prepared.span,
            prefix=prepared.prefix,
            created_at=output["created_at"],
            forward_completed_at=output["forward_completed_at"],
            input_logprobs=output["input_logprobs"],
            formal_token_ids=prepared.formal_token_ids,
            sampling_params=prepared.sampling_params,
            forward_batch=output["forward_batch"],
            sampling_state_batch=prepared.sampling_state_batch,
            pause_repetition_state=prepared.pause_repetition_state,
        )
        self._publish_pending(transaction, batch)

    def _publish_pending(self, transaction, source_batch) -> None:
        req = transaction.req
        runtime = req.cognitive_runtime
        self.pending[req.rid] = transaction
        self._capture(transaction, "pending")
        hold_ms = int(os.environ.get(_HOLD_ENV, "0"))
        transaction.decision_not_before = (
            time.monotonic() + hold_ms / 1000.0 if hold_ms else 0.0
        )
        if self._resume_profile_enabled():
            transaction.resume_published_ns = time.monotonic_ns()
            self._record_resume_profile(
                transaction.operation.get("_execution_batch_id"),
                req,
                transaction.step.operation_id,
                {"publish_pending": 0},
            )
        runtime.phase = CognitiveReqPhase.PAUSED_FOR_MICRO_EXTEND
        runtime.record(req, f"micro_extend_forward_complete:{transaction.step.operation_id}")
        self._pause(req, source_batch)

    def _prepare(self, req, operation: dict) -> dict:
        scheduler = self.scheduler
        worker = scheduler.tp_worker
        model_runner = worker.model_runner
        if scheduler.enable_overlap:
            raise RuntimeError("Micro-Extend requires non-overlap scheduling")
        if not scheduler.spec_algorithm.is_none():
            raise RuntimeError("Micro-Extend requires speculation NONE")
        if scheduler.pp_group is not None and scheduler.pp_group.world_size != 1:
            raise RuntimeError("Micro-Extend requires PP=1")
        allocator = scheduler.token_to_kv_pool_allocator
        pool = scheduler.req_to_token_pool
        if allocator.page_size > 1 and not hasattr(
            allocator, "full_to_swa_index_mapping"
        ):
            raise NotImplementedError(
                "paged Micro-Extend requires the native FULL-to-SWA page mapping"
            )
        if pool.state_sub_pool is None:
            raise NotImplementedError(
                "Micro-Extend requires a recurrent state sub-pool"
            )
        runtime = req.cognitive_runtime
        mode = MicroExtendMode(operation["mode"])
        prefix = int(req.kv.kv_committed_len)
        sampled = tuple(req.origin_input_ids) + tuple(req.output_ids)
        if len(sampled) != prefix + 1:
            raise RuntimeError(
                f"request cursor mismatch: sampled={len(sampled)} committed={prefix}"
            )
        additions = tuple(int(t) for t in operation.get("token_ids", ()))
        candidate_ids = tuple(int(t) for t in operation.get("candidate_token_ids", ()))
        score_positions = tuple(int(p) for p in operation.get("score_positions", ()))
        if mode is MicroExtendMode.TRANSIENT_PROBE:
            if not additions:
                raise ValueError("Probe requires non-empty token_ids text")
            if not candidate_ids:
                raise ValueError(
                    "Probe requires candidate_token_ids to return conditional probabilities"
                )
        if mode is MicroExtendMode.SEQUENCE_SCORE and not candidate_ids and not score_positions:
            raise ValueError(
                "SequenceScore requires candidate_token_ids or score_positions"
            )
        cursor = RequestTokenCursor(sampled, prefix)
        tx = MicroExtendTransaction.begin(
            mode,
            cursor,
            append_token_ids=additions,
            score_positions=score_positions,
        )
        span = tx.forward_span
        if not span.length:
            raise ValueError("Micro-Extend requires at least one uncached token")
        runtime.raise_if_cancelled()
        if operation.get("failure_point") == "prepare":
            raise RuntimeError("injected failure at Micro-Extend prepare")

        prepared = self._begin_transaction(req, operation)
        try:
            prepared.step = operation["step"]
            if (
                operation.get("mode") == MicroExtendMode.APPEND.value
                or _replay_transient_sampler_history()
            ):
                prepared.sampling_state_batch = self._build_resume_batch(
                    req, stash_pending=False
                )
                prepared.pause_repetition_state = self._repetition_state(
                    prepared.sampling_state_batch.sampling_info
                )
            result = self._prepare_group([prepared])[0]
            if isinstance(result, BaseException):
                raise result
            return {
                "tx": prepared.tx,
                "reservation": prepared.reservation,
                "result": result["result"],
                "forward_batch": result["forward_batch"],
                "sampling_state_batch": prepared.sampling_state_batch,
                "span": prepared.span,
                "prefix": prepared.prefix,
                "created_at": result["created_at"],
                "forward_completed_at": result["forward_completed_at"],
                "input_logprobs": result["input_logprobs"],
                "pause_repetition_state": prepared.pause_repetition_state,
            }
        except BaseException:
            self._release_prepared(prepared)
            raise

    def _sample_resource_peak(self, active_state_slots: int = 0) -> None:
        scheduler = getattr(self, "scheduler", None)
        pool = getattr(scheduler, "req_to_token_pool", None)
        formal_reqs = {
            req.rid: req
            for req in (
                list(getattr(scheduler, "running_reqs", ()))
                + list(getattr(self, "paused", ()))
            )
        }
        running = len(formal_reqs)
        capacity = int(getattr(pool, "_transaction_capacity_in_use", 0))
        rows = int(getattr(pool, "_transaction_rows_in_use", 0))
        peak = getattr(self, "_resource_peak", None)
        if peak is None:
            peak = self._resource_peak = {
                "formal_requests": 0,
                "transaction_capacity": 0,
                "transaction_req_rows": 0,
                "transaction_state_slots": 0,
            }
        peak["formal_requests"] = max(peak["formal_requests"], running)
        peak["transaction_capacity"] = max(peak["transaction_capacity"], capacity)
        peak["transaction_req_rows"] = max(peak["transaction_req_rows"], rows)
        peak["transaction_state_slots"] = max(peak["transaction_state_slots"], active_state_slots)
        if pool is not None:
            state_allocator = getattr(pool, "mamba_allocator", None)
            state_capacity = int(getattr(state_allocator, "size", 0))
            state_available = (
                int(state_allocator.available_size())
                if state_allocator is not None
                else state_capacity
            )
            kv_allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
            snapshot = {
                "formal_requests": running,
                "running_requests": len(getattr(scheduler, "running_reqs", ())),
                "paused_requests": len(getattr(self, "paused", ())),
                "transaction_capacity_in_use": capacity,
                "transaction_req_rows_in_use": rows,
                "req_pool_size": int(getattr(pool, "size", 0)),
                "req_pool_alloc_size": int(getattr(pool, "_alloc_size", 0)),
                "req_pool_available_rows": (
                    int(pool.available_size())
                    if callable(getattr(pool, "available_size", None))
                    else None
                ),
                "mamba_capacity": state_capacity,
                "mamba_active_slots": state_capacity - state_available,
                "transaction_state_slots_in_use": active_state_slots,
                "kv_available_tokens": (
                    int(kv_allocator.available_size())
                    if callable(getattr(kv_allocator, "available_size", None))
                    else None
                ),
                "full_kv_available_tokens": (
                    int(kv_allocator.full_available_size())
                    if callable(getattr(kv_allocator, "full_available_size", None))
                    else None
                ),
                "swa_kv_available_tokens": (
                    int(kv_allocator.swa_available_size())
                    if callable(getattr(kv_allocator, "swa_available_size", None))
                    else None
                ),
                "sampled_monotonic": time.monotonic(),
            }
            score = (capacity, running, rows, active_state_slots)
            old_score = getattr(self, "_resource_snapshot_score", None)
            # Refresh an equal peak as well: the earlier identical maximum may
            # belong to warmup, while a later run must carry its own timestamp
            # and same-instant resource snapshot into the ledger.
            if old_score is None or score >= old_score:
                self._resource_snapshot_score = score
                self._resource_peak_snapshot = snapshot

    def _write_resource_peak(self) -> None:
        if getattr(self, "_resource_peak_written", False) or not getattr(self, "_evidence_path", None):
            return
        try:
            with open(self._evidence_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "event": "resource_peak",
                    **self._resource_peak,
                    **getattr(self, "_resource_peak_snapshot", {}),
                }) + "\n")
                handle.flush()
            self._resource_peak_written = True
        except OSError:
            pass

    def _begin_transaction(self, req, operation: dict) -> _PreparedMicroExtend:
        """Acquire a per-Req reservation without preparing or forwarding a batch."""
        scheduler = self.scheduler
        allocator = scheduler.token_to_kv_pool_allocator
        pool = scheduler.req_to_token_pool
        runtime = req.cognitive_runtime
        mode = MicroExtendMode(operation["mode"])
        prefix = int(req.kv.kv_committed_len)
        sampled = tuple(req.origin_input_ids) + tuple(req.output_ids)
        if len(sampled) != prefix + 1:
            raise RuntimeError(
                f"request cursor mismatch: sampled={len(sampled)} committed={prefix}"
            )
        tx = MicroExtendTransaction.begin(
            mode,
            RequestTokenCursor(sampled, prefix),
            append_token_ids=tuple(int(t) for t in operation.get("token_ids", ())),
            score_positions=tuple(int(p) for p in operation.get("score_positions", ())),
        )
        raw_candidates = tuple(int(t) for t in operation.get("candidate_token_ids", ()))
        if mode is MicroExtendMode.TRANSIENT_PROBE and (
            not tx.forward_token_ids or not raw_candidates
        ):
            raise ValueError("Probe requires token_ids and candidate_token_ids")
        if (
            mode is MicroExtendMode.SEQUENCE_SCORE
            and not raw_candidates
            and not tx.score_positions
        ):
            raise ValueError("SequenceScore requires candidate_token_ids or score_positions")
        span = tx.forward_span
        if not span.length:
            raise ValueError("Micro-Extend requires at least one uncached token")
        runtime.raise_if_cancelled()
        if operation.get("failure_point") == "prepare":
            raise RuntimeError("injected failure at Micro-Extend prepare")
        raw_scores = mode is not MicroExtendMode.APPEND
        temp_req = self._build_temp_req(req, tx, raw_scores)
        storage = kv_storage_of(pool, allocator)
        reservation = TemporaryKVReservation.begin(
            live_req=req,
            temp_req=temp_req,
            storage=storage,
            state_sub_pool=pool.state_sub_pool,
            prefix_len=span.start,
            planned_stop=span.stop,
            window_evicted_seqlens=self._claimed_window_cursors(req, span.stop),
            window_evict_floor=req.kv.window_evict_floor,
        )
        tx.own(reservation.release)
        self._sample_resource_peak(
            1 if reservation.temp_req.kv.mamba_pool_idx is not None else 0
        )
        state_slots = 1 if reservation.temp_req.kv.mamba_pool_idx is not None else 0
        if reservation.temp_req.kv.mamba_ping_pong_track_buffer is not None:
            state_slots += int(reservation.temp_req.kv.mamba_ping_pong_track_buffer.numel())
        self._sample_resource_peak(state_slots)
        return _PreparedMicroExtend(
            req=req,
            step=operation.get("step"),
            operation=operation,
            tx=tx,
            temp_req=temp_req,
            reservation=reservation,
            span=span,
            prefix=prefix,
            sampling_state_batch=None,
            pause_repetition_state=None,
            formal_token_ids=sampled,
            sampling_params=self._sampling_snapshot(req),
            created_at=time.monotonic(),
        )

    def _release_prepared(self, prepared: _PreparedMicroExtend) -> None:
        errors = []
        try:
            if prepared.tx.state.name == "OPEN":
                prepared.tx.discard()
            else:
                prepared.reservation.release()
        except BaseException as exc:
            errors.append(exc)
        if prepared.sampling_state_batch is not None:
            try:
                self._release_sampling_state(prepared.sampling_state_batch)
            except BaseException as exc:
                errors.append(exc)
            prepared.sampling_state_batch = None
        if errors:
            raise ExceptionGroup("Micro-Extend batch cleanup failed", errors)

    def _prepare_group(self, prepared_rows: list[_PreparedMicroExtend]) -> list[dict]:
        """Run one native ScheduleBatch Prepare and one GPU forward for rows."""
        scheduler = self.scheduler
        worker = scheduler.tp_worker
        model_runner = worker.model_runner
        batch = None
        timing_path = os.environ.get(_STAGE_TIMING_ENV)
        stage_total_started = time.monotonic_ns()
        stage_started = stage_total_started
        stage_times = {}
        profile_started = False
        profile_start_overhead_ms = 0.0
        profile_stop_overhead_ms = 0.0
        profile_min_history = int(os.environ.get(_CUDA_PROFILE_HISTORY_ENV, "0"))
        profile_forward = (
            profile_min_history > 0
            and not getattr(self, "_p01_cuda_profile_captured", False)
            and len(prepared_rows) == 8
            and sum(len(row.req.output_ids) - 1 for row in prepared_rows)
            >= profile_min_history * len(prepared_rows)
        )
        torch_profile_file = os.environ.get(_TORCH_PROFILE_FILE_ENV)
        torch_profile_min_history = int(
            os.environ.get(_TORCH_PROFILE_MIN_HISTORY_ENV, "128")
        )
        profile_torch_forward = (
            bool(torch_profile_file)
            and not getattr(self, "_e067_torch_profile_captured", False)
            and len(prepared_rows) == 8
            and all(row.span.length == 2 for row in prepared_rows)
            and all(
                row.operation.get("mode") == MicroExtendMode.TRANSIENT_PROBE.value
                for row in prepared_rows
            )
            and min(len(row.req.output_ids) - 1 for row in prepared_rows)
            >= torch_profile_min_history
        )
        torch_profiler = None
        torch_profile_started = False
        torch_profile_start_ns = 0
        nvtx_started = False

        def mark_stage(name):
            nonlocal stage_started
            now = time.monotonic_ns()
            stage_times[name] = (now - stage_started) / 1e6
            stage_started = now

        def write_stage_timing(status, batch_size=None):
            if not timing_path:
                return
            try:
                record = {
                    "event": "micro_extend_stage_timing",
                    "status": status,
                    "forward_batch_id": prepared_rows[0].operation.get(
                        "_execution_batch_id"
                    ),
                    "members": [
                        {
                            "rid": row.req.rid,
                            "operation_id": row.operation.get("operation_id"),
                            "mode": row.operation.get("mode"),
                            "formal_history_tokens": max(0, len(row.req.output_ids) - 1),
                            "forward_span_tokens": row.span.length,
                        }
                        for row in prepared_rows
                    ],
                    "batch_size": batch_size,
                    "cuda_profile_range": profile_forward,
                    "started_monotonic_ns": stage_total_started,
                    "recorded_monotonic_ns": time.monotonic_ns(),
                    "profile_start_overhead_ms": profile_start_overhead_ms,
                    "profile_stop_overhead_ms": profile_stop_overhead_ms,
                    "stages_ms": stage_times,
                    "stage_total_ms": (
                        time.monotonic_ns() - stage_total_started
                    ) / 1e6,
                }
                path = os.path.abspath(timing_path)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            except Exception:
                logger.warning(
                    "Failed to write Micro-Extend stage timing for %s",
                    prepared_rows[0].operation.get("_execution_batch_id"),
                    exc_info=True,
                )

        try:
            if profile_forward:
                profile_control_started = time.monotonic_ns()
                torch.cuda.profiler.start()
                profile_start_overhead_ms = (
                    time.monotonic_ns() - profile_control_started
                ) / 1e6
                stage_times["cuda_profiler_start_overhead_ms"] = profile_start_overhead_ms
                stage_started = time.monotonic_ns()
                profile_started = True
                torch.cuda.nvtx.range_push(
                    "e067.micro_extend.batch:"
                    + str(prepared_rows[0].operation.get("_execution_batch_id"))
                )
                nvtx_started = True
            batch = self._build_batch([row.temp_req for row in prepared_rows])
            if batch.multimodal_inputs is None:
                batch.multimodal_inputs = [None] * len(prepared_rows)
            # Adopt ownership immediately after native allocation returns. If
            # prepare_for_extend raised after binding a row, release() uses the
            # row's real kv_allocated_len and table contents instead of planned
            # span metadata.
            row_starts = [0]
            for extend_len in batch.extend_lens:
                row_starts.append(row_starts[-1] + int(extend_len))
            if len(row_starts) != len(prepared_rows) + 1:
                raise RuntimeError("native Extend row length count mismatch")
            if batch.out_cache_loc.numel() != row_starts[-1]:
                raise RuntimeError("native Extend out_cache_loc length mismatch")
            for index, row in enumerate(prepared_rows):
                start = row_starts[index]
                stop = row_starts[index + 1]
                if stop - start != row.span.length:
                    raise RuntimeError("native Extend row length differs from transaction span")
                row.reservation.adopt_suffix(batch.out_cache_loc[start:stop], row.span)
            for row, req_pool_idx in zip(
                prepared_rows, batch.req_pool_indices_cpu.tolist()
            ):
                if int(req_pool_idx) != row.reservation.row:
                    raise RuntimeError(
                        "prepared Req row changed: "
                        f"{req_pool_idx} != {row.reservation.row}"
                    )
            mark_stage("native_prepare_and_reservation_adopt")
            for row in prepared_rows:
                if (
                    (
                        row.operation.get("mode") == MicroExtendMode.APPEND.value
                        or _replay_transient_sampler_history()
                    )
                    and row.sampling_state_batch is None
                ):
                    sampler_build_started = time.monotonic_ns()
                    row.sampling_state_batch = self._build_resume_batch(
                        row.req, stash_pending=False
                    )
                    if timing_path:
                        stage_times["per_row_resume_sampler_build_ms"] = (
                            stage_times.get("per_row_resume_sampler_build_ms", 0.0)
                            + (time.monotonic_ns() - sampler_build_started) / 1e6
                        )
                    row.pause_repetition_state = self._repetition_state(
                        row.sampling_state_batch.sampling_info
                    )
            for temp_req, row in zip(batch.reqs, prepared_rows):
                temp_req.tokenizer = row.req.tokenizer
            batch.return_logprob = True
            batch.top_logprobs_nums = [0] * len(prepared_rows)
            batch.token_ids_logprobs = [None] * len(prepared_rows)
            self._release_sampling_state(batch)
            batch.sampling_info = self._build_sampling_info(
                batch, prepared_rows, timing=stage_times if timing_path else None
            )
            mark_stage("sampling_state_prepare")
            scheduler.resolve_forward_inputs(batch, scheduler.future_map)
            for row in prepared_rows:
                row.req.cognitive_runtime.raise_if_cancelled()
                if row.operation.get("failure_point") in {"prepare", "forward"}:
                    raise RuntimeError(
                        f"injected cognitive runtime failure at {row.operation['failure_point']}"
                    )
                delay = row.operation.get("cancel_after_ms")
                if delay is not None:
                    self._inject_cancel_after(row.req, delay)
            from sglang.srt.model_executor.forward_batch_info import ForwardBatch

            forward_batch = ForwardBatch.init_new(
                batch, model_runner, return_hidden_states_before_norm=False
            )
            # Optional M01 TileLang selector: ordinary prefill stays on Triton
            # when SGLANG_TL_PREFILL_MICRO_EXTEND_ONLY=1. This tag only marks
            # the transaction's native Scheduler -> TPWorker ForwardBatch.
            forward_batch._e067_micro_extend_transaction = True
            forward_batch._e067_micro_extend_forward_id = prepared_rows[
                0
            ].operation.get("_execution_batch_id")
            forward_batch._e067_micro_extend_modes = tuple(
                row.operation.get("mode") for row in prepared_rows
            )
            forward_batch._e067_micro_extend_span_lengths = tuple(
                row.span.length for row in prepared_rows
            )
            batch._e067_micro_extend_transaction = True
            batch._e067_micro_extend_forward_id = (
                forward_batch._e067_micro_extend_forward_id
            )
            batch._e067_micro_extend_modes = (
                forward_batch._e067_micro_extend_modes
            )
            batch._e067_micro_extend_span_lengths = (
                forward_batch._e067_micro_extend_span_lengths
            )
            geometry = self._compute_extend_geometry(
                forward_batch, batch, len(prepared_rows)
            )
            mark_stage("forward_batch_and_geometry")
            started = time.monotonic()
            if profile_forward:
                torch.cuda.nvtx.range_push("e067.micro_extend.tp_worker_forward")
            attention_backend = model_runner.attn_backend
            previous_e067_forward_id = getattr(
                attention_backend, "_e067_micro_extend_forward_id", None
            )
            attention_backend._e067_micro_extend_forward_id = (
                forward_batch._e067_micro_extend_forward_id
            )
            from sglang.srt.managers.micro_extend_context import (
                set_current_micro_extend_forward_id,
            )

            previous_scope_forward_id = set_current_micro_extend_forward_id(
                forward_batch._e067_micro_extend_forward_id
            )
            try:
                with scheduler._forward_isolation(batch, overlap=False):
                    if profile_torch_forward:
                        torch_profiler = torch.profiler.profile(
                            activities=[
                                torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA,
                            ],
                            record_shapes=False,
                            profile_memory=False,
                            with_stack=False,
                        )
                        torch_profile_start_ns = time.monotonic_ns()
                        torch_profiler.start()
                        torch_profile_started = True
                        with torch.profiler.record_function(
                            "e067.micro_extend.tp_worker_forward_generation"
                        ):
                            result = worker.forward_batch_generation(
                                batch, is_verify=True
                            )
                    else:
                        result = worker.forward_batch_generation(batch, is_verify=True)
            finally:
                set_current_micro_extend_forward_id(previous_scope_forward_id)
                attention_backend._e067_micro_extend_forward_id = (
                    previous_e067_forward_id
                )
                if profile_forward:
                    torch.cuda.nvtx.range_pop()
            mark_stage("forward_host_enqueue")
            if result.copy_done is not None:
                if profile_forward:
                    torch.cuda.nvtx.range_push("e067.micro_extend.copy_done_synchronize")
                try:
                    result.copy_done.synchronize()
                finally:
                    if profile_forward:
                        torch.cuda.nvtx.range_pop()
            mark_stage("copy_done_wait")
            if profile_forward:
                torch.cuda.nvtx.range_push("e067.micro_extend.cuda_synchronize")
            try:
                torch.cuda.synchronize(model_runner.device)
            finally:
                if profile_forward:
                    torch.cuda.nvtx.range_pop()
            mark_stage("cuda_synchronize_wait")
            completed = time.monotonic()
            for row in prepared_rows:
                row.req.cognitive_runtime.raise_if_cancelled()
            outputs = []
            for index, row in enumerate(prepared_rows):
                try:
                    profile_on = self._resume_profile_enabled()
                    slice_started_ns = time.monotonic_ns() if profile_on else 0
                    row_result = self._slice_batch_result(result, geometry, index)
                    row_forward_batch = self._slice_forward_batch(
                        forward_batch, batch, row, index, geometry
                    )
                    slice_done_ns = time.monotonic_ns() if profile_on else 0
                    span_started_ns = slice_done_ns
                    span_logprobs = self._span_logprobs(row_result)
                    if profile_on:
                        span_done_ns = time.monotonic_ns()
                        self._record_resume_profile(
                            prepared_rows[0].operation.get("_execution_batch_id"),
                            row.req,
                            row.operation.get("operation_id"),
                            {
                                "forward_result_and_forward_batch_slice": (
                                    slice_done_ns - slice_started_ns
                                ),
                                "span_logprobs": span_done_ns - span_started_ns,
                            },
                        )
                    outputs.append({
                        "tx": row.tx,
                        "reservation": row.reservation,
                        "result": row_result,
                        "forward_batch": row_forward_batch,
                        "sampling_state_batch": row.sampling_state_batch,
                        "span": row.span,
                        "prefix": row.prefix,
                        "created_at": started,
                        "forward_completed_at": completed,
                        "input_logprobs": span_logprobs,
                    })
                except BaseException as exc:
                    outputs.append(exc)
            mark_stage("row_result_and_forward_batch_slice")
            if torch_profile_started:
                torch_profile_started = False
                self._e067_torch_profile_captured = True
                try:
                    torch_profiler.stop()
                    profile_wall_ms = (
                        time.monotonic_ns() - torch_profile_start_ns
                    ) / 1e6
                    profile_path = os.path.abspath(torch_profile_file)
                    os.makedirs(os.path.dirname(profile_path), exist_ok=True)
                    torch_profiler.export_chrome_trace(profile_path)
                    averages = sorted(
                        torch_profiler.key_averages(),
                        key=lambda item: item.self_cpu_time_total,
                        reverse=True,
                    )
                    summary = {
                        "forward_batch_id": prepared_rows[0].operation.get(
                            "_execution_batch_id"
                        ),
                        "members": [
                            {
                                "rid": row.req.rid,
                                "operation_id": row.operation.get("operation_id"),
                                "mode": row.operation.get("mode"),
                                "formal_history_tokens": max(
                                    0, len(row.req.output_ids) - 1
                                ),
                                "forward_span_tokens": row.span.length,
                            }
                            for row in prepared_rows
                        ],
                        "batch_size": len(prepared_rows),
                        "profiled_wall_ms": profile_wall_ms,
                        "trace_file": profile_path,
                        "activities": ["CPU", "CUDA"],
                        "record_shapes": False,
                        "with_stack": False,
                        "top_cpu_operators": [
                            {
                                "key": item.key,
                                "count": item.count,
                                "self_cpu_time_total_us": item.self_cpu_time_total,
                                "cpu_time_total_us": item.cpu_time_total,
                                "self_cuda_time_total_us": getattr(
                                    item, "self_cuda_time_total", None
                                ),
                            }
                            for item in averages[:60]
                        ],
                    }
                    summary_path = (
                        os.path.splitext(profile_path)[0] + ".summary.json"
                    )
                    with open(summary_path, "w", encoding="utf-8") as stream:
                        json.dump(summary, stream, indent=2)
                        stream.write("\n")
                except Exception:
                    logger.warning(
                        "Failed to export one-shot E067 Torch profile",
                        exc_info=True,
                    )
            if nvtx_started:
                torch.cuda.nvtx.range_pop()
                nvtx_started = False
            if profile_started:
                profile_control_started = time.monotonic_ns()
                torch.cuda.profiler.stop()
                profile_stop_overhead_ms = (
                    time.monotonic_ns() - profile_control_started
                ) / 1e6
                stage_times["cuda_profiler_stop_overhead_ms"] = profile_stop_overhead_ms
                profile_started = False
                self._p01_cuda_profile_captured = True
            write_stage_timing("ok", geometry.batch_size)
            return outputs
        except BaseException as forward_error:
            if nvtx_started:
                try:
                    torch.cuda.nvtx.range_pop()
                except BaseException:
                    logger.exception("Failed to close the P02 NVTX range")
            if profile_started:
                try:
                    torch.cuda.profiler.stop()
                except BaseException:
                    logger.exception("Failed to stop the P01 CUDA capture range")
            if torch_profile_started:
                try:
                    torch_profiler.stop()
                    torch_profiler.export_chrome_trace(
                        os.path.abspath(torch_profile_file)
                    )
                except BaseException:
                    logger.exception("Failed to close/export E067 Torch profile")
            mark_stage("failed_prepare_forward_or_slice")
            write_stage_timing("error", None if batch is None else len(batch.reqs))
            cleanup_errors = []
            for row in prepared_rows:
                try:
                    self._release_prepared(row)
                except BaseException as exc:
                    cleanup_errors.append(exc)
                finally:
                    if row.sampling_state_batch is not None:
                        row.sampling_state_batch.sampling_info.penalizer_orchestrator = None
            try:
                self._release_sampling_state(batch)
            except BaseException as exc:
                cleanup_errors.append(exc)
            if batch is not None:
                for req in batch.reqs:
                    if req.kv.mamba_cow_src_index is not None:
                        req.kv.mamba_cow_src_index = None
                    req.kv.mamba_needs_clear = False
            if cleanup_errors:
                raise ExceptionGroup(
                    "Micro-Extend grouped forward and cleanup failed",
                    [forward_error, *cleanup_errors],
                ) from forward_error
            raise

    @staticmethod
    def _build_sampling_info(batch, prepared_rows, *, timing=None):
        """Build standard per-row sampler state from the final batch."""
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

        started = time.monotonic_ns() if timing is not None else 0
        info = SamplingBatchInfo.from_schedule_batch(batch, batch.model_config.vocab_size)
        if timing is not None:
            timing["batched_sampling_info_construct_ms"] = (
                time.monotonic_ns() - started
            ) / 1e6
            started = time.monotonic_ns()
        orchestrator = info.penalizer_orchestrator
        history_tokens = 0
        history_updates = 0
        prepared_penalizers = set()
        for index, row in enumerate(prepared_rows):
            # Verify forwards return logits/logprobs without sampling. Append's
            # post-Commit sampler lives in row.sampling_state_batch, while
            # Probe/SequenceScore discard; this batch-local history has no
            # consumer for any operation mode.
            if not _replay_transient_sampler_history():
                continue
            history = tuple(int(token) for token in row.req.output_ids[:-1])
            history_tokens += len(history)
            if orchestrator is None:
                continue
            for token_id in history:
                token = int(token_id)
                for kind, penalizer in orchestrator.penalizers.items():
                    if not penalizer.is_prepared():
                        continue
                    name = kind.__name__
                    prepared_penalizers.add(name)
                    history_updates += 1
                    if name == "BatchedRepetitionPenalizer":
                        penalizer.cumulated_repetition_penalties[index, token] = (
                            penalizer.repetition_penalties[index, 0]
                        )
                    elif name == "BatchedFrequencyPenalizer":
                        penalizer.cumulated_frequency_penalties[index, token] += (
                            penalizer.frequency_penalties[index, 0]
                        )
                    elif name == "BatchedPresencePenalizer":
                        penalizer.cumulated_presence_penalties[index, token] = (
                            penalizer.presence_penalties[index, 0]
                        )
                    elif name == "BatchedMinNewTokensPenalizer":
                        penalizer.len_output_tokens[index] += 1
        if timing is not None:
            timing["sampling_history_replay_ms"] = (
                time.monotonic_ns() - started
            ) / 1e6
            timing["sampling_history_tokens_replayed"] = history_tokens
            timing["sampling_history_penalizer_updates"] = history_updates
            timing["sampling_prepared_penalizers"] = sorted(prepared_penalizers)
        return info

    @staticmethod
    def _compute_extend_geometry(forward_batch, batch, expected_batch_size: int) -> _ExtendBatchGeometry:
        """Validate the actual Extend row metadata before slicing any output."""
        batch_size = int(forward_batch.batch_size)
        if batch_size <= 0 or batch_size != expected_batch_size:
            raise RuntimeError(
                f"Micro-Extend batch size mismatch: forward={batch_size} "
                f"expected={expected_batch_size}"
            )

        def int_list(value, name):
            if value is None:
                raise RuntimeError(f"Micro-Extend missing {name}")
            if torch.is_tensor(value):
                if value.ndim != 1 or value.shape[0] != batch_size:
                    raise RuntimeError(
                        f"Micro-Extend {name} shape mismatch: {tuple(value.shape)}"
                    )
                result = [int(x) for x in value.detach().cpu().tolist()]
            else:
                result = [int(x) for x in value]
            if len(result) != batch_size:
                raise RuntimeError(
                    f"Micro-Extend {name} length mismatch: {len(result)} vs {batch_size}"
                )
            return result

        extend_lens = int_list(
            forward_batch.extend_seq_lens_cpu, "extend_seq_lens_cpu"
        )
        prefix_lens = int_list(
            forward_batch.extend_prefix_lens_cpu, "extend_prefix_lens_cpu"
        )
        logprob_starts = int_list(
            forward_batch.extend_logprob_start_lens_cpu,
            "extend_logprob_start_lens_cpu",
        )
        batch_extend_lens = int_list(batch.extend_lens, "batch.extend_lens")
        batch_prefix_lens = int_list(batch.prefix_lens, "batch.prefix_lens")
        if batch_extend_lens != extend_lens:
            raise RuntimeError(
                "Micro-Extend batch.extend_lens differs from forward metadata"
            )
        if batch_prefix_lens != prefix_lens:
            raise RuntimeError(
                "Micro-Extend batch.prefix_lens differs from forward metadata"
            )
        for name, tensor in (
            ("extend_seq_lens", forward_batch.extend_seq_lens),
            ("extend_prefix_lens", forward_batch.extend_prefix_lens),
            ("extend_start_loc", forward_batch.extend_start_loc),
        ):
            if (
                not torch.is_tensor(tensor)
                or tensor.ndim != 1
                or tensor.shape[0] != batch_size
            ):
                raise RuntimeError(f"Micro-Extend {name} tensor shape mismatch")
        starts = [
            int(x) for x in forward_batch.extend_start_loc.detach().cpu().tolist()
        ]
        token_starts = []
        token_stops = []
        logprob_offsets = []
        logprob_counts = []
        token_cursor = 0
        logprob_cursor = 0
        for index in range(batch_size):
            extend_len = extend_lens[index]
            prefix_len = prefix_lens[index]
            logprob_start = logprob_starts[index]
            if extend_len <= 0 or prefix_len < 0:
                raise RuntimeError(
                    f"Micro-Extend invalid row geometry at row {index}: "
                    f"extend={extend_len} prefix={prefix_len}"
                )
            if not 0 <= logprob_start <= extend_len:
                raise RuntimeError(
                    f"Micro-Extend invalid logprob start at row {index}: "
                    f"{logprob_start} vs extend {extend_len}"
                )
            if starts[index] != token_cursor:
                raise RuntimeError(
                    f"Micro-Extend extend_start_loc mismatch at row {index}: "
                    f"{starts[index]} vs {token_cursor}"
                )
            token_starts.append(token_cursor)
            token_cursor += extend_len
            token_stops.append(token_cursor)
            count = extend_len - logprob_start
            logprob_offsets.append(logprob_cursor)
            logprob_counts.append(count)
            logprob_cursor += count
        if (
            forward_batch.extend_num_tokens is None
            or int(forward_batch.extend_num_tokens) != token_cursor
        ):
            raise RuntimeError(
                "Micro-Extend extend_num_tokens mismatch: "
                f"{forward_batch.extend_num_tokens} vs {token_cursor}"
            )
        return _ExtendBatchGeometry(
            batch_size=batch_size,
            token_starts=tuple(token_starts),
            token_stops=tuple(token_stops),
            logprob_offsets=tuple(logprob_offsets),
            logprob_counts=tuple(logprob_counts),
            total_input_logprobs=logprob_cursor,
            extend_lens=tuple(extend_lens),
            prefix_lens=tuple(prefix_lens),
            logprob_start_lens=tuple(logprob_starts),
        )

    @staticmethod
    def _slice_forward_batch(
        forward_batch,
        batch,
        row,
        index: int,
        geometry: _ExtendBatchGeometry,
    ):
        import dataclasses

        if geometry.batch_size != int(forward_batch.batch_size):
            raise RuntimeError("Micro-Extend geometry batch size mismatch")
        if not 0 <= index < geometry.batch_size:
            raise RuntimeError(f"Micro-Extend row index out of range: {index}")
        one = row.sampling_state_batch
        operation = getattr(row, "operation", {})
        if operation.get("mode") == MicroExtendMode.APPEND.value:
            if one is None or one.sampling_info is None:
                raise RuntimeError("Micro-Extend Append sampling state is missing")
            row_sampling_info = one.sampling_info
        elif one is not None:
            row_sampling_info = one.sampling_info
        else:
            row_sampling_info = None
        token_start = geometry.token_starts[index]
        token_stop = geometry.token_stops[index]
        total_tokens = geometry.token_stops[-1]
        logprob_offset = geometry.logprob_offsets[index]
        logprob_count = geometry.logprob_counts[index]

        def flat_tensor(name, tensor):
            if (
                not torch.is_tensor(tensor)
                or tensor.ndim != 1
                or tensor.shape[0] != total_tokens
            ):
                shape = tuple(tensor.shape) if torch.is_tensor(tensor) else None
                raise RuntimeError(
                    f"Micro-Extend {name} layout mismatch: {shape} "
                    f"vs [{total_tokens}]"
                )
            return tensor[token_start:token_stop]

        def per_seq_tensor(name, tensor, *, optional=False):
            if tensor is None:
                if optional:
                    return None
                raise RuntimeError(f"Micro-Extend missing {name}")
            if (
                not torch.is_tensor(tensor)
                or tensor.ndim < 1
                or tensor.shape[0] != geometry.batch_size
            ):
                shape = tuple(tensor.shape) if torch.is_tensor(tensor) else None
                raise RuntimeError(
                    f"Micro-Extend {name} layout mismatch: {shape} "
                    f"vs [{geometry.batch_size}]"
                )
            return tensor[index : index + 1]

        def per_seq_list(name, value, *, optional=False):
            if value is None:
                if optional:
                    return None
                raise RuntimeError(f"Micro-Extend missing {name}")
            if len(value) != geometry.batch_size:
                raise RuntimeError(
                    f"Micro-Extend {name} length mismatch: {len(value)} "
                    f"vs {geometry.batch_size}"
                )
            return list(value[index : index + 1])

        def reject_if_present(name):
            value = getattr(forward_batch, name, None)
            if value is not None:
                raise RuntimeError(
                    f"Micro-Extend forward slice does not support {name}"
                )

        for name in (
            "spec_info",
            "beam",
            "input_embeds",
            "replace_embeds",
            "replace_positions",
            "token_type_ids",
            "encoder_lens",
            "encoder_out_cache_loc",
            "mm_token_modalities",
            "ragged_verify_layout",
        ):
            reject_if_present(name)

        input_ids = flat_tensor("input_ids", forward_batch.input_ids)
        positions = flat_tensor("positions", forward_batch.positions)
        out_cache_loc = flat_tensor("out_cache_loc", forward_batch.out_cache_loc)
        origin_out_cache_loc = forward_batch.origin_out_cache_loc
        if origin_out_cache_loc is not None:
            origin_out_cache_loc = flat_tensor(
                "origin_out_cache_loc", origin_out_cache_loc
            )
        seq_lens = per_seq_tensor("seq_lens", forward_batch.seq_lens)
        seq_lens_cpu = per_seq_tensor(
            "seq_lens_cpu", forward_batch.seq_lens_cpu, optional=True
        )
        seq_lens_cpu_value = forward_batch.seq_lens_cpu
        if seq_lens_cpu_value is None:
            seq_lens_sum = int(batch.seq_lens_cpu[index])
        elif torch.is_tensor(seq_lens_cpu_value):
            if seq_lens_cpu_value.ndim != 1 or seq_lens_cpu_value.shape[0] != geometry.batch_size:
                raise RuntimeError("Micro-Extend seq_lens_cpu layout mismatch")
            seq_lens_sum = int(seq_lens_cpu_value[index].item())
        else:
            if len(seq_lens_cpu_value) != geometry.batch_size:
                raise RuntimeError("Micro-Extend seq_lens_cpu length mismatch")
            seq_lens_sum = int(seq_lens_cpu_value[index])

        updates = {
            "sampling_info": row_sampling_info,
            "batch_size": 1,
            "input_ids": input_ids,
            "req_pool_indices": per_seq_tensor(
                "req_pool_indices", forward_batch.req_pool_indices
            ),
            "req_pool_indices_cpu": per_seq_tensor(
                "req_pool_indices_cpu",
                forward_batch.req_pool_indices_cpu,
                optional=True,
            ),
            "seq_lens": seq_lens,
            "seq_lens_cpu": seq_lens_cpu,
            "seq_lens_sum": seq_lens_sum,
            "orig_seq_lens": per_seq_tensor(
                "orig_seq_lens", forward_batch.orig_seq_lens, optional=True
            ),
            "positions": positions,
            "out_cache_loc": out_cache_loc,
            "origin_out_cache_loc": origin_out_cache_loc,
            "extend_num_tokens": token_stop - token_start,
            "extend_seq_lens": per_seq_tensor(
                "extend_seq_lens", forward_batch.extend_seq_lens
            ),
            "extend_prefix_lens": per_seq_tensor(
                "extend_prefix_lens", forward_batch.extend_prefix_lens
            ),
            "extend_start_loc": torch.zeros(
                1,
                dtype=forward_batch.extend_start_loc.dtype,
                device=forward_batch.extend_start_loc.device,
            ),
            "extend_prefix_lens_cpu": [int(geometry.prefix_lens[index])],
            "extend_seq_lens_cpu": [int(geometry.extend_lens[index])],
            "extend_logprob_start_lens_cpu": [
                int(geometry.logprob_start_lens[index])
            ],
            "return_logprob": False,
            "top_logprobs_nums": [0],
            "token_ids_logprobs": [None],
            "rids": [row.req.rid],
        }
        if forward_batch.extend_input_logprob_token_ids_gpu is not None:
            values = forward_batch.extend_input_logprob_token_ids_gpu
            if (
                not torch.is_tensor(values)
                or values.ndim != 1
                or values.shape[0] != geometry.total_input_logprobs
            ):
                raise RuntimeError(
                    "Micro-Extend extend_input_logprob_token_ids_gpu layout mismatch"
                )
            updates["extend_input_logprob_token_ids_gpu"] = values[
                logprob_offset : logprob_offset + logprob_count
            ]
        for name in (
            "lora_ids",
            "mm_inputs",
            "watermark_prompt_tail_ids",
            "watermark_context_hash_history",
            "extend_is_final_cpu",
        ):
            value = getattr(forward_batch, name, None)
            if value is not None:
                updates[name] = per_seq_list(name, value)
        for name in (
            "mamba_track_indices",
            "mamba_track_mask",
            "mamba_track_seqlens",
            "mamba_cow_src_indices",
            "mamba_cow_dst_indices",
            "mamba_clear_indices",
        ):
            value = getattr(forward_batch, name, None)
            if value is not None:
                updates[name] = per_seq_tensor(name, value)
        for name in ("mamba_prefill_track_mask_cpu", "mamba_track_seqlens_cpu"):
            value = getattr(forward_batch, name, None)
            if value is not None:
                updates[name] = per_seq_list(name, value)
        updates["attention_kv_len_lower_bound"] = None
        return dataclasses.replace(forward_batch, **updates)

    @staticmethod
    def _slice_batch_result(result, geometry: _ExtendBatchGeometry, row: int):
        import dataclasses

        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        if not 0 <= row < geometry.batch_size:
            raise RuntimeError(f"Micro-Extend result row out of range: {row}")
        logits = result.logits_output
        if not isinstance(logits, LogitsProcessorOutput):
            raise RuntimeError("Micro-Extend expected LogitsProcessorOutput")
        if getattr(logits, "input_logprobs_copy_done", None) is not None:
            logits.finalize_input_logprobs()

        unsupported = (
            "hidden_states",
            "hidden_states_token_indices",
            "next_token_logits_vocab_shard",
            "last_hidden_states",
            "sampling_mask_output",
            "full_logits",
            "beam",
            "beam_normalizer",
            "customized_info",
            "mm_input_embeds",
            "auxiliary_device_output",
        )
        for name in unsupported:
            if getattr(logits, name, None) is not None:
                raise RuntimeError(
                    f"Micro-Extend result slice does not support {name}"
                )

        next_logits = logits.next_token_logits
        if next_logits is not None:
            if not torch.is_tensor(next_logits) or next_logits.ndim != 2:
                raise RuntimeError("LogitsProcessor next_token_logits must be [batch, vocab]")
            if next_logits.shape[0] != geometry.batch_size:
                raise RuntimeError(
                    "LogitsProcessor next_token_logits row count mismatch: "
                    f"{next_logits.shape[0]} vs {geometry.batch_size}"
                )
            next_logits = next_logits[row : row + 1]

        next_token_logprobs = logits.next_token_logprobs
        if next_token_logprobs is not None:
            if (
                not torch.is_tensor(next_token_logprobs)
                or next_token_logprobs.ndim < 1
                or next_token_logprobs.shape[0] != geometry.batch_size
            ):
                raise RuntimeError(
                    "LogitsProcessor next_token_logprobs row count mismatch"
                )
            next_token_logprobs = next_token_logprobs[row : row + 1]

        input_values = logits.input_token_logprobs
        if geometry.total_input_logprobs:
            if input_values is None:
                raise RuntimeError(
                    "Micro-Extend expected input_token_logprobs but none were returned"
                )
            if not torch.is_tensor(input_values) or input_values.ndim != 1:
                raise RuntimeError(
                    "LogitsProcessor input_token_logprobs must be a flat tensor"
                )
            if input_values.numel() != geometry.total_input_logprobs:
                raise RuntimeError(
                    "LogitsProcessor input_token_logprobs length mismatch: "
                    f"{input_values.numel()} vs {geometry.total_input_logprobs}"
                )
            offset = geometry.logprob_offsets[row]
            count = geometry.logprob_counts[row]
            sliced_input_values = input_values[offset : offset + count]
        else:
            if input_values is not None:
                if (
                    not torch.is_tensor(input_values)
                    or input_values.ndim != 1
                    or input_values.numel() != 0
                ):
                    raise RuntimeError(
                        "LogitsProcessor unexpected non-empty input_token_logprobs"
                    )
                sliced_input_values = input_values[0:0]
            else:
                sliced_input_values = None

        def slice_sequence_field(name, value):
            if value is None:
                return None
            if torch.is_tensor(value):
                if value.ndim < 1 or value.shape[0] != geometry.batch_size:
                    raise RuntimeError(
                        f"LogitsProcessor {name} row count mismatch"
                    )
                return value[row : row + 1]
            if isinstance(value, (list, tuple)):
                if len(value) != geometry.batch_size:
                    raise RuntimeError(
                        f"LogitsProcessor {name} row count mismatch"
                    )
                return list(value[row : row + 1])
            raise RuntimeError(
                f"LogitsProcessor {name} has unsupported layout: {type(value).__name__}"
            )

        values = {
            "next_token_logits": next_logits,
            "next_token_logprobs": next_token_logprobs,
            "input_token_logprobs": sliced_input_values,
        }
        for name in (
            "next_token_top_logprobs_val",
            "next_token_top_logprobs_idx",
            "next_token_token_ids_logprobs_val",
            "next_token_token_ids_logprobs_idx",
            "next_token_sampling_mask_idx",
            "next_token_sampling_logprobs",
            "next_token_sampling_mask_status",
            "input_top_logprobs_val",
            "input_top_logprobs_idx",
            "input_token_ids_logprobs_val",
            "input_token_ids_logprobs_idx",
        ):
            value = getattr(logits, name)
            if value is not None:
                values[name] = slice_sequence_field(name, value)
        sliced_logits = dataclasses.replace(logits, **values)
        return dataclasses.replace(result, logits_output=sliced_logits)

    def _claimed_window_cursors(self, req, stop: int) -> dict[str, int]:
        """Window cursors that make the transaction's extend evict nothing.

        The private row shares the live request's prefix window ids read-only;
        letting the native window eviction run over it would free slots the
        live request still owns (and free them twice once the live request
        advances). Claiming every position but the last window per sub-pool
        makes ``retire_window`` return before it frees anything, so the suffix
        allocation is the only window work this forward does.
        """
        cursors = dict(req.kv.window_evicted_seqlens)
        for sub_pool, window, _floor in self.scheduler.tree_cache.window_retention(req):
            cursors[sub_pool] = max(cursors.get(sub_pool, 0), stop - window)
        return cursors

    @staticmethod
    def _span_logprobs(result) -> Optional[list[float]]:
        output = getattr(result, "logits_output", None)
        values = getattr(output, "input_token_logprobs", None)
        if values is None:
            return None
        return [float(v) for v in values.detach().float().cpu().tolist()]

    def _build_temp_req(self, req, tx: MicroExtendTransaction, raw_scores: bool):
        from array import array

        from sglang.srt.managers.schedule_batch import Req

        candidate = array("q", tx.candidate_token_ids)
        params = copy.copy(req.sampling_params)
        # Probe/Score forwards compute logprobs only (the v1.0 prefill-only
        # contract); Append samples one token with the request's own params.
        params.max_new_tokens = 0 if raw_scores else 1
        temp = Req(
            rid=req.rid,
            origin_input_text=None,
            origin_input_ids=candidate,
            origin_input_ids_unpadded=candidate,
            sampling_params=params,
            return_logprob=raw_scores,
            top_logprobs_num=0,
            token_ids_logprob=None,
            return_sampling_mask=False,
            stream=False,
            lora_id=req.lora_id,
            eos_token_ids=req.eos_token_ids,
            require_reasoning=False,
            vocab_size=req.vocab_size,
            time_stats=None,
        )
        temp.refresh_fill_ids()
        temp.tokenizer = req.tokenizer
        temp.prefix_len = tx.forward_span.start
        temp.extend_end = tx.forward_span.stop
        # Both modes request the span's causal token logprobs: Append needs
        # them for the teacher-forcing oracle, Probe/Score read them directly.
        temp.return_logprob = True
        temp.logprob_start_len = tx.forward_span.start
        temp._micro_extend_transaction = True
        temp.multimodal_inputs = None
        temp.input_embeds = None
        temp.positional_embed_overrides = None
        temp.grammar = None
        # The transaction owns its KV: no tree prefix, no session record.
        temp.kv.cache_protected_len = 0
        temp.retracted_stain = True
        temp._cache_breakdown_computed = True
        return temp

    def _build_batch(self, temp_req):
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        scheduler = self.scheduler
        reqs = temp_req if isinstance(temp_req, list) else [temp_req]
        for req in reqs:
            req.tokenizer = req.tokenizer or next(
                (live.tokenizer for live in self.scheduler.running_reqs if live.rid == req.rid),
                None,
            )
        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=scheduler.req_to_token_pool,
            token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
            tree_cache=scheduler.tree_cache,
            model_config=scheduler.model_config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        batch.prepare_for_extend()
        return batch

    def _inject_cancel_after(self, req, cancel_after_ms: int) -> None:
        def inject_cancel():
            time.sleep(cancel_after_ms / 1000.0)
            req.cognitive_runtime.request_cancel(
                "injected cancellation during GPU forward"
            )

        threading.Thread(target=inject_cancel, daemon=True).start()

    # -- decisions --

    def _decide(
        self,
        transaction: PendingCognitiveTransaction,
        *,
        defer_resume: bool = False,
    ):
        req = transaction.req
        runtime = req.cognitive_runtime
        step = transaction.step
        operation = transaction.operation
        if step.failure_point == "score_readout":
            raise RuntimeError("injected failure at Micro-Extend score readout")
        if operation.get("cancel_at") == "readout":
            runtime.request_cancel("injected cancellation at Readout")
        runtime.raise_if_cancelled()
        expected_repetition_state = transaction.pause_repetition_state
        pending_token = int(req.output_ids[-1]) if req.output_ids else None
        if operation["mode"] == MicroExtendMode.APPEND.value:
            if step.failure_point == "append_commit":
                raise RuntimeError("injected failure at Append Commit")
            if operation.get("cancel_at") == "commit":
                runtime.request_cancel("injected cancellation at Append Commit")
                self._abort_transaction(
                    transaction,
                    runtime.cancel_reason or "request cancelled",
                    decision="cancelled",
                )
                return
            result = transaction.result
            additions = tuple(operation.get("token_ids", ()))
            req.output_ids.extend(additions)
            req.refresh_fill_ids()
            req.already_computed = req.extend_end = transaction.span.stop
            # The append forward computed the previous pending token, but the
            # committed input ids become formal penalty history here, after
            # the transaction commits. The native decode batch has already
            # accumulated all but its trailing pending token; incorporate that
            # token once before the append's terminal logits are sampled.
            committed_for_sampling = (
                (() if pending_token is None else (pending_token,)) + additions
            )
            sampling_info = transaction.forward_batch.sampling_info
            self._cumulate_penalty_tokens(
                sampling_info,
                committed_for_sampling,
                float(req.sampling_params.repetition_penalty),
            )
            existing_outputs = (
                tuple(int(token) for token in req.output_ids[: -len(additions)])
                if additions
                else tuple(int(token) for token in req.output_ids)
            )
            expected_history = existing_outputs + additions
            self._assert_repetition_state(
                sampling_info,
                expected_history,
                req.sampling_params.repetition_penalty,
            )
            transaction.committed_penalty_history = expected_history
            transaction.committed_repetition_state = self._repetition_state(sampling_info)
            expected_repetition_state = transaction.committed_repetition_state
            try:
                next_tokens = self.scheduler.tp_worker.model_runner.sample(
                    transaction.result.logits_output, transaction.forward_batch
                )
            finally:
                self._release_sampling_state(transaction.sampling_state_batch)
            token_id = int(next_tokens[0].item())
            pending_token = token_id
            transaction.pending_token_after_commit = token_id
            req.output_ids.append(token_id)
            req.refresh_fill_ids()
            runtime.appended_tokens.extend(additions)
            runtime.operation_seq += 1
            self._publish_result(
                transaction,
                {
                    "operation_id": step.operation_id,
                    "mode": step.mode,
                    "result": None,
                    "score_positions": None,
                },
                "commit",
            )
            candidate = tuple(transaction.formal_token_ids) + additions
            self._capture(transaction, "commit", snapshot_stage="before_transfer")
            transaction.tx.commit(
                lambda _candidate, span: self._promote(
                    req, transaction, candidate, span
                )
            )
            self._capture(transaction, "commit", snapshot_stage="after_transfer")
            runtime.record(req, f"append_commit:{runtime.operation_seq}")
        else:
            if step.failure_point == "probe_discard":
                self._discard(transaction, "failure")
                raise RuntimeError("injected failure at Probe Discard")
            if operation.get("cancel_at") == "discard":
                runtime.request_cancel("injected cancellation at Probe Discard")
                self._abort_transaction(
                    transaction,
                    runtime.cancel_reason or "request cancelled",
                    decision="cancelled",
                )
                return
            scores = self._read_scores(transaction)
            self._discard(transaction, "discard")
            self._release_sampling_state(transaction.sampling_state_batch)
            if (
                transaction.forward_batch is not None
                and transaction.forward_batch.sampling_info is not None
            ):
                transaction.forward_batch.sampling_info.penalizer_orchestrator = None
            runtime.operation_seq += 1
            self._publish_result(
                transaction,
                {
                    "operation_id": step.operation_id,
                    "mode": step.mode,
                    "result": list(scores),
                    "score_positions": list(operation.get("score_positions", ())),
                },
                "discard",
            )
            runtime.record(req, f"{step.mode}:{step.operation_id}")
        self.pending.pop(req.rid, None)
        runtime.pending_operation = None
        if operation.get("cancel_at") == "resume":
            runtime.request_cancel("injected cancellation at resume")
            self._abort(req, runtime.cancel_reason or "request cancelled")
            return
        if step.failure_point == "decode_resume":
            raise RuntimeError("injected failure at decode_resume")
        runtime.phase = CognitiveReqPhase.DECODE
        if defer_resume:
            return {
                "transaction": transaction,
                "req": req,
                "pending_token": pending_token,
                "expected_repetition_state": expected_repetition_state,
            }
        self._resume(
            req,
            expected_repetition_state=expected_repetition_state,
            pending_token=pending_token,
            profile_transaction=transaction,
        )
        if not self.pending and not self.ready:
            # Append Commit does not pass through _discard, the other terminal
            # path that publishes the same-instant resource high-water record.
            self._write_resource_peak()
        return None

    def _promote(self, req, transaction, candidate, span) -> None:
        transaction.reservation.commit(req=req, span=span)

    def _read_scores(self, transaction: PendingCognitiveTransaction) -> list[float]:
        output = transaction.result.logits_output
        candidate_ids = tuple(transaction.operation.get("candidate_token_ids", ()))
        score_positions = tuple(transaction.operation.get("score_positions", ()))
        profile_on = self._resume_profile_enabled()
        if candidate_ids:
            if output.next_token_logits is None:
                raise RuntimeError(
                    "candidate scoring requires final-position logits"
                )
            log_softmax_started_ns = time.monotonic_ns() if profile_on else 0
            log_probs = torch.log_softmax(output.next_token_logits[-1].float(), dim=-1)
            log_softmax_done_ns = time.monotonic_ns() if profile_on else 0
            scores = [float(log_probs[token_id].item()) for token_id in candidate_ids]
            if profile_on:
                self._record_resume_profile(
                    transaction.operation.get("_execution_batch_id"),
                    transaction.req,
                    transaction.step.operation_id,
                    {
                        "read_scores_log_softmax": (
                            log_softmax_done_ns - log_softmax_started_ns
                        ),
                        "read_scores_candidate_gather_and_item": (
                            time.monotonic_ns() - log_softmax_done_ns
                        ),
                    },
                )
            return scores
        if score_positions:
            if output.input_token_logprobs is None:
                raise RuntimeError(
                    "SequenceScore requested but input logprobs are missing"
                )
            read_started_ns = time.monotonic_ns() if profile_on else 0
            scores = output.input_token_logprobs.detach().float().cpu().tolist()
            selected = [
                float(scores[row])
                for row in sequence_score_rows(
                    transaction.prefix, transaction.span.stop, score_positions
                )
            ]
            if profile_on:
                self._record_resume_profile(
                    transaction.operation.get("_execution_batch_id"),
                    transaction.req,
                    transaction.step.operation_id,
                    {"read_scores_input_logprobs_and_select": time.monotonic_ns() - read_started_ns},
                )
            return selected
        raise RuntimeError("no scoring position was requested")

    def _publish_result(self, transaction, result: dict, decision: str) -> None:
        req = transaction.req
        req.cognitive_operation_results.append(result)
        req.cognitive_runtime.operation_results.append(result)
        self._write_score_inputs(transaction)

    def _discard(self, transaction, decision: str) -> None:
        errors = []
        try:
            self._capture(transaction, decision, snapshot_stage="before_cleanup")
        except BaseException as exc:
            errors.append(exc)
        profile_on = self._resume_profile_enabled()
        release_started_ns = time.monotonic_ns() if profile_on else 0
        try:
            if transaction.reservation is not None:
                transaction.reservation.release()
        except BaseException as exc:
            errors.append(exc)
        if profile_on:
            self._record_resume_profile(
                transaction.operation.get("_execution_batch_id"),
                transaction.req,
                transaction.step.operation_id,
                {"discard_reservation_release": time.monotonic_ns() - release_started_ns},
            )
        try:
            self._capture(transaction, decision, snapshot_stage="after_cleanup")
        except BaseException as exc:
            errors.append(exc)
        sampling_release_started_ns = time.monotonic_ns() if profile_on else 0
        try:
            self._release_sampling_state(transaction.sampling_state_batch)
        except BaseException as exc:
            errors.append(exc)
        if profile_on:
            self._record_resume_profile(
                transaction.operation.get("_execution_batch_id"),
                transaction.req,
                transaction.step.operation_id,
                {"discard_sampling_state_release": time.monotonic_ns() - sampling_release_started_ns},
            )
        if (
            transaction.forward_batch is not None
            and transaction.forward_batch.sampling_info is not None
        ):
            transaction.forward_batch.sampling_info.penalizer_orchestrator = None
        tx_discard_started_ns = time.monotonic_ns() if profile_on else 0
        try:
            if transaction.tx.state.name == "OPEN":
                transaction.tx.discard()
        except BaseException as exc:
            errors.append(exc)
        if profile_on:
            self._record_resume_profile(
                transaction.operation.get("_execution_batch_id"),
                transaction.req,
                transaction.step.operation_id,
                {"discard_transaction": time.monotonic_ns() - tx_discard_started_ns},
            )
        self.pending.pop(transaction.req.rid, None)
        runtime = transaction.req.cognitive_runtime
        runtime.pending_operation = None
        runtime.safe_point_at = time.monotonic()
        if errors:
            raise ExceptionGroup("Micro-Extend Discard cleanup failed", errors)
        if not self.pending and not self.ready:
            self._write_resource_peak()

    def _fail(self, req, exc: BaseException) -> None:
        _raise_if_fatal_resource_error(exc)
        runtime = getattr(req, "cognitive_runtime", None)
        if runtime is None:
            return
        logger.exception("Cognitive runtime operation failed")
        runtime.phase = CognitiveReqPhase.FINALIZING
        runtime.record(req, "operation_error")
        transaction = self.pending.get(req.rid)
        message = (
            f"Cognitive runtime operation failed: {type(exc).__name__}: {exc}\n"
            + traceback.format_exc()
        )
        if transaction is not None:
            self._abort_transaction(transaction, message, decision="failure")
        else:
            self._abort(req, message)

    def _abort_transaction(
        self,
        transaction: PendingCognitiveTransaction,
        message: str,
        *,
        decision: str,
    ) -> None:
        """Release reservation-owned resources before retiring the live req."""
        req = transaction.req
        try:
            self._discard(transaction, decision)
        except BaseException as cleanup_error:
            self._abort(req, message)
            raise cleanup_error
        else:
            self._abort(req, message)

    def abort_request(
        self,
        req,
        *,
        message=None,
        finished_reason=None,
        checkpoint=False,
        decision="aborted",
    ) -> None:
        """Clean a paused reservation before delegating to native request retire."""
        transaction = self.pending.get(req.rid)
        if not hasattr(self, "ready"):
            self.ready = {}
        # Ready requests own no temporary row/state/KV; remove them before the
        # native retirer and never call _begin_transaction for a queued Abort.
        self.ready.pop(req.rid, None)
        try:
            if transaction is not None:
                self._discard(transaction, decision)
        except BaseException as cleanup_error:
            self._retire_aborted_request(
                req, message=message, finished_reason=finished_reason,
                checkpoint=checkpoint,
            )
            raise cleanup_error
        else:
            self._retire_aborted_request(
                req, message=message, finished_reason=finished_reason,
                checkpoint=checkpoint,
            )

    def _retire_aborted_request(
        self, req, *, message, finished_reason, checkpoint
    ) -> None:
        if finished_reason is not None:
            self.scheduler.request_retirer.abort(
                req,
                finished_reason=finished_reason,
                checkpoint=checkpoint,
            )
        elif message is not None:
            self._abort(req, message)
        else:
            self.scheduler.request_retirer.abort(req, checkpoint=checkpoint)

    def _abort(self, req, message: str) -> None:
        """End a request outside a launched step through the native retirer."""
        from sglang.srt.managers.req_types import FINISH_ABORT

        if req.finished():
            return
        self.scheduler.request_retirer.abort(req, reason=FINISH_ABORT(message))

    # -- pause / resume --

    def _pause(self, req, batch) -> None:
        scheduler = self.scheduler
        seen = set()
        for target in (batch, scheduler.running_batch, scheduler.cur_batch_for_debug):
            if target is None or id(target) in seen:
                continue
            seen.add(id(target))
            if any(item is req for item in target.reqs):
                target.filter_batch(reqs_to_exclude=[req])
        if req.owner_list is not self.paused:
            move([req], self.paused)

    def _resume(
        self,
        req,
        expected_repetition_state=None,
        pending_token=None,
        profile_transaction=None,
    ) -> None:
        scheduler = self.scheduler
        profile_on = self._resume_profile_enabled()
        build_started_ns = time.monotonic_ns() if profile_on else 0
        batch = self._build_resume_batch(
            req,
            pending_token=pending_token,
            profile_transaction=profile_transaction,
        )
        build_done_ns = time.monotonic_ns() if profile_on else 0
        if expected_repetition_state is not None:
            actual = self._repetition_state(batch.sampling_info)
            # The just-produced Decode token is pending and is not yet part of
            # the cumulative penalty state; native prepare_for_decode will add
            # it exactly once on the next ordinary decode.
            if actual is None or not torch.equal(actual, expected_repetition_state):
                raise RuntimeError(
                    "native repetition-penalty state changed across Micro-Extend discard/resume"
                )
        move_started_ns = time.monotonic_ns() if profile_on else 0
        move([req], scheduler.running_reqs)
        move_done_ns = time.monotonic_ns() if profile_on else 0
        if scheduler.running_batch.is_empty():
            scheduler.running_batch = batch
            merge_calls = 0
            merge_done_ns = time.monotonic_ns() if profile_on else 0
        else:
            # merge_batch concatenates multimodal_inputs without a None check;
            # an extend-built batch carries one entry per request while a fresh
            # resume batch carries None, so give the resume row its own entry
            # (None for a text-only request).
            batch.multimodal_inputs = [req.multimodal_inputs]
            scheduler.running_batch.merge_batch(batch)
            merge_calls = 1
            merge_done_ns = time.monotonic_ns() if profile_on else 0
        if profile_on:
            self._record_resume_profile(
                profile_transaction.operation.get("_execution_batch_id"),
                req,
                profile_transaction.step.operation_id,
                {
                    "resume_batch_build_total": build_done_ns - build_started_ns,
                    "resume_move_to_running_reqs": move_done_ns - move_started_ns,
                    "resume_merge_or_adopt": merge_done_ns - move_done_ns,
                    "resume_merge_batch_calls_count": merge_calls,
                    "resume_complete_from_build_entry": merge_done_ns - build_started_ns,
                },
                attributes={"resume_route": "per_request", "resume_batch_size": 1},
            )

    def _resume_probe_fallback(self, items, reason):
        for item in items:
            transaction = item["transaction"]
            req = item["req"]
            runtime = req.cognitive_runtime
            cancel_event = getattr(runtime, "cancel_requested", None)
            cancelled = cancel_event is not None and cancel_event.is_set()
            if req.finished():
                continue
            if cancelled or not req.kv.holds_kv:
                self._abort(
                    req,
                    runtime.cancel_reason
                    or "request cancelled before Probe Resume publication",
                )
                continue
            try:
                self._resume(
                    req,
                    expected_repetition_state=item["expected_repetition_state"],
                    pending_token=item["pending_token"],
                    profile_transaction=transaction,
                )
                self._record_resume_profile(
                    transaction.operation.get("_execution_batch_id"),
                    req,
                    transaction.step.operation_id,
                    {"resume_batch_fallback_count": 1},
                    attributes={
                        "resume_route": "per_request_fallback",
                        "resume_batch_size": len(items),
                        "resume_fallback_reason": reason,
                    },
                )
            except BaseException as exc:
                _raise_if_fatal_resource_error(exc)
                self._abort(
                    req,
                    "Probe Resume failed after decision: "
                    f"{type(exc).__name__}: {exc}",
                )

    def _resume_probe_group(self, items):
        """Restore one compatible transient-Probe Forward as one Decode batch."""
        from sglang.srt.managers.overlap_utils import RelayPayload
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

        if not items:
            return
        first = items[0]["transaction"]
        forward_id = first.operation.get("_execution_batch_id")
        live_items = []
        for item in items:
            req = item["req"]
            runtime = req.cognitive_runtime
            cancel_event = getattr(runtime, "cancel_requested", None)
            cancelled = cancel_event is not None and cancel_event.is_set()
            if req.finished():
                continue
            if cancelled or not req.kv.holds_kv:
                self._abort(
                    req,
                    runtime.cancel_reason
                    or "request cancelled before Probe Resume construction",
                )
                continue
            live_items.append(item)
        items = live_items
        if not items:
            return
        reqs = [item["req"] for item in items]
        operation_ids = [item["transaction"].step.operation_id for item in items]
        if any(
            item["transaction"].operation.get("_execution_batch_id") != forward_id
            or item["transaction"].operation.get("mode")
            != MicroExtendMode.TRANSIENT_PROBE.value
            for item in items
        ):
            raise RuntimeError("incompatible member entered batched Probe Resume")

        scheduler = self.scheduler
        profile_on = self._resume_profile_enabled()
        build_started_ns = time.monotonic_ns() if profile_on else 0
        batch = None
        resume_published = False
        try:
            init_started_ns = time.monotonic_ns() if profile_on else 0
            batch = ScheduleBatch.init_new(
                reqs=reqs,
                req_to_token_pool=scheduler.req_to_token_pool,
                token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
                tree_cache=scheduler.tree_cache,
                model_config=scheduler.model_config,
                enable_overlap=scheduler.enable_overlap,
                spec_algorithm=scheduler.spec_algorithm,
            )
            init_done_ns = time.monotonic_ns() if profile_on else 0
            batch.forward_mode = ForwardMode.DECODE
            device = scheduler.device
            req_pool_indices_cpu = [int(req.kv.req_pool_idx) for req in reqs]
            seq_lens_cpu = [int(req.kv.kv_committed_len) for req in reqs]
            batch.req_pool_indices = torch.tensor(
                req_pool_indices_cpu, dtype=torch.int64, device=device
            )
            batch.req_pool_indices_cpu = torch.tensor(
                req_pool_indices_cpu, dtype=torch.int64
            )
            batch.seq_lens = torch.tensor(seq_lens_cpu, dtype=torch.int64, device=device)
            batch.seq_lens_cpu = torch.tensor(seq_lens_cpu, dtype=torch.int64)
            batch.orig_seq_lens = torch.tensor(
                seq_lens_cpu, dtype=torch.int32, device=device
            )
            batch.seq_lens_sum = sum(seq_lens_cpu)
            batch.input_ids = None
            metadata_done_ns = time.monotonic_ns() if profile_on else 0

            sampling_started_ns = metadata_done_ns
            batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
                batch, scheduler.model_config.vocab_size
            )
            sampling_done_ns = time.monotonic_ns() if profile_on else 0
            orchestrator = batch.sampling_info.penalizer_orchestrator
            penalty_started_ns = sampling_done_ns
            self._restore_batched_repetition_history(
                orchestrator,
                reqs,
                [item["expected_repetition_state"] for item in items],
                device=device,
            )
            penalty_done_ns = time.monotonic_ns() if profile_on else 0

            # Every request in this fast path is text-only. Match the native
            # per-request merge convention when extending an existing batch.
            running_batch = scheduler.running_batch
            merge_existing = not running_batch.is_empty()
            if merge_existing:
                batch.multimodal_inputs = [req.multimodal_inputs for req in reqs]

            # All metadata and penalty checks are complete before staging the
            # pending tokens, moving ownership, or mutating running_batch.
            cancellation_arrived = any(
                item["req"].finished()
                or not item["req"].kv.holds_kv
                or item["req"].cognitive_runtime.cancel_requested.is_set()
                for item in items
            )
            if cancellation_arrived:
                self._release_sampling_state(batch)
                self._resume_probe_fallback(
                    items, "cancelled_or_retired_before_batch_publication"
                )
                return
            stash_started_ns = time.monotonic_ns() if profile_on else 0
            pending_tokens = [int(item["pending_token"]) for item in items]
            # FutureMap can write some row values before reporting an error;
            # after entering the native stash call, individual fallback would
            # risk publishing a duplicate token.
            resume_published = True
            scheduler.future_map.stash(
                batch.req_pool_indices,
                RelayPayload(
                    bonus_tokens=torch.tensor(
                        pending_tokens, dtype=torch.int64, device=device
                    )
                ),
            )
            stash_done_ns = time.monotonic_ns() if profile_on else 0

            merge_started_ns = time.monotonic_ns() if profile_on else 0
            if merge_existing:
                running_batch.merge_batch(batch)
                merge_calls = 1
            else:
                scheduler.running_batch = batch
                merge_calls = 0
            merge_done_ns = time.monotonic_ns() if profile_on else 0
            move_started_ns = time.monotonic_ns() if profile_on else 0
            move(reqs, scheduler.running_reqs)
            move_done_ns = time.monotonic_ns() if profile_on else 0
            build_done_ns = move_done_ns
        except BaseException as exc:
            # A build/qualification failure occurs before request publication.
            # Release any just-created sampler state, then resume each already
            # decided Probe through the established native path.
            if resume_published:
                for req in reqs:
                    self._abort(
                        req,
                        "Batched Probe Resume failed after publication: "
                        f"{type(exc).__name__}: {exc}",
                    )
                raise
            if batch is not None:
                self._release_sampling_state(batch)
            for item in items:
                try:
                    self._resume(
                        item["req"],
                        expected_repetition_state=item["expected_repetition_state"],
                        pending_token=item["pending_token"],
                        profile_transaction=item["transaction"],
                    )
                    self._record_resume_profile(
                        forward_id,
                        item["req"],
                        item["transaction"].step.operation_id,
                        {"resume_batch_fallback_count": 1},
                        attributes={
                            "resume_route": "per_request_fallback",
                            "resume_batch_size": len(items),
                        },
                    )
                except BaseException as exc:
                    _raise_if_fatal_resource_error(exc)
                    self._abort(
                        item["req"],
                        "Probe Resume failed after decision: "
                        f"{type(exc).__name__}: {exc}",
                    )
            return

        if profile_on:
            for index, item in enumerate(items):
                req = item["req"]
                operation_id = item["transaction"].step.operation_id
                timings = {
                    "resume_restored_members_count": 1,
                }
                if index == 0:
                    timings["resume_merge_batch_calls_count"] = merge_calls
                if index == len(items) - 1:
                    timings.update(
                        {
                            "resume_batch_schedule_batch_init": init_done_ns - init_started_ns,
                            "resume_batch_tensor_and_metadata_build": metadata_done_ns - init_done_ns,
                            "resume_batch_sampling_info_build": sampling_done_ns - sampling_started_ns,
                            "resume_batch_penalty_history_restore": penalty_done_ns - penalty_started_ns,
                            "resume_batch_future_map_stash": stash_done_ns - stash_started_ns,
                            "resume_batch_move_to_running_reqs": move_done_ns - move_started_ns,
                            "resume_batch_merge_or_adopt": merge_done_ns - merge_started_ns,
                            "resume_batch_total_to_last_member": build_done_ns - build_started_ns,
                        }
                    )
                self._record_resume_profile(
                    forward_id,
                    req,
                    operation_id,
                    timings,
                    attributes={
                        "resume_route": "batched_probe",
                        "resume_batch_size": len(items),
                    },
                )

    def _build_resume_batch(
        self,
        req,
        *,
        stash_pending=True,
        pending_token=None,
        profile_transaction=None,
    ):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.overlap_utils import RelayPayload
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

        scheduler = self.scheduler
        device = scheduler.device
        profile_on = self._resume_profile_enabled()
        init_started_ns = time.monotonic_ns() if profile_on else 0
        batch = ScheduleBatch.init_new(
            reqs=[req],
            req_to_token_pool=scheduler.req_to_token_pool,
            token_to_kv_pool_allocator=scheduler.token_to_kv_pool_allocator,
            tree_cache=scheduler.tree_cache,
            model_config=scheduler.model_config,
            enable_overlap=scheduler.enable_overlap,
            spec_algorithm=scheduler.spec_algorithm,
        )
        init_done_ns = time.monotonic_ns() if profile_on else 0
        batch.forward_mode = ForwardMode.DECODE
        row = torch.tensor([req.kv.req_pool_idx], dtype=torch.int64, device=device)
        seq = int(req.kv.kv_committed_len)
        batch.req_pool_indices = row
        batch.req_pool_indices_cpu = torch.tensor(
            [req.kv.req_pool_idx], dtype=torch.int64
        )
        batch.seq_lens = torch.tensor([seq], dtype=torch.int64, device=device)
        batch.seq_lens_cpu = torch.tensor([seq], dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor([seq], dtype=torch.int32, device=device)
        batch.seq_lens_sum = seq
        batch.input_ids = None
        if batch.return_logprob:
            batch.top_logprobs_nums = [req.logprob.top_logprobs_num]
            batch.token_ids_logprobs = [req.logprob.token_ids_logprob]
        metadata_done_ns = time.monotonic_ns() if profile_on else 0
        sampling_started_ns = metadata_done_ns
        batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
            batch, scheduler.model_config.vocab_size
        )
        sampling_done_ns = time.monotonic_ns() if profile_on else 0
        # Native Decode has cumulated every formal output except its trailing
        # pending token. Rebuild that exact history through the native
        # orchestrator; prepare_for_decode will add the pending token once.
        consumed_history = tuple(int(t) for t in req.output_ids[:-1])
        self._cumulate_penalty_tokens(
            batch.sampling_info,
            consumed_history,
            float(req.sampling_params.repetition_penalty),
        )
        penalty_done_ns = time.monotonic_ns() if profile_on else 0
        if stash_pending:
            token = req.output_ids[-1] if pending_token is None else pending_token
            last_token = torch.tensor([int(token)], dtype=torch.int64, device=device)
            scheduler.future_map.stash(row, RelayPayload(bonus_tokens=last_token))
        stash_done_ns = time.monotonic_ns() if profile_on else 0
        if profile_on and profile_transaction is not None:
            self._record_resume_profile(
                profile_transaction.operation.get("_execution_batch_id"),
                req,
                profile_transaction.step.operation_id,
                {
                    "resume_schedule_batch_init": init_done_ns - init_started_ns,
                    "resume_tensor_and_metadata_build": metadata_done_ns - init_done_ns,
                    "resume_sampling_info_build": sampling_done_ns - sampling_started_ns,
                    "resume_penalty_history_rebuild": penalty_done_ns - sampling_done_ns,
                    "resume_future_map_stash": stash_done_ns - penalty_done_ns,
                },
            )
        return batch

    @staticmethod
    def _repetition_state(sampling_info):
        if sampling_info is None or sampling_info.penalizer_orchestrator is None:
            return None
        for penalizer_type, penalizer in sampling_info.penalizer_orchestrator.penalizers.items():
            if (
                penalizer_type.__name__ == "BatchedRepetitionPenalizer"
                and penalizer._is_prepared
            ):
                return penalizer.cumulated_repetition_penalties.detach().clone()
        return None

    @staticmethod
    def _penalized_token_ids(state):
        if state is None:
            return None
        return torch.nonzero(state[0] > 1.0, as_tuple=False).flatten().cpu().tolist()

    @staticmethod
    def _release_sampling_state(batch) -> None:
        if batch is None:
            return
        sampling_info = batch.sampling_info
        orchestrator = (
            None if sampling_info is None else sampling_info.penalizer_orchestrator
        )
        if orchestrator is not None:
            orchestrator.release()
            sampling_info.penalizer_orchestrator = None

    @staticmethod
    def _cumulate_penalty_tokens(
        sampling_info, token_ids, repetition_penalty
    ) -> None:
        orchestrator = sampling_info.penalizer_orchestrator
        if orchestrator is None or not orchestrator.is_required:
            return
        repetition = next(
            (
                penalizer
                for penalizer_type, penalizer in orchestrator.penalizers.items()
                if penalizer_type.__name__ == "BatchedRepetitionPenalizer"
            ),
            None,
        )
        repetition_prepared = (
            repetition is not None and repetition.is_prepared()
        )
        if repetition_prepared:
            repetition.repetition_penalties = torch.full_like(
                repetition.repetition_penalties, float(repetition_penalty)
            )

        prepared = [
            penalizer
            for penalizer in orchestrator.penalizers.values()
            if penalizer.is_prepared()
        ]
        history = {int(token_id) for token_id in token_ids}
        if (
            repetition_prepared
            and len(prepared) == 1
            and os.environ.get(_REPLAY_TOKEN_PENALTY_ENV) != "1"
        ):
            # Repetition is set-like: deduplicating IDs is exact and turns
            # thousands of per-token CUDA updates into one batched scatter.
            unique_ids = sorted(history)
            if unique_ids:
                indices = torch.tensor(
                    unique_ids,
                    dtype=torch.int64,
                    device=sampling_info.temperatures.device,
                ).view(1, -1)
                source = repetition.repetition_penalties.expand(
                    -1, len(unique_ids)
                )
                repetition.cumulated_repetition_penalties.scatter_(
                    dim=1, index=indices, src=source
                )
        else:
            # Frequency, presence, and min-new-token penalties depend on
            # multiplicity or sequence length; retain their native per-token
            # accumulation semantics. The orchestrator skips unprepared rows.
            for token_id in token_ids:
                token = torch.tensor(
                    [int(token_id)],
                    dtype=torch.int64,
                    device=sampling_info.temperatures.device,
                )
                orchestrator.cumulate_output_tokens(token)
                if (
                    repetition_prepared
                    and os.environ.get(_REPLAY_TOKEN_PENALTY_ENV) == "1"
                ):
                    repetition.cumulated_repetition_penalties[:, int(token_id)] = (
                        repetition.repetition_penalties[:, 0]
                    )
        if repetition_prepared:
            repetition._micro_extend_history_tokens = history

    @staticmethod
    def _restore_batched_repetition_history(
        orchestrator, reqs, expected_states, *, device
    ) -> None:
        """Rebuild per-row output-only repetition history with one scatter."""
        prepared_penalizers = {
            penalizer_type
            for penalizer_type, penalizer in orchestrator.penalizers.items()
            if penalizer.is_prepared()
        }
        repetition = next(
            (
                penalizer
                for penalizer_type, penalizer in orchestrator.penalizers.items()
                if penalizer_type.__name__ == "BatchedRepetitionPenalizer"
            ),
            None,
        )
        if any(
            penalizer_type.__name__ != "BatchedRepetitionPenalizer"
            for penalizer_type in prepared_penalizers
        ):
            raise RuntimeError(
                "batched Probe Resume prepared a non-repetition penalizer"
            )
        if repetition is None or not repetition.is_prepared():
            if any(state is not None for state in expected_states):
                raise RuntimeError("repetition state disappeared during batched Resume")
            return
        if (
            repetition.cumulated_repetition_penalties.dtype != torch.float32
            or repetition.repetition_penalties.dtype != torch.float32
            or repetition.repetition_penalties.shape[0] != len(reqs)
        ):
            raise RuntimeError("unexpected repetition-penalty tensor layout")
        rows, token_ids = [], []
        for row_index, req in enumerate(reqs):
            for token_id in sorted({int(token) for token in req.output_ids[:-1]}):
                if token_id < 0 or token_id >= orchestrator.vocab_size:
                    raise RuntimeError(
                        f"formal history token {token_id} is outside vocabulary"
                    )
                rows.append(row_index)
                token_ids.append(token_id)
        if rows:
            row_indices = torch.tensor(rows, dtype=torch.int64, device=device)
            token_indices = torch.tensor(token_ids, dtype=torch.int64, device=device)
            repetition.cumulated_repetition_penalties[
                row_indices, token_indices
            ] = repetition.repetition_penalties[row_indices, 0]
        if any(state is None for state in expected_states):
            raise RuntimeError("repetition state was not captured for a prepared row")
        expected_state = torch.stack(
            [state.reshape(-1) for state in expected_states], dim=0
        )
        if not torch.equal(
            repetition.cumulated_repetition_penalties, expected_state
        ):
            raise RuntimeError(
                "batched repetition state differs from per-request paused state"
            )

    @classmethod
    def _assert_repetition_state(cls, sampling_info, token_ids, penalty) -> None:
        state = cls._repetition_state(sampling_info)
        if state is None or float(penalty) == 1.0:
            return
        expected = torch.ones_like(state)
        unique_ids = sorted({int(token_id) for token_id in token_ids})
        if unique_ids:
            expected[:, unique_ids] = float(penalty)
        if not torch.equal(state, expected):
            raise RuntimeError(
                "native repetition-penalty state does not match formal output history"
            )

    # -- evidence --

    def _capture(
        self,
        transaction: PendingCognitiveTransaction,
        decision: str,
        *,
        snapshot_stage: str = "decision",
    ) -> None:
        if not self._evidence_path:
            return
        req = transaction.req
        now = time.monotonic()
        if os.environ.get("SGLANG_E067_LIGHTWEIGHT_EVIDENCE") == "1":
            operation = transaction.operation
            record = {
                "event": "micro_extend",
                "run_id": os.environ.get("E067_RUN_ID"),
                "rid": req.rid,
                "operation_id": transaction.step.operation_id,
                "mode": operation.get("mode"),
                "snapshot_stage": snapshot_stage,
                "decision": decision,
                "forward_batch_id": operation.get("_execution_batch_id"),
                "forward_batch_members": operation.get(
                    "_execution_batch_members"
                ),
                "execution_batch_size": operation.get("_execution_batch_size", 1),
                "decode_boundary": operation.get("_decode_boundary"),
                "ready_monotonic": operation.get("_ready_started_at"),
                "dispatch_monotonic": operation.get("_dispatch_at"),
                "ready_wait_decode_steps": operation.get("_ready_wait_steps", 0),
                "ready_dispatch_reason": operation.get(
                    "_dispatch_reason", "immediate"
                ),
                "forward_start_monotonic": transaction.created_at,
                "forward_complete_monotonic": transaction.forward_completed_at,
                "decision_monotonic": now,
                "cleanup_complete_monotonic": (
                    now if snapshot_stage == "after_cleanup" else None
                ),
                "forward_span": [
                    int(transaction.span.start), int(transaction.span.stop)
                ],
                "forward_tokens": int(transaction.span.length),
                "transaction_req_row": (
                    int(transaction.reservation.row)
                    if transaction.reservation is not None
                    else None
                ),
                "main_req_row": (
                    int(req.kv.req_pool_idx)
                    if req.kv.req_pool_idx is not None
                    else None
                ),
                "transaction_owned": bool(
                    transaction.reservation is not None
                    and not transaction.reservation._released
                ),
            }
            try:
                with open(self._evidence_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
            except OSError:
                pass
            return
        reservation = transaction.reservation
        full_page_ids, swa_page_mappings = (
            reservation.physical_page_ownership()
            if reservation is not None
            else ((), ())
        )
        mapping = (
            _storage_allocator(reservation.storage).full_to_swa_index_mapping
            if reservation is not None
            and getattr(_storage_allocator(reservation.storage), "full_to_swa_index_mapping", None) is not None
            else None
        )
        borrowed_indices = (
            reservation._borrowed_mapping_indices if reservation is not None else None
        )
        owned_mapping_snapshot = (
            reservation._owned_mapping_snapshot if reservation is not None else None
        )
        borrowed_mapping_snapshot = (
            reservation._borrowed_mapping_snapshot if reservation is not None else None
        )
        record = {
            "event": "micro_extend",
            "run_id": os.environ.get("E067_RUN_ID"),
            "rid": req.rid,
            "operation_id": transaction.step.operation_id,
            "mode": transaction.operation.get("mode"),
            "decision": decision,
            "snapshot_stage": snapshot_stage,
            "forward_batch_id": transaction.operation.get(
                "_execution_batch_id"
            ),
            "forward_batch_members": transaction.operation.get(
                "_execution_batch_members"
            ),
            "decode_boundary": transaction.operation.get("_decode_boundary"),
            "ready_monotonic": transaction.operation.get("_ready_started_at"),
            "dispatch_monotonic": transaction.operation.get("_dispatch_at"),
            "forward_start_monotonic": transaction.created_at,
            "forward_complete_monotonic": transaction.forward_completed_at,
            "decision_monotonic": now,
            "cleanup_complete_monotonic": (
                now if snapshot_stage == "after_cleanup" else None
            ),
            "reservation_full_page_ids": list(full_page_ids),
            "reservation_full_to_swa_page_ids": [
                list(pair) for pair in swa_page_mappings
            ],
            "abort_cleanup_order": (
                "reservation_cleanup_before_native_retire"
                if decision == "aborted"
                else None
            ),
            "reservation_page_snapshot": {
                "owned_full_indices": list(full_page_ids),
                "owned_full_to_swa_values": (
                    [
                        int(
                            mapping[full].item()
                            if reservation._released
                            else reservation._owned_mapping_snapshot[full].item()
                            if reservation._owned_mapping_snapshot is not None
                            else mapping[full].item()
                        )
                        for full in full_page_ids
                    ]
                    if mapping is not None and full_page_ids
                    else []
                ),
                "borrowed_full_indices": (
                    borrowed_indices.detach().cpu().tolist()
                    if borrowed_indices is not None
                    else []
                ),
                "borrowed_mapping_original": (
                    reservation._borrowed_mapping_values.detach().cpu().tolist()
                    if reservation is not None and reservation._borrowed_mapping_values is not None
                    else []
                ),
                "borrowed_mapping_at_decision": (
                    borrowed_mapping_snapshot.detach().cpu().tolist()
                    if borrowed_mapping_snapshot is not None
                    else mapping[borrowed_indices].detach().cpu().tolist()
                    if mapping is not None and borrowed_indices is not None
                    else []
                ),
                "owned_mapping_at_decision": (
                    owned_mapping_snapshot[
                        torch.tensor(full_page_ids, dtype=torch.int64, device=owned_mapping_snapshot.device)
                    ].detach().cpu().tolist()
                    if owned_mapping_snapshot is not None and full_page_ids
                    else []
                ),
                "reservation_released": bool(reservation is None or reservation._released),
            },
            "forward_tokens": int(transaction.span.length),
            "transaction_req_row": int(reservation.row) if reservation is not None else None,
            "main_req_row": int(req.kv.req_pool_idx) if req.kv.req_pool_idx is not None else None,
            "main_mamba_slot": (
                int(req.kv.mamba_pool_idx.item())
                if req.kv.mamba_pool_idx is not None else None
            ),
            "transaction_mamba_slot": (
                int(transaction.reservation.temp_req.kv.mamba_pool_idx.item())
                if transaction.reservation is not None
                and transaction.reservation.temp_req.kv.mamba_pool_idx is not None
                else None
            ),
            "forward_latency_ms": max(
                0.0,
                (transaction.forward_completed_at - transaction.created_at) * 1000.0,
            ),
            "operation_latency_ms": max(
                0.0, (now - transaction.created_at) * 1000.0
            ),
            "ready_wait_decode_steps": transaction.operation.get(
                "_ready_wait_steps", 0
            ),
            "ready_dispatch_reason": transaction.operation.get(
                "_dispatch_reason", "immediate"
            ),
            "ready_wait_seconds": transaction.operation.get(
                "_ready_wait_seconds", 0.0
            ),
            "probe_end_to_end_ms": (
                max(
                    0.0,
                    (now - float(transaction.operation["_ready_started_at"])) * 1000.0,
                )
                if "_ready_started_at" in transaction.operation
                else max(0.0, (now - transaction.created_at) * 1000.0)
            ),
            "execution_batch_size": transaction.operation.get(
                "_execution_batch_size", 1
            ),
            "decision_latency_ms": max(
                0.0, (now - transaction.forward_completed_at) * 1000.0
            ),
            "forward_span": [int(transaction.span.start), int(transaction.span.stop)],
            "req_kv_committed_len": int(req.kv.kv_committed_len),
            "req_output_ids_len": len(req.output_ids),
            "pending_token_id": int(req.output_ids[-1]) if req.output_ids else None,
            "temporary_reservation_owned": bool(
                transaction.reservation is not None
                and not transaction.reservation._released
            ),
            "input_token_ids": [int(token) for token in req.origin_input_ids]
            + [int(token) for token in req.output_ids],
            "append_token_ids": [
                int(token) for token in transaction.operation.get("token_ids", ())
            ],
            "candidate_token_ids": [
                int(token)
                for token in transaction.operation.get("candidate_token_ids", ())
            ],
            "score_positions": [
                int(p) for p in transaction.operation.get("score_positions", ())
            ],
            "span_input_logprobs": transaction.input_logprobs,
            "formal_penalty_history_ids": list(
                transaction.committed_penalty_history
                if decision == "commit"
                else tuple(int(t) for t in req.output_ids[:-1])
            ),
            "repetition_penalty_state_ids": self._penalized_token_ids(
                transaction.committed_repetition_state
                if decision == "commit"
                else transaction.pause_repetition_state
            ),
            "repetition_penalty_state_equals_formal_history": (
                self._penalized_token_ids(
                    transaction.committed_repetition_state
                    if decision == "commit"
                    else transaction.pause_repetition_state
                )
                == sorted(
                    set(
                        transaction.committed_penalty_history
                        if decision == "commit"
                        else tuple(int(t) for t in req.output_ids[:-1])
                    )
                )
            ),
        }
        try:
            with open(self._evidence_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
        except OSError:
            pass

    @staticmethod
    def _sampling_snapshot(req) -> dict:
        params = req.sampling_params
        keys = (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "max_new_tokens",
            "min_new_tokens",
            "ignore_eos",
            "sampling_seed",
        )
        snapshot = {}
        for key in keys:
            value = getattr(params, key, None)
            snapshot[key] = value
        snapshot["logit_bias"] = getattr(params, "logit_bias", None)
        return snapshot

    def _write_score_inputs(self, transaction: PendingCognitiveTransaction) -> None:
        if os.environ.get("SGLANG_E067_LIGHTWEIGHT_EVIDENCE") == "1":
            return
        path = os.environ.get("SGLANG_E068_SCORE_INPUTS_FILE")
        if not path:
            return
        req = transaction.req
        record = {
            "rid": req.rid,
            "operation_id": transaction.step.operation_id,
            "mode": transaction.operation.get("mode"),
            "prefix": int(transaction.prefix),
            "forward_span": [
                int(transaction.span.start),
                int(transaction.span.stop),
            ],
            "forward_token_ids": list(transaction.tx.forward_token_ids),
            # Oracle inputs: the exact sampled sequence the transaction started
            # from, the operation's own tokens, and the cursor suffix.
            "origin_input_ids": [int(t) for t in req.origin_input_ids],
            "output_ids": [int(t) for t in transaction.formal_token_ids][
                len(req.origin_input_ids) :
            ],
            "operation_token_ids": [
                int(t) for t in transaction.operation.get("token_ids", ())
            ],
            "tx_cursor_token_ids": [
                int(t) for t in transaction.tx.cursor.token_ids
            ],
            "sampling_params": transaction.sampling_params,
            "sampled_token_id": (
                None
                if transaction.result is None
                or transaction.result.next_token_ids is None
                else int(transaction.result.next_token_ids[0].item())
            ),
            "span_input_logprobs": transaction.input_logprobs,
            "score_positions": [
                int(p) for p in transaction.operation.get("score_positions", ())
            ],
            "candidate_token_ids": [
                int(token)
                for token in transaction.operation.get("candidate_token_ids", ())
            ],
            "formal_token_ids": [int(t) for t in req.origin_input_ids]
            + [int(t) for t in req.output_ids],
            "results": list(req.cognitive_operation_results[-1:]) or [],
        }
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
        except OSError:
            pass
