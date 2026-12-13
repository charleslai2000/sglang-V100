"""Scheduler-owned request state for CognitiveOutput execution.

Only serializable request data crosses tokenizer IPC. Mutable execution state is
constructed in the Scheduler process and is owned by its single live Req.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class CognitiveReqPhase(str, Enum):
    DECODE = "DECODE"
    PAUSED_FOR_MICRO_EXTEND = "PAUSED_FOR_MICRO_EXTEND"
    MICRO_EXTEND_RUNNING = "MICRO_EXTEND_RUNNING"
    RESUME_DECODE = "RESUME_DECODE"
    FINALIZING = "FINALIZING"


@dataclass(frozen=True)
class CognitiveOperationStep:
    """One deterministic operation in a request-local test execution plan."""

    after_output_tokens: int
    mode: str
    token_ids: tuple[int, ...] = ()
    score_positions: tuple[int, ...] = ()
    candidate_token_ids: tuple[int, ...] = ()
    operation_id: str = ""
    score_kind: str | None = None
    inject_error: bool = False
    failure_point: str | None = None
    cancel_at: str | None = None
    cancel_after_ms: int | None = None


@dataclass
class CognitiveRuntimeState:
    contract: dict[str, Any]
    phase: CognitiveReqPhase = CognitiveReqPhase.DECODE
    operation_seq: int = 0
    appended_tokens: list[int] = field(default_factory=list)
    lifecycle_events: list[dict[str, Any]] = field(default_factory=list)
    lifecycle_event_seq: int = 0
    test_plan: tuple[CognitiveOperationStep, ...] = ()
    next_step: int = 0
    final_after_output_tokens: int | None = None
    operation_results: list[dict[str, Any]] = field(default_factory=list)
    cancel_requested: threading.Event = field(
        default_factory=threading.Event, repr=False
    )
    cancel_reason: str | None = None
    pending_operation: str | None = None
    cancel_requested_at: float | None = None
    safe_point_at: float | None = None

    @classmethod
    def from_request(cls, contract: dict[str, Any]) -> "CognitiveRuntimeState":
        if not isinstance(contract, dict):
            raise TypeError("cognitive operation contract must be a serialized object")
        context = contract.get("context") or {}
        raw_plan = (
            context.get("runtime_test_plan", ()) if isinstance(context, dict) else ()
        )
        if not isinstance(raw_plan, (list, tuple)):
            raise ValueError("context.runtime_test_plan must be a list")
        steps = []
        previous_boundary = -1
        for index, raw in enumerate(raw_plan):
            if not isinstance(raw, dict):
                raise ValueError(f"runtime test plan step {index} must be an object")
            boundary = int(raw["after_output_tokens"])
            mode = str(raw["mode"])
            if boundary < 0 or boundary < previous_boundary:
                raise ValueError("runtime test plan boundaries must be non-decreasing")
            if mode not in {"append", "transient_probe", "sequence_score"}:
                raise ValueError(f"unsupported runtime test operation: {mode}")
            steps.append(
                CognitiveOperationStep(
                    after_output_tokens=boundary,
                    mode=mode,
                    token_ids=tuple(int(token) for token in raw.get("token_ids", ())),
                    score_positions=tuple(
                        int(p) for p in raw.get("score_positions", ())
                    ),
                    candidate_token_ids=tuple(
                        int(token) for token in raw.get("candidate_token_ids", ())
                    ),
                    operation_id=str(raw.get("operation_id", f"cog-{index}")),
                    score_kind=raw.get("score_kind"),
                    inject_error=bool(raw.get("inject_error", False)),
                    failure_point=(
                        str(raw["failure_point"]) if raw.get("failure_point") else None
                    ),
                    cancel_at=str(raw["cancel_at"]) if raw.get("cancel_at") else None,
                    cancel_after_ms=(
                        int(raw["cancel_after_ms"])
                        if raw.get("cancel_after_ms") is not None
                        else None
                    ),
                )
            )
            previous_boundary = boundary
        state = cls(contract=dict(contract), test_plan=tuple(steps))
        state.final_after_output_tokens = context.get("final_after_output_tokens")
        if state.final_after_output_tokens is not None:
            state.final_after_output_tokens = int(state.final_after_output_tokens)
        state.output_type = contract.get("output_type")
        state.output_protocol = contract.get("output_protocol")
        state.context = context
        return state

    def should_finalize(self, output_token_count: int) -> bool:
        return (
            self.next_step >= len(self.test_plan)
            and self.final_after_output_tokens is not None
            and output_token_count >= self.final_after_output_tokens
        )

    def due_steps(self, output_token_count: int) -> list[CognitiveOperationStep]:
        """Peek the one operation currently due; caller acknowledges on acquire."""
        if self.next_step >= len(self.test_plan):
            return []
        step = self.test_plan[self.next_step]
        return [step] if output_token_count >= step.after_output_tokens else []

    def take_due_steps(self, output_token_count: int) -> list[CognitiveOperationStep]:
        # A scheduler safe point may own exactly one in-flight temporary
        # reservation. Do not advance the plan past later operations before
        # that reservation has been committed/discarded and resumed.
        if self.next_step >= len(self.test_plan):
            return []
        step = self.test_plan[self.next_step]
        if output_token_count < step.after_output_tokens:
            return []
        self.next_step += 1
        return [step]

    def record(self, req, event: str) -> None:
        pool = getattr(req, "kv", None)
        req_pool_idx = getattr(pool, "req_pool_idx", None)
        self.lifecycle_event_seq += 1
        snapshot = {
            "event": event,
            "event_seq": self.lifecycle_event_seq,
            "monotonic_time": time.monotonic(),
            "rid": req.rid,
            "operation_id": self.pending_operation,
            "operation_seq": self.operation_seq,
            "phase": self.phase.value,
            "finished_reason": repr(getattr(req, "finished_reason", None)),
            "output_ids_len": len(getattr(req, "output_ids", ())),
            "req_finished": bool(getattr(req, "finished_reason", None) is not None),
            "cancel_requested": self.cancel_requested.is_set(),
            "req_pool_idx": req_pool_idx,
            "kv_committed_len": getattr(pool, "kv_committed_len", None),
            "kv_allocated_len": getattr(pool, "kv_allocated_len", None),
        }
        self.lifecycle_events.append(snapshot)
        logger.info("Cognitive lifecycle %s", snapshot)

    def request_cancel(self, reason: str = "request cancelled") -> None:
        self.cancel_reason = reason
        if self.cancel_requested_at is None:
            self.cancel_requested_at = time.monotonic()
        self.cancel_requested.set()

    def raise_if_cancelled(self) -> None:
        if self.cancel_requested.is_set():
            raise RuntimeError(self.cancel_reason or "request cancelled")

    def transition(self, expected: CognitiveReqPhase, target: CognitiveReqPhase) -> None:
        if self.phase is not expected:
            raise RuntimeError(
                f"invalid cognitive lifecycle transition: {self.phase.value} "
                f"(expected {expected.value}) -> {target.value}"
            )
        self.phase = target
