# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""Request-local transaction state and resource primitives for Micro-Extend.

This module deliberately owns no scheduler/cache globals. The scheduler adapter
serializes operations against one live request and supplies the concrete pool
resources. Commit/Discard are explicit because a standard EXTEND forward writes
KV and recurrent state in place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Iterable, Optional, Sequence

import torch


class MicroExtendMode(Enum):
    APPEND = "append"
    TRANSIENT_PROBE = "transient_probe"
    SEQUENCE_SCORE = "sequence_score"


class TransactionState(Enum):
    OPEN = auto()
    COMMITTED = auto()
    DISCARDED = auto()


@dataclass(frozen=True)
class ExtendSpan:
    """Half-open token interval that must be executed by EXTEND."""

    start: int
    stop: int

    @property
    def length(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class RequestTokenCursor:
    """Snapshot of sampled sequence versus tokens already run through forward."""

    token_ids: tuple[int, ...]
    forward_computed_len: int

    def __post_init__(self) -> None:
        if not 0 <= self.forward_computed_len <= len(self.token_ids):
            raise ValueError(
                "forward_computed_len must be within token_ids: "
                f"{self.forward_computed_len} vs {len(self.token_ids)}"
            )

    @property
    def pending_token_count(self) -> int:
        return len(self.token_ids) - self.forward_computed_len

    def plan(
        self, *, append_token_ids: Sequence[int] = ()
    ) -> tuple[tuple[int, ...], ExtendSpan]:
        """Return the candidate sequence and only its not-yet-computed suffix."""
        additions = tuple(int(t) for t in append_token_ids)
        candidate = self.token_ids + additions
        return candidate, ExtendSpan(self.forward_computed_len, len(candidate))


@dataclass
class MicroExtendTransaction:
    """Exactly-once Commit/Discard guard shared by all Micro-Extend operations."""

    mode: MicroExtendMode
    cursor: RequestTokenCursor
    candidate_token_ids: tuple[int, ...]
    forward_span: ExtendSpan
    score_positions: tuple[int, ...] = ()
    _state: TransactionState = field(default=TransactionState.OPEN, init=False)
    _cleanup: list[Callable[[], None]] = field(default_factory=list, init=False)

    @classmethod
    def begin(
        cls,
        mode: MicroExtendMode,
        cursor: RequestTokenCursor,
        *,
        append_token_ids: Sequence[int] = (),
        score_positions: Sequence[int] = (),
    ) -> "MicroExtendTransaction":
        candidate, span = cursor.plan(append_token_ids=append_token_ids)
        positions = tuple(int(p) for p in score_positions)
        if mode is MicroExtendMode.APPEND and not append_token_ids:
            raise ValueError("Append requires at least one token")
        if mode is not MicroExtendMode.SEQUENCE_SCORE and positions:
            raise ValueError("score_positions are valid only for SequenceScore")
        if any(p < 0 or p >= len(candidate) for p in positions):
            raise ValueError("score position is outside the candidate sequence")
        return cls(mode, cursor, candidate, span, positions)

    @property
    def state(self) -> TransactionState:
        return self._state

    @property
    def forward_token_ids(self) -> tuple[int, ...]:
        return self.candidate_token_ids[self.forward_span.start : self.forward_span.stop]

    def own(self, release: Callable[[], None]) -> None:
        self._ensure_open()
        self._cleanup.append(release)

    def discard(self) -> None:
        self._ensure_open()
        self._state = TransactionState.DISCARDED
        errors = []
        for release in reversed(self._cleanup):
            try:
                release()
            except BaseException as exc:
                errors.append(exc)
        self._cleanup.clear()
        if errors:
            raise ExceptionGroup("Micro-Extend resource release failed", errors)

    def commit(self, promote: Callable[[tuple[int, ...], ExtendSpan], None]) -> None:
        self._ensure_open()
        if self.mode is not MicroExtendMode.APPEND:
            raise ValueError("TransientProbe and SequenceScore cannot commit")
        try:
            promote(self.candidate_token_ids, self.forward_span)
        except BaseException:
            self.discard()
            raise
        self._cleanup.clear()
        self._state = TransactionState.COMMITTED

    def _ensure_open(self) -> None:
        if self._state is not TransactionState.OPEN:
            raise RuntimeError(f"transaction is already {self._state.name.lower()}")


@dataclass
class TemporaryKVReservation:
    """Temporary private cache row plus incremental KV and recurrent state."""

    req_pool_index: int
    allocated_indices: torch.Tensor
    allocator: object
    req_to_token_pool: object
    mamba_slot: Optional[torch.Tensor] = None
    _released: bool = False

    def release(self) -> None:
        if self._released:
            raise RuntimeError("temporary KV reservation was already released")
        self._released = True
        errors = []
        if self.mamba_slot is not None:
            try:
                self.req_to_token_pool.mamba_allocator.free(self.mamba_slot)
            except BaseException as exc:
                errors.append(exc)
        try:
            if self.allocated_indices.numel():
                self.allocator.free(self.allocated_indices)
        except BaseException as exc:
            errors.append(exc)
        try:
            self.req_to_token_pool.free_rows([self.req_pool_index])
        except BaseException as exc:
            errors.append(exc)
        if errors:
            raise ExceptionGroup("temporary KV reservation release failed", errors)


def allocate_temporary_kv_reservation(
    *,
    req,
    req_to_token_pool,
    allocator,
    append_len: int,
    sliding_window_size: Optional[int] = None,
) -> TemporaryKVReservation:
    """Allocate a separate row and private KV without mutating formal Req state.

    The FULL prefix is shared read-only through copied row locs. SWA allocation
    uses the allocator's tail-specific path when available, preserving shared
    historical slots and allocating private SWA only where the model reads it.
    This deliberately refuses an evicted/overallocated row until exact prefix
    restoration/accounting is available; callers must never fall back to a
    formal ``alloc_for_extend`` on such requests.
    """
    if append_len <= 0:
        raise ValueError("temporary EXTEND requires at least one uncached token")
    if req.kv.req_pool_idx is None:
        raise ValueError("live request must own a KV row before Micro-Extend")
    prefix_len = int(req.kv.kv_committed_len)
    if prefix_len != req.kv.kv_allocated_len:
        raise NotImplementedError(
            "request KV is not fully committed; wait for forward result processing"
        )
    if req.kv.component_evicted_seqlens:
        raise NotImplementedError(
            "transactional extension with an evicted SWA window requires "
            "explicit window restoration"
        )
    page_size = int(getattr(allocator, "page_size", 1))
    if page_size > 1 and prefix_len % page_size:
        raise NotImplementedError(
            "transaction cannot extend into a shared partial tail page; "
            "copy-on-write tail-page relocation is required"
        )
    row_ids = req_to_token_pool.alloc_rows(1)
    if row_ids is None:
        raise RuntimeError("no spare ReqToTokenPool row for transactional EXTEND")
    row_id = row_ids[0]
    allocated = None
    mamba_slot = None
    try:
        live_row = req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        req_row = req_to_token_pool.req_to_token[row_id]
        if prefix_len:
            req_row[:prefix_len].copy_(live_row[:prefix_len])
        req_to_token_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=torch.tensor([row_id], dtype=torch.int64),
            target_seq_lens_cpu=torch.tensor([prefix_len], dtype=torch.int64),
        )

        prefix_cpu = torch.tensor([prefix_len], dtype=torch.int64)
        seq_len = prefix_len + append_len
        seq_cpu = torch.tensor([seq_len], dtype=torch.int64)
        prefix_dev = prefix_cpu.to(req_to_token_pool.device)
        seq_dev = seq_cpu.to(req_to_token_pool.device)
        last = (
            live_row[prefix_len - 1 : prefix_len].to(torch.int64)
            if prefix_len
            else torch.full((1,), -1, dtype=torch.int64, device=req_to_token_pool.device)
        )
        alloc_extend_tail = getattr(allocator, "alloc_extend_swa_tail", None)
        if sliding_window_size is not None and callable(alloc_extend_tail):
            swa_tail_len = max(
                0, seq_len - max(prefix_len, seq_len - sliding_window_size)
            )
            allocated = alloc_extend_tail(
                prefix_dev,
                prefix_cpu,
                seq_dev,
                seq_cpu,
                last,
                append_len,
                swa_tail_len,
            )
        else:
            allocated = allocator.alloc_extend(
                prefix_dev,
                prefix_cpu,
                seq_dev,
                seq_cpu,
                last,
                append_len,
            )
        if allocated is None:
            raise RuntimeError("insufficient KV capacity for transactional EXTEND")
        req_row[prefix_len:seq_len].copy_(allocated)
        req_to_token_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=torch.tensor([row_id], dtype=torch.int64),
            target_seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int64),
        )

        if getattr(req_to_token_pool, "mamba_pool", None) is not None:
            if req.kv.mamba_pool_idx is None:
                raise ValueError("live hybrid request has no Mamba state slot")
            mamba_slot = req_to_token_pool.mamba_allocator.alloc(1)
            if mamba_slot is None:
                raise RuntimeError("no spare Mamba state slot for transaction")
            req_to_token_pool.copy_mamba_state(
                req.kv.mamba_pool_idx.reshape(1), mamba_slot
            )
        return TemporaryKVReservation(
            req_pool_index=row_id,
            allocated_indices=allocated,
            allocator=allocator,
            req_to_token_pool=req_to_token_pool,
            mamba_slot=mamba_slot,
        )
    except BaseException:
        errors = []
        if mamba_slot is not None:
            try:
                req_to_token_pool.mamba_allocator.free(mamba_slot)
            except BaseException as exc:
                errors.append(exc)
        if allocated is not None:
            try:
                allocator.free(allocated)
            except BaseException as exc:
                errors.append(exc)
        try:
            req_to_token_pool.free_rows([row_id])
        except BaseException as exc:
            errors.append(exc)
        if errors:
            raise ExceptionGroup("reservation setup and rollback failed", errors)
        raise


def gather_sequence_scores(
    token_logprobs: Sequence[float], positions: Iterable[int]
) -> tuple[float, ...]:
    """Select conditional token logprobs at requested absolute token positions."""
    positions = tuple(int(p) for p in positions)
    if any(p < 0 or p >= len(token_logprobs) for p in positions):
        raise ValueError("score position is outside computed token logprobs")
    return tuple(float(token_logprobs[p]) for p in positions)
