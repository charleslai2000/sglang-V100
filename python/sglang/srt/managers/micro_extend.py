# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""Request-local transaction state and resource primitives for Micro-Extend.

This module deliberately owns no scheduler/cache globals. The scheduler adapter
serializes operations against one live request and supplies the concrete pool
resources. Commit/Discard are explicit because a standard EXTEND forward writes
KV and recurrent state in place.

Ported to the v1.0 runtime: the reservation binds its row/state through
``KVStorage`` and lets the native ``prepare_for_extend`` allocate the suffix, so
page/window bookkeeping stays in the cache implementation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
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


class FatalMicroExtendResourceError(RuntimeError):
    """Unrecoverable row/KV/state resource accounting failure.

    The scheduler must let this reach its existing fatal path rather than
    treating it as one request's recoverable operation failure.
    """


def is_fatal_resource_error(exc: BaseException) -> bool:
    """Whether ``exc`` (possibly grouped) is a fatal resource error."""
    if isinstance(exc, FatalMicroExtendResourceError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return any(is_fatal_resource_error(item) for item in exc.exceptions)
    return False


@dataclass
class TemporaryKVReservation:
    """Temporary private cache row plus incremental KV and recurrent state.

    The row and its state slot come from ``KVStorage.acquire``; the suffix token
    ids are allocated by the native extend allocator, so every page/window the
    cache keeps for the live request stays untouched until Commit.
    """

    temp_req: object
    row: int
    storage: object
    state_sub_pool: str
    _prefix: int = 0
    _span: Optional[ExtendSpan] = None
    _ids: Optional[torch.Tensor] = None
    _planned_stop: Optional[int] = None
    _borrowed_mapping_indices: Optional[torch.Tensor] = None
    _borrowed_mapping_values: Optional[torch.Tensor] = None
    _borrowed_mapping_snapshot: Optional[torch.Tensor] = None
    _owned_mapping_snapshot: Optional[torch.Tensor] = None
    _owned_full_page_ids: Optional[tuple[int, ...]] = None
    _released: bool = False
    _transaction_capacity_claimed: bool = False
    _transaction_row_acquired: bool = False

    @classmethod
    def begin(
        cls,
        *,
        live_req,
        temp_req,
        storage,
        state_sub_pool: Optional[str],
        prefix_len: int,
        planned_stop: Optional[int] = None,
        window_evicted_seqlens: Optional[dict[str, int]] = None,
        window_evict_floor: int = 0,
    ) -> "TemporaryKVReservation":
        """Bind a private row and state slot seeded from the live request.

        The caller builds ``temp_req`` with its own ``ReqKvInfo`` (no row) and
        the candidate sequence. The row inherits the live prefix read-only and
        the recurrent state is seeded by the runtime's deferred copy-on-write,
        so the copy is ordered on the forward stream with the forward.
        """
        if state_sub_pool is None:
            raise NotImplementedError(
                "Micro-Extend requires a recurrent state sub-pool (hybrid model)"
            )
        # Claim the live request's window cursor: prefix window rows below it
        # were already freed by the live request and must not be freed again
        # by this reservation's extend.
        if window_evicted_seqlens:
            temp_req.kv.window_evicted_seqlens = dict(window_evicted_seqlens)
        temp_req.kv.window_evict_floor = window_evict_floor
        pool = storage.requests
        if not pool.claim_transaction_capacity():
            raise RuntimeError("Micro-Extend transaction capacity T is exhausted")
        reservation = cls(
            temp_req=temp_req,
            row=-1,
            storage=storage,
            state_sub_pool=state_sub_pool,
            _prefix=prefix_len,
            _transaction_capacity_claimed=True,
        )
        try:
            rows = storage.acquire([temp_req])
            if rows is None:
                raise RuntimeError("no free ReqToTokenPool row for transactional EXTEND")
            reservation.row = int(rows[0])
            pool.mark_transaction_row_acquired()
            reservation._transaction_row_acquired = True
        except BaseException as original_error:
            # If acquire bound a row before failing, release that physical row
            # first. The capacity claim is only returned after the row is
            # confirmed free; otherwise leave the counts intact and take the
            # scheduler's fatal path.
            row_bound = temp_req.kv.req_pool_idx is not None
            if row_bound:
                try:
                    storage.release_row(temp_req)
                except BaseException as release_error:
                    raise FatalMicroExtendResourceError(
                        "transaction row rollback failed after acquire error"
                    ) from release_error
            try:
                pool.release_transaction_capacity(
                    row_acquired=reservation._transaction_row_acquired
                )
            except BaseException as release_error:
                raise FatalMicroExtendResourceError(
                    "transaction capacity rollback failed after acquire error"
                ) from release_error
            reservation._transaction_capacity_claimed = False
            reservation._transaction_row_acquired = False
            raise original_error
        try:
            table = storage.requests.req_to_token
            allocator = _storage_allocator(storage)
            page_size = int(allocator.page_size)
            if page_size > 1 and prefix_len % page_size:
                live_row = _live_row(live_req)
                tail_id = int(table[live_row, prefix_len - 1].item())
                page_base = (tail_id // page_size) * page_size
                mapping = getattr(allocator, "full_to_swa_index_mapping", None)
                if mapping is not None:
                    indices = torch.arange(
                        page_base,
                        page_base + page_size,
                        dtype=torch.int64,
                        device=mapping.device,
                    )
                    reservation._borrowed_mapping_indices = indices
                    reservation._borrowed_mapping_values = mapping[indices].clone()
            table[reservation.row, :prefix_len].copy_(
                table[_live_row(live_req), :prefix_len]
            )
            trace_path = os.environ.get("SGLANG_E067_TRACE_KV_PREFIX_FILE")
            if trace_path:
                source_row = _live_row(live_req)
                source_mapping = [
                    int(x)
                    for x in table[source_row, :prefix_len].detach().cpu().tolist()
                ]
                destination_mapping = [
                    int(x)
                    for x in table[reservation.row, :prefix_len]
                    .detach()
                    .cpu()
                    .tolist()
                ]
                event = {
                    "rid": str(getattr(live_req, "rid", "")),
                    "prefix_len": int(prefix_len),
                    "main_req_row": int(source_row),
                    "transaction_req_row": int(reservation.row),
                    "main_mamba_slot": (
                        int(live_req.kv.mamba_pool_idx.item())
                        if live_req.kv.mamba_pool_idx is not None
                        else None
                    ),
                    "transaction_mamba_slot": (
                        int(temp_req.kv.mamba_pool_idx.item())
                        if temp_req.kv.mamba_pool_idx is not None
                        else None
                    ),
                    "source_prefix_cache_indices": source_mapping,
                    "transaction_prefix_cache_indices": destination_mapping,
                    "prefix_mapping_identical": source_mapping == destination_mapping,
                    "allocator_page_size": int(allocator.page_size),
                }
                fd = os.open(trace_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
                try:
                    os.write(fd, (json.dumps(event, separators=(",", ":")) + "\n").encode())
                finally:
                    os.close(fd)
                tensor_trace = os.environ.get("SGLANG_E067_TRACE_KV_TENSORS_FILE")
                if tensor_trace:
                    # E067's LFM3 attention layers are declared by the model
                    # config. Capture the committed prefix before transaction
                    # Extend so singleton and batch runs can compare A (the
                    # formal Decode KV state) independently of row IDs.
                    kv_pool = allocator.get_kvcache()
                    layer_ids_value = os.environ.get(
                        "SGLANG_E067_TRACE_KV_LAYER_IDS"
                    )
                    if not layer_ids_value:
                        raise RuntimeError(
                            "KV diagnostic requires explicit attention layer IDs"
                        )
                    layer_ids = [int(value) for value in layer_ids_value.split(",")]
                    swa_layer_ids = {
                        int(value) for value in os.environ.get(
                            "SGLANG_E067_TRACE_KV_SWA_LAYER_IDS", ""
                        ).split(",") if value
                    }
                    kv_indices = torch.as_tensor(
                        source_mapping, dtype=torch.int64, device=table.device
                    )
                    kv_tensors = {}
                    for layer_id in layer_ids:
                        key_cache, value_cache = kv_pool.get_kv_buffer(layer_id)
                        layer_indices = (
                            allocator.translate_loc_from_full_to_swa(kv_indices)
                            if layer_id in swa_layer_ids else kv_indices
                        )
                        kv_tensors[f"k_{layer_id}"] = key_cache.index_select(
                            0, layer_indices
                        ).detach().cpu().clone()
                        kv_tensors[f"v_{layer_id}"] = value_cache.index_select(
                            0, layer_indices
                        ).detach().cpu().clone()
                    tensor_base = Path(tensor_trace)
                    tensor_base.parent.mkdir(parents=True, exist_ok=True)
                    tensor_path = tensor_base.with_name(
                        tensor_base.stem + "-" + str(getattr(live_req, "rid", "unknown"))
                        + tensor_base.suffix
                    )
                    torch.save(kv_tensors, tensor_path)
                    tensor_path.with_suffix(tensor_path.suffix + ".json").write_text(
                        json.dumps({
                            "rid": str(getattr(live_req, "rid", "")),
                            "prefix_len": int(prefix_len),
                            "layer_ids": layer_ids,
                            "tensor_file": str(tensor_path),
                        }, indent=2) + "\n"
                    )
            temp_req.kv.kv_allocated_len = prefix_len
            temp_req.kv.kv_committed_len = prefix_len
            # Seed the slot through the native deferred copy-on-write: the
            # model runner copies src -> dst on the forward stream, before the
            # extend writes that slot.
            if live_req.kv.mamba_pool_idx is not None:
                temp_req.kv.mamba_cow_src_index = (
                    live_req.kv.mamba_pool_idx.reshape(1).clone()
                )
                temp_req.kv.mamba_needs_clear = False
        except BaseException:
            reservation.release()
            raise
        return reservation

    # -- native extend allocation --

    def adopt_suffix(self, out_cache_loc: torch.Tensor, span: ExtendSpan) -> None:
        """Record the suffix ids the native extend allocator handed out."""
        if out_cache_loc.numel() != span.length:
            raise RuntimeError(
                "extend allocation does not cover the transaction span: "
                f"{out_cache_loc.numel()} vs {span.length}"
            )
        self._span = span
        self._planned_stop = span.stop
        self._ids = out_cache_loc

    def physical_page_ownership(self) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        """Return reservation-owned FULL/SWA page IDs, excluding borrowed tail."""
        allocator = _storage_allocator(self.storage)
        page_size = int(allocator.page_size)
        if page_size == 1:
            return tuple(), tuple()
        if getattr(allocator, "_swa_req_ring", False):
            # FULL pages still require accounting; ring state is not page-backed.
            pass
        if self._released and self._owned_full_page_ids is not None:
            full_ids = self._owned_full_page_ids
        else:
            stop = int(self.temp_req.kv.kv_allocated_len)
            first_new = ((self._prefix + page_size - 1) // page_size) * page_size
            page_starts = list(range(first_new, stop, page_size))
            if not page_starts:
                self._owned_full_page_ids = tuple()
                return tuple(), tuple()
            table = self.storage.requests.req_to_token
            starts = torch.tensor(page_starts, dtype=torch.int64, device=table.device)
            full_bases = table[self.row, starts].to(torch.int64)
            full_ids = tuple(int(x) for x in full_bases.tolist())
            self._owned_full_page_ids = full_ids
        if any(base <= 0 or base % page_size for base in full_ids):
            raise RuntimeError(f"invalid reservation FULL page bases: {full_ids}")
        mapping = getattr(allocator, "full_to_swa_index_mapping", None)
        if mapping is None or getattr(allocator, "_swa_req_ring", False):
            return full_ids, tuple()
        self._owned_mapping_snapshot = mapping.clone()
        swa_page_ids = []
        for full in full_ids:
            values = mapping[full : full + page_size].to(torch.int64)
            positive = values[values > 0]
            ids = torch.unique(positive // page_size)
            if ids.numel() > 1:
                raise RuntimeError(
                    f"FULL page {full} maps to multiple SWA pages: {ids.tolist()}"
                )
            if ids.numel() == 1:
                swa_page_ids.append((full, int(ids[0].item())))
        if len({swa for _, swa in swa_page_ids}) != len(swa_page_ids):
            raise RuntimeError(f"duplicate reservation SWA page IDs: {swa_page_ids}")
        return full_ids, tuple(swa_page_ids)

    # -- ownership transfer --

    def commit(self, *, req, span: ExtendSpan) -> None:
        """Promote the private suffix ids and recurrent state into the live row."""
        if self._released:
            raise RuntimeError("temporary KV reservation was already released")
        if req.kv.req_pool_idx is None:
            raise ValueError("live request has no request row")
        table = self.storage.requests.req_to_token
        live_row = req.kv.req_pool_idx
        suffix = table[self.row, span.start : span.stop].clone()
        table[live_row, span.start : span.stop].copy_(suffix)
        allocator = _storage_allocator(self.storage)
        page_size = int(allocator.page_size)
        if page_size > 1 and self._borrowed_mapping_indices is not None:
            first_new = ((self._prefix + page_size - 1) // page_size) * page_size
            committed_stop = min(span.stop, first_new)
            # The allocator remaps the complete borrowed tail page while the
            # private extend runs. Preserve mappings for newly committed slots,
            # but restore historical and unused positions from the pre-extend
            # snapshot so Commit cannot mutate earlier cache ownership.
            committed_borrowed_ids = table[
                self.row, self._prefix:committed_stop
            ].to(torch.int64)
            preserve = torch.isin(
                self._borrowed_mapping_indices, committed_borrowed_ids
            )
            restore = ~preserve
            mapping = allocator.full_to_swa_index_mapping
            mapping[self._borrowed_mapping_indices[restore]] = (
                self._borrowed_mapping_values[restore]
            )
            self._borrowed_mapping_snapshot = mapping[
                self._borrowed_mapping_indices
            ].clone()
        old_slot = req.kv.mamba_pool_idx
        new_slot = self.temp_req.kv.mamba_pool_idx
        if new_slot is not None:
            new_slot = new_slot.reshape(1)
            mapping = self.storage.requests.req_index_to_mamba_index_mapping
            mapping[live_row] = new_slot[0].to(mapping.dtype)
            req.kv.mamba_pool_idx = new_slot[0].clone()
            self.temp_req.kv.mamba_pool_idx = old_slot
            self.temp_req.kv.mamba_needs_clear = False
        req.kv.kv_allocated_len = span.stop
        req.kv.kv_committed_len = span.stop
        # Ownership has crossed to the live request. Cleanup below must never
        # free committed KV. The transaction capacity quota is returned only
        # after every physical resource owned by the private row is confirmed
        # released; otherwise keep the quota claimed and fail fatally.
        self._released = True
        errors = []
        state_released = True
        row_released = True
        try:
            self._release_state(self.temp_req)
        except BaseException as exc:
            state_released = False
            errors.append(exc)
        if self.temp_req.kv.req_pool_idx is not None:
            try:
                self.storage.release_row(self.temp_req)
            except BaseException as exc:
                row_released = False
                errors.append(exc)
        if state_released and row_released:
            try:
                self._release_transaction_capacity()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise FatalMicroExtendResourceError(
                "committed reservation cleanup failed"
            ) from ExceptionGroup("committed reservation cleanup failed", errors)

    def release(self) -> None:
        """Give back the private suffix ids, state slot and row."""
        if self._released:
            return
        self._released = True
        errors = []
        tokens_released = True
        mapping_released = True
        state_released = True
        row_released = True
        try:
            # Native allocation records its real frontier on temp_req.kv.  A
            # planned span is not ownership evidence: before allocation
            # succeeds (or if it fails before set_row_len) the row length stays
            # at the borrowed prefix and nothing is freed.
            stop = int(self.temp_req.kv.kv_allocated_len)
            ids = self._ids
            if ids is None and stop > self._prefix:
                # prepare_for_extend may fail after native allocation returned
                # or wrote the row, before adopt_suffix recorded the tensor.
                ids = self.storage.requests.req_to_token[
                    self.row, self._prefix:stop
                ].clone()
            allocator = _storage_allocator(self.storage)
            page_size = int(allocator.page_size)
            if page_size == 1:
                if ids is not None and ids.numel():
                    self.storage.free_tokens(ids.to(torch.int64))
            else:
                # Native paged extend borrows unused slots in the live tail
                # page, but owns every page beginning at the next boundary.
                first_new = ((self._prefix + page_size - 1) // page_size) * page_size
                page_starts = list(range(first_new, stop, page_size))
                if page_starts:
                    table = self.storage.requests.req_to_token
                    starts = torch.tensor(
                        page_starts, dtype=torch.int64, device=table.device
                    )
                    page_bases = table[self.row, starts].to(torch.int64)
                    offsets = torch.arange(
                        page_size, dtype=torch.int64, device=table.device
                    )
                    owned_page_slots = (page_bases[:, None] + offsets).reshape(-1)
                    self.storage.free_tokens(owned_page_slots)
            try:
                if self._borrowed_mapping_indices is not None:
                    allocator = _storage_allocator(self.storage)
                    full_allocator = getattr(allocator, "full_attn_allocator", allocator)
                    page_size = int(full_allocator.page_size)
                    borrowed_page = int(self._borrowed_mapping_indices[0].item()) // page_size
                    free_pages = full_allocator.get_all_free_pages()
                    page_already_released = bool(
                        torch.any(free_pages == borrowed_page).item()
                    )
                    page_already_released = page_already_released or any(
                        torch.any(staged == borrowed_page).item()
                        for staged in getattr(full_allocator, "staged_pages", ())
                    )
                    mapping = allocator.full_to_swa_index_mapping
                    if not page_already_released:
                        mapping[self._borrowed_mapping_indices] = (
                            self._borrowed_mapping_values
                        )
                        self._borrowed_mapping_snapshot = mapping[
                            self._borrowed_mapping_indices
                        ].clone()
                    elif not torch.any(mapping[self._borrowed_mapping_indices]):
                        self._borrowed_mapping_snapshot = mapping[
                            self._borrowed_mapping_indices
                        ].clone()
            except BaseException as exc:
                mapping_released = False
                errors.append(exc)
        except BaseException as exc:
            tokens_released = False
            errors.append(exc)
        try:
            self._release_state(self.temp_req)
        except BaseException as exc:
            state_released = False
            errors.append(exc)
        if self.temp_req.kv.req_pool_idx is not None:
            try:
                self.storage.release_row(self.temp_req)
            except BaseException as exc:
                row_released = False
                errors.append(exc)
        if tokens_released and mapping_released and state_released and row_released:
            try:
                self._release_transaction_capacity()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise FatalMicroExtendResourceError(
                "temporary KV reservation release failed"
            ) from ExceptionGroup("temporary KV reservation release failed", errors)

    def _release_transaction_capacity(self) -> None:
        if not self._transaction_capacity_claimed:
            return
        self.storage.requests.release_transaction_capacity(
            row_acquired=self._transaction_row_acquired
        )
        self._transaction_capacity_claimed = False
        self._transaction_row_acquired = False

    def _release_state(self, req) -> None:
        if req.kv.mamba_pool_idx is None:
            return
        self.storage.release_state(self.state_sub_pool, req)
        mapping = self.storage.requests.req_index_to_mamba_index_mapping
        if req.kv.req_pool_idx is not None:
            mapping[req.kv.req_pool_idx] = 0


def _storage_allocator(storage):
    """Return the native allocator from either storage facade."""
    allocator = getattr(storage, "allocator", None)
    if allocator is None:
        allocator = storage._allocator
    return allocator


def _live_row(live_req) -> int:
    row = live_req.kv.req_pool_idx
    if row is None:
        raise ValueError("live request must own a KV row before Micro-Extend")
    return row


def gather_sequence_scores(
    token_logprobs: Sequence[float], positions: Iterable[int]
) -> tuple[float, ...]:
    """Select conditional token logprobs at requested absolute token positions."""
    positions = tuple(int(p) for p in positions)
    if any(p < 0 or p >= len(token_logprobs) for p in positions):
        raise ValueError("score position is outside computed token logprobs")
    return tuple(float(token_logprobs[p]) for p in positions)


def sequence_score_rows(prefix: int, span_stop: int, score_positions):
    """Map absolute target-token positions to causal input-logprob rows."""
    rows = []
    for position in score_positions:
        if not prefix < position < span_stop:
            raise ValueError(
                f"score position {position} is not a scored target in the uncached span"
            )
        rows.append(position - prefix - 1)
    return rows
