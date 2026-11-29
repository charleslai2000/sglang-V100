"""Per-request HiCache trace facts, owned by the scheduler process.

The tree cache records what it actually did for one request (storage query,
staging wait, restore completion, capacity/reclaim) here; the output path turns
those facts plus the request's own counters into the versioned
``hicache_request.v1`` object. Nothing in this module decides anything: a
missing fact stays ``None`` so the telemetry reports ``unknown`` instead of
inventing a value.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, Optional

# Bounded so a long-serving process cannot grow this without limit.
_MAX_TRACES = 4096


class HiCacheRequestTrace:
    """Mutable per-request facts; one instance per (rid, attempt)."""

    __slots__ = (
        "rid",
        "attempt_id",
        "origin",
        "enqueue_ns",
        "query_start_ns",
        "query_end_ns",
        "ready_ns",
        "admission_ns",
        "prefill_finish_ns",
        "matched_tokens",
        "matched_authority",
        "restore_source",
        "restored_tokens",
        "storage_hit_tokens",
        "required_pools",
        "completed_pools",
        "acquired_pools",
        "host_capacity_tokens",
        "host_need_tokens",
        "reclaim_want_tokens",
        "reclaim_released_tokens",
        "reclaim_passes",
        "reclaim_blocked_reason",
        "wait_ms",
        "deferred_reason",
        "failure_reason",
        "durable_proven",
    )

    def __init__(self, rid: str, attempt_id: Optional[int] = None) -> None:
        self.rid = rid
        self.attempt_id = attempt_id
        self.origin: Optional[str] = None
        self.enqueue_ns: Optional[int] = None
        self.query_start_ns: Optional[int] = None
        self.query_end_ns: Optional[int] = None
        self.ready_ns: Optional[int] = None
        self.admission_ns: Optional[int] = None
        self.prefill_finish_ns: Optional[int] = None
        self.matched_tokens: Optional[int] = None
        self.matched_authority: Optional[str] = None
        self.restore_source: Optional[str] = None
        self.restored_tokens: Optional[int] = None
        self.storage_hit_tokens: Optional[int] = None
        self.required_pools: Optional[list[str]] = None
        self.completed_pools: dict[str, int] = {}
        self.acquired_pools: Optional[dict[str, int]] = None
        self.host_capacity_tokens: Optional[int] = None
        self.host_need_tokens: Optional[int] = None
        self.reclaim_want_tokens: Optional[int] = None
        self.reclaim_released_tokens: Optional[int] = None
        self.reclaim_passes: Optional[int] = None
        self.reclaim_blocked_reason: Optional[str] = None
        self.wait_ms: Optional[float] = None
        self.deferred_reason: Optional[str] = None
        self.failure_reason: Optional[str] = None
        # Set only by a path that verified the L3 prefix's durability across
        # every required pool for this exact operation.
        self.durable_proven: Optional[bool] = None

    # ---- recording -------------------------------------------------------

    @staticmethod
    def _now() -> int:
        return time.monotonic_ns()

    def mark_enqueue(self) -> None:
        if self.enqueue_ns is None:
            self.enqueue_ns = self._now()

    def mark_query_start(self) -> None:
        self.mark_enqueue()
        self.query_start_ns = self._now()

    def mark_query_end(self) -> None:
        self.query_end_ns = self._now()

    def mark_ready(self) -> None:
        self.ready_ns = self._now()

    def mark_admission(self) -> None:
        self.admission_ns = self._now()
        if self.enqueue_ns is not None:
            self.wait_ms = (self.admission_ns - self.enqueue_ns) / 1e6

    def mark_prefill_finish(self) -> None:
        if self.prefill_finish_ns is None:
            self.prefill_finish_ns = self._now()

    def note_match(self, *, matched_tokens: int, authority: str) -> None:
        """What the tier match resolved to, and which tier proved it."""
        self.matched_tokens = int(matched_tokens)
        self.matched_authority = str(authority)

    def note_staging(
        self,
        *,
        need_tokens: int,
        capacity_tokens: Optional[int],
        reclaim_want: Optional[int] = None,
        reclaim_released: Optional[int] = None,
        reclaim_passes: Optional[int] = None,
        blocked_reason: Optional[str] = None,
    ) -> None:
        self.host_need_tokens = int(need_tokens)
        if capacity_tokens is not None:
            self.host_capacity_tokens = int(capacity_tokens)
        if reclaim_want is not None:
            self.reclaim_want_tokens = int(reclaim_want)
        if reclaim_released is not None:
            self.reclaim_released_tokens = int(reclaim_released)
        if reclaim_passes is not None:
            self.reclaim_passes = int(reclaim_passes)
        if blocked_reason is not None:
            self.reclaim_blocked_reason = blocked_reason

    def note_restore(
        self,
        *,
        source: str,
        tokens: Optional[int],
        completed_pools: Optional[dict[str, int]] = None,
    ) -> None:
        self.restore_source = source
        if tokens is not None:
            self.restored_tokens = int(tokens)
        if completed_pools:
            self.completed_pools.update(
                {str(name): int(value) for name, value in completed_pools.items()}
            )

    def facts(self) -> dict[str, Any]:
        return {
            "rid": self.rid,
            "prefetch_attempt_id": self.attempt_id,
            "prefetch_origin": self.origin,
            "enqueue_ns": self.enqueue_ns,
            "storage_query_start_ns": self.query_start_ns,
            "storage_query_end_ns": self.query_end_ns,
            "ready_ns": self.ready_ns,
            "admission_ns": self.admission_ns,
            "prefill_finish_ns": self.prefill_finish_ns,
            "matched_tokens": self.matched_tokens,
            "matched_authority": self.matched_authority,
            "restore_source": self.restore_source,
            "restored_tokens": self.restored_tokens,
            "storage_hit_tokens": self.storage_hit_tokens,
            "required_pools": self.required_pools,
            "completed_pools": dict(self.completed_pools),
            "acquired_pools": self.acquired_pools,
            "host_capacity_tokens": self.host_capacity_tokens,
            "host_need_tokens": self.host_need_tokens,
            "reclaim_want_tokens": self.reclaim_want_tokens,
            "reclaim_released_tokens": self.reclaim_released_tokens,
            "reclaim_passes": self.reclaim_passes,
            "reclaim_blocked_reason": self.reclaim_blocked_reason,
            "wait_ms": self.wait_ms,
            "deferred_reason": self.deferred_reason,
            "failure_reason": self.failure_reason,
            "durable_proven": self.durable_proven,
        }


class HiCacheTraceRegistry:
    """Bounded rid -> trace map with per-attempt refresh."""

    def __init__(self, max_entries: int = _MAX_TRACES) -> None:
        self._traces: OrderedDict[str, HiCacheRequestTrace] = OrderedDict()
        self.max_entries = max_entries

    def get_or_create(
        self, rid: str, attempt_id: Optional[int] = None
    ) -> HiCacheRequestTrace:
        trace = self._traces.get(rid)
        if trace is None:
            trace = HiCacheRequestTrace(rid, attempt_id)
            self._traces[rid] = trace
            while len(self._traces) > self.max_entries:
                self._traces.popitem(last=False)
        elif attempt_id is not None:
            trace.attempt_id = attempt_id
        return trace

    def peek(self, rid: str) -> Optional[HiCacheRequestTrace]:
        return self._traces.get(rid)

    def pop(self, rid: str) -> Optional[HiCacheRequestTrace]:
        return self._traces.pop(rid, None)

    def clear(self) -> None:
        self._traces.clear()

    def __len__(self) -> int:
        return len(self._traces)
