"""Pure per-request HiCache telemetry derivation (``hicache_request.v1``).

Observational only: the object is built from scheduler-owned counters plus the
tree cache's trace facts, is never read back by the scheduler, and reports
``unknown`` (``None``) wherever the facts do not prove a value. In particular a
durable/avoidable-recompute figure is only published when the matching path
verified the matched prefix across every required pool for that exact operation.

Reused field set (from the sibling lineage's ``hicache_request.v1``): tier token
counts and their conservation, matched-prefix authority, restore outcome, stage
latencies, per-pool completion, capacity/reclaim, wait and failure reasons.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

HICACHE_TELEMETRY_SCHEMA = "hicache_request.v1"

# Where the served prefix came from, in precedence order.
MATCH_SOURCES = ("device", "host", "l3_via_host", "l3", "mixed", "newly_prefilled")
RESTORE_SOURCES = (
    "l3",
    "l3_via_host_staging",
    "host",
    "device",
    "none",
    "unknown",
)
STAGE_NAMES = (
    "storage_query",
    "prefetch_to_ready",
    "ready_to_admission",
    "admission_to_prefill_finish",
)
OUTCOMES = ("complete", "partial", "invalid")


def _duration_seconds(
    start: Optional[int], end: Optional[int]
) -> Optional[float]:
    if start is None or end is None or start > end:
        return None
    return (end - start) / 1e9


def derive_accounting(
    *,
    prompt_tokens: Optional[int],
    l1_tokens: Optional[int],
    l2_tokens: Optional[int],
    l3_tokens: Optional[int],
    durable_reusable_prefix_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Token conservation and the avoidable-recompute credit.

    ``avoidable_recompute_tokens`` stays ``None`` unless a durable reusable
    prefix was proven for this request: an unproven bound would turn a guess
    into a performance claim.
    """
    raw = (prompt_tokens, l1_tokens, l2_tokens, l3_tokens)
    if any(value is None for value in raw) or not all(
        isinstance(value, int) and value >= 0 for value in raw
    ):
        return {
            "cached_tokens": None,
            "newly_prefilled_tokens": None,
            "avoidable_recompute_tokens": None,
            "tier_conservation_valid": False,
            "avoidable_upper_bound_valid": None,
        }
    cached = l1_tokens + l2_tokens + l3_tokens
    newly_prefilled = prompt_tokens - cached
    valid = newly_prefilled >= 0 and cached + newly_prefilled == prompt_tokens
    if not valid:
        return {
            "cached_tokens": cached,
            "newly_prefilled_tokens": None,
            "avoidable_recompute_tokens": None,
            "tier_conservation_valid": False,
            "avoidable_upper_bound_valid": None,
        }
    if (
        durable_reusable_prefix_tokens is None
        or not isinstance(durable_reusable_prefix_tokens, int)
        or durable_reusable_prefix_tokens < 0
    ):
        avoidable = None
    else:
        avoidable = max(
            0, min(prompt_tokens, durable_reusable_prefix_tokens) - cached
        )
    return {
        "cached_tokens": cached,
        "newly_prefilled_tokens": newly_prefilled,
        "avoidable_recompute_tokens": avoidable,
        "tier_conservation_valid": valid,
        "avoidable_upper_bound_valid": (
            None
            if avoidable is None
            else 0 <= avoidable <= newly_prefilled
        ),
    }


def classify_match_source(
    *,
    l1_tokens: Optional[int],
    l2_tokens: Optional[int],
    l3_tokens: Optional[int],
    matched_tokens: Optional[int],
    restore_source: Optional[str],
) -> Optional[str]:
    """The tier that served the matched prefix, never inferred beyond the facts.

    ``l3_tokens`` is the authoritative L3 share even when those pages were read
    into host memory first: staging is transport, not a new source. A prefix
    matched partly on more than one tier is reported as ``mixed`` rather than
    rounded to the largest one.
    """
    if matched_tokens is None or matched_tokens <= 0:
        return "newly_prefilled" if matched_tokens == 0 else None
    shares = [
        tokens
        for tokens in (l1_tokens, l2_tokens, l3_tokens)
        if tokens is not None and tokens > 0
    ]
    if l3_tokens and l3_tokens > 0:
        if restore_source in ("l3_via_host_staging", "l3"):
            pass  # L3 attribution survives the host-staging hop
    if not shares:
        # No tier claims the match: the request matched newly prefilled tokens.
        return "newly_prefilled"
    if len(shares) > 1:
        return "mixed"
    if l3_tokens and l3_tokens == shares[0]:
        return "l3_via_host" if restore_source == "l3_via_host_staging" else "l3"
    if l2_tokens and l2_tokens == shares[0]:
        return "host"
    return "device"


def build_request_telemetry(facts: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble one versioned telemetry object from request + trace facts."""
    prompt_tokens = facts.get("prompt_tokens")
    l1 = facts.get("l1_tokens")
    l2 = facts.get("l2_tokens")
    l3 = facts.get("l3_tokens")
    matched = facts.get("matched_tokens")
    restore_source = facts.get("restore_source")

    invalid_reason = facts.get("invalid_reason")
    observed_attempt = facts.get("observed_attempt_id")
    expected_attempt = facts.get("prefetch_attempt_id")
    if (
        invalid_reason is None
        and expected_attempt is not None
        and observed_attempt is not None
        and observed_attempt != expected_attempt
    ):
        invalid_reason = "attempt_mismatch"

    # Two independent clock domains are reported separately and never chained:
    # the cache trace is monotonic-ns, the request time stats are realtime
    # seconds. A cross-domain duration would be meaningless.
    trace_ts = (
        facts.get("enqueue_ns"),
        facts.get("storage_query_start_ns"),
        facts.get("storage_query_end_ns"),
        facts.get("ready_ns"),
    )
    for index in range(len(trace_ts) - 1):
        start, end = trace_ts[index], trace_ts[index + 1]
        if start is not None and end is not None and start > end:
            invalid_reason = "clock_order"
            break
    request_ts = (
        facts.get("request_created_s"),
        facts.get("request_first_token_s"),
        facts.get("request_finished_s"),
    )
    for index in range(len(request_ts) - 1):
        start, end = request_ts[index], request_ts[index + 1]
        if start is not None and end is not None and start > end:
            invalid_reason = "clock_order"
            break

    durable = facts.get("durable_proven")
    durable_tokens = None
    if durable is True and isinstance(matched, int) and matched >= 0:
        durable_tokens = matched

    accounting = derive_accounting(
        prompt_tokens=prompt_tokens,
        l1_tokens=l1,
        l2_tokens=l2,
        l3_tokens=l3,
        durable_reusable_prefix_tokens=durable_tokens,
    )
    if invalid_reason is None and not accounting["tier_conservation_valid"]:
        invalid_reason = "tier_nonconservation"

    if invalid_reason in ("attempt_mismatch", "clock_order", "tier_nonconservation"):
        stage = {}
        request_stage = {}
    else:
        stage = {}
        for name, start_key, end_key in (
            ("storage_query", "storage_query_start_ns", "storage_query_end_ns"),
            ("prefetch_to_ready", "enqueue_ns", "ready_ns"),
        ):
            duration = _duration_seconds(facts.get(start_key), facts.get(end_key))
            if duration is not None:
                stage[name] = round(duration, 6)
        request_stage = {}
        for name, start_key, end_key in (
            ("request_to_first_token", "request_created_s", "request_first_token_s"),
            ("first_token_to_finish", "request_first_token_s", "request_finished_s"),
        ):
            start = facts.get(start_key)
            end = facts.get(end_key)
            if start is not None and end is not None and end >= start:
                request_stage[name] = round(end - start, 6)

    completed_pools = {
        str(name): int(value)
        for name, value in (facts.get("completed_pools") or {}).items()
    }
    required_pools = list(facts.get("required_pools") or [])
    hybrid_complete: Optional[bool]
    if not required_pools:
        hybrid_complete = None
    else:
        hybrid_complete = all(
            completed_pools.get(pool, 0) > 0 for pool in required_pools
        )

    partial_reason: Optional[str] = None
    if invalid_reason in (
        "attempt_mismatch",
        "clock_order",
        "tier_nonconservation",
    ):
        outcome = "invalid"
    else:
        lifecycle_complete = all(
            facts.get(key) is not None
            for key in (
                "enqueue_ns",
                "storage_query_start_ns",
                "storage_query_end_ns",
                "ready_ns",
            )
        )
        if not accounting["tier_conservation_valid"]:
            outcome = "invalid"
            invalid_reason = "tier_nonconservation"
        elif (
            lifecycle_complete
            and durable_tokens is not None
            and hybrid_complete is not False
        ):
            outcome = "complete"
        else:
            outcome = "partial"
            if durable_tokens is None:
                partial_reason = "durable_unknown"
            elif not lifecycle_complete:
                partial_reason = "lifecycle_missing"
            elif hybrid_complete is False:
                partial_reason = "pools_incomplete"
    if outcome == "complete":
        partial_reason = None

    return {
        "schema": HICACHE_TELEMETRY_SCHEMA,
        "rid": facts.get("rid"),
        "prefetch_attempt_id": facts.get("prefetch_attempt_id"),
        "prefetch_origin": facts.get("prefetch_origin"),
        "prompt_tokens": prompt_tokens,
        "l1_tokens": l1,
        "l2_tokens": l2,
        "l3_tokens": l3,
        "cached_tokens": accounting["cached_tokens"],
        "newly_prefilled_tokens": accounting["newly_prefilled_tokens"],
        "matched_prefix_tokens": matched,
        "matched_source": classify_match_source(
            l1_tokens=l1,
            l2_tokens=l2,
            l3_tokens=l3,
            matched_tokens=matched,
            restore_source=restore_source,
        ),
        "restore_source": restore_source,
        "restored_tokens": facts.get("restored_tokens"),
        "storage_hit_tokens": facts.get("storage_hit_tokens"),
        "durable_reusable_prefix_tokens": durable_tokens,
        "avoidable_recompute_tokens": accounting["avoidable_recompute_tokens"],
        "tier_conservation_valid": accounting["tier_conservation_valid"],
        "required_pools": required_pools,
        "completed_pools": completed_pools,
        "acquired_pools": facts.get("acquired_pools"),
        "hybrid_restore_complete": hybrid_complete,
        "host_capacity_tokens": facts.get("host_capacity_tokens"),
        "host_need_tokens": facts.get("host_need_tokens"),
        "reclaim_want_tokens": facts.get("reclaim_want_tokens"),
        "reclaim_released_tokens": facts.get("reclaim_released_tokens"),
        "reclaim_passes": facts.get("reclaim_passes"),
        "reclaim_blocked_reason": facts.get("reclaim_blocked_reason"),
        "wait_ms": facts.get("wait_ms"),
        "deferred_reason": facts.get("deferred_reason"),
        "failure_reason": facts.get("failure_reason"),
        "stage_latency_seconds": stage,
        "request_stage_seconds": request_stage,
        "outcome": outcome,
        "partial_reason": partial_reason,
        "invalid_reason": invalid_reason,
    }
