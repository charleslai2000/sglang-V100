"""Synchronous execution scope for native Micro-Extend forwards."""

from contextvars import ContextVar


micro_extend_forward_id: ContextVar[str | None] = ContextVar(
    "micro_extend_forward_id", default=None
)
