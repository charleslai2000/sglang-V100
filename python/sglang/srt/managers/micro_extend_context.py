"""Synchronous execution scope for native non-overlap Micro-Extend forwards."""

_current_forward_id: str | None = None


def set_current_micro_extend_forward_id(forward_id: str | None) -> str | None:
    """Set the process-local marker and return its previous value."""
    global _current_forward_id
    previous = _current_forward_id
    _current_forward_id = forward_id
    return previous


def get_current_micro_extend_forward_id() -> str | None:
    return _current_forward_id
