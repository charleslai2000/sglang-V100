"""Ownership accounting for synchronous Micro-Extend request rows."""


class TransactionRowCapacity:
    """Bound transaction ownership while sharing the native row free-list."""

    transaction_reserved_rows: int
    size: int

    def _init_transaction_row_capacity(self) -> None:
        self._transaction_capacity_in_use = 0
        self._transaction_rows_in_use = 0

    def claim_transaction_capacity(self) -> bool:
        """Claim one of T concurrent transaction permits without a row partition."""
        if self._transaction_capacity_in_use >= self.transaction_reserved_rows:
            return False
        self._transaction_capacity_in_use += 1
        return True

    def mark_transaction_row_acquired(self) -> None:
        if self._transaction_rows_in_use >= self._transaction_capacity_in_use:
            raise RuntimeError("transaction row acquired without a capacity claim")
        self._transaction_rows_in_use += 1

    def release_transaction_capacity(self, *, row_acquired: bool) -> None:
        if self._transaction_capacity_in_use <= 0:
            raise RuntimeError("transaction capacity released more than once")
        if row_acquired:
            if self._transaction_rows_in_use <= 0:
                raise RuntimeError("transaction row ownership count underflow")
            self._transaction_rows_in_use -= 1
        self._transaction_capacity_in_use -= 1

    def available_size(self) -> int:
        return len(self.free_slots)

    def schedulable_available_size(self) -> int:
        """Free shared rows ordinary work may take, bounded by C."""
        physical_used = self.size + self.transaction_reserved_rows - self.available_size()
        ordinary_used = max(0, physical_used - self._transaction_rows_in_use)
        ordinary_headroom = max(0, self.size - ordinary_used)
        return min(self.available_size(), ordinary_headroom)

    def assert_no_live_transactions(self) -> None:
        if self._transaction_capacity_in_use or self._transaction_rows_in_use:
            raise RuntimeError(
                "cannot clear ReqToTokenPool with live Micro-Extend transactions"
            )
