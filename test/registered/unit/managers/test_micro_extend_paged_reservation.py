import pytest
import torch

from sglang.srt.managers.micro_extend import (
    ExtendSpan,
    FatalMicroExtendResourceError,
    TemporaryKVReservation,
)
from sglang.srt.mem_cache.transaction_row_capacity import TransactionRowCapacity
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Allocator:
    page_size = 256

    def __init__(self):
        self.full_to_swa_index_mapping = torch.zeros(9000, dtype=torch.int32)
        self.free_pages = torch.tensor([], dtype=torch.int64)
        self.staged_pages = []

    def get_all_free_pages(self):
        return self.free_pages


class _Requests:
    def __init__(self):
        self.req_to_token = torch.zeros((2, 1024), dtype=torch.int32)
        self.req_to_token[1, :257] = torch.tensor(
            [1000 + i for i in range(255)] + [4000, 5000],
            dtype=torch.int32,
        )
        self.req_index_to_mamba_index_mapping = torch.zeros(2, dtype=torch.int32)


class _CapRequests(_Requests, TransactionRowCapacity):
    def __init__(self):
        _Requests.__init__(self)
        self.size = 2
        self.transaction_reserved_rows = 2
        self.free_slots = [1, 2, 3, 4]
        self._transaction_capacity_in_use = 0
        self._transaction_rows_in_use = 0


class _Storage:
    def __init__(self, *, capacity=False):
        self.allocator = _Allocator()
        self.requests = _CapRequests() if capacity else _Requests()
        self.freed = []
        self.released_rows = []
        self.released_states = []
        self.fail_release_row = False

    def free_tokens(self, ids):
        self.freed.append(ids.clone())

    def release_state(self, sub_pool, req):
        self.released_states.append((sub_pool, req))
        req.kv.mamba_pool_idx = None

    def release_row(self, req):
        self.released_rows.append(req.kv.req_pool_idx)
        if self.fail_release_row:
            raise RuntimeError("injected release_row failure")
        req.kv.req_pool_idx = None


class _KV:
    def __init__(self, row, allocated_len):
        self.req_pool_idx = row
        self.kv_allocated_len = allocated_len
        self.kv_committed_len = 0
        self.mamba_pool_idx = torch.tensor(11)


class _Req:
    def __init__(self, row, allocated_len):
        self.kv = _KV(row, allocated_len)


def _reservation(prefix=255, stop=257, *, capacity=False):
    storage = _Storage(capacity=capacity)
    allocator = storage.allocator
    mapping_stop = 3840 + (prefix % 256)
    allocator.full_to_swa_index_mapping[3840:mapping_stop] = torch.arange(
        7000, 7000 + mapping_stop - 3840
    )
    original_mapping = allocator.full_to_swa_index_mapping[3840:4096].clone()
    temp = _Req(1, stop)
    reservation = TemporaryKVReservation(
        temp_req=temp,
        row=1,
        storage=storage,
        state_sub_pool="mamba",
        _prefix=prefix,
        _planned_stop=stop,
        _span=ExtendSpan(prefix, stop),
        _ids=torch.tensor([4000, 5000][: stop - prefix]),
        _borrowed_mapping_indices=torch.arange(3840, 4096),
        _borrowed_mapping_values=original_mapping,
    )
    return storage, reservation, original_mapping


def test_transaction_capacity_shares_rows_and_preserves_ordinary_limit():
    from sglang.srt.mem_cache.transaction_row_capacity import TransactionRowCapacity

    pool = object.__new__(TransactionRowCapacity)
    pool.size = 2
    pool.transaction_reserved_rows = 2
    pool.free_slots = [1, 2, 3, 4]
    pool._transaction_capacity_in_use = 0
    pool._transaction_rows_in_use = 0

    assert pool.schedulable_available_size() == 2
    assert pool.claim_transaction_capacity()
    assert pool.claim_transaction_capacity()
    assert not pool.claim_transaction_capacity()
    pool.free_slots.remove(1)
    pool.mark_transaction_row_acquired()
    assert pool.schedulable_available_size() == 2
    pool.free_slots.remove(2)
    pool.mark_transaction_row_acquired()
    assert pool.schedulable_available_size() == 2

    # C ordinary rows may still be allocated from the same shared free sequence.
    pool.free_slots.remove(3)
    assert pool.schedulable_available_size() == 1
    pool.free_slots.remove(4)
    assert pool.schedulable_available_size() == 0
    pool.free_slots.append(1)
    pool.release_transaction_capacity(row_acquired=True)
    assert pool.schedulable_available_size() == 0
    pool.free_slots.append(2)
    pool.release_transaction_capacity(row_acquired=True)
    assert pool.schedulable_available_size() == 0


def test_discard_frees_only_new_pages_and_restores_borrowed_window_page():
    storage, reservation, original_mapping = _reservation()
    storage.requests.req_to_token[1, 256] = 5120
    storage.allocator.full_to_swa_index_mapping[5120:5376] = torch.arange(8192, 8448)
    assert reservation.physical_page_ownership() == ((5120,), ((5120, 32),))
    storage.allocator.full_to_swa_index_mapping[3840:4096].fill_(0)
    reservation.release()
    assert len(storage.freed) == 1
    assert storage.freed[0].tolist() == list(range(5120, 5376))
    assert torch.equal(storage.allocator.full_to_swa_index_mapping[3840:4096], original_mapping)
    assert storage.released_rows == [1]
    assert len(storage.released_states) == 1


def test_discard_does_not_restore_mapping_into_a_released_borrowed_page():
    storage, reservation, original_mapping = _reservation()
    storage.allocator.full_to_swa_index_mapping[3840:4096].fill_(0)
    storage.allocator.free_pages = torch.tensor([15], dtype=torch.int64)
    reservation.release()
    assert not torch.any(storage.allocator.full_to_swa_index_mapping[3840:4096])
    assert torch.equal(
        original_mapping,
        torch.cat((torch.arange(7000, 7255), torch.tensor([0], dtype=torch.int32))),
    )


def test_discard_does_not_restore_mapping_into_a_staged_borrowed_page():
    storage, reservation, original_mapping = _reservation()
    storage.allocator.full_to_swa_index_mapping[3840:4096].fill_(0)
    storage.allocator.staged_pages = [torch.tensor([15], dtype=torch.int64)]
    reservation.release()
    assert not torch.any(storage.allocator.full_to_swa_index_mapping[3840:4096])
    assert torch.equal(
        original_mapping,
        torch.cat((torch.arange(7000, 7255), torch.tensor([0], dtype=torch.int32))),
    )


def test_discard_with_only_borrowed_tail_page_frees_no_kv_page():
    storage, reservation, original_mapping = _reservation(prefix=254, stop=256)
    reservation._ids = torch.tensor([4000, 4001])
    reservation.release()
    assert storage.freed == []
    assert torch.equal(storage.allocator.full_to_swa_index_mapping[3840:4096], original_mapping)


def test_commit_transfers_new_suffix_and_does_not_free_pages():
    storage, reservation, _ = _reservation()
    live = _Req(0, 255)
    storage.requests.req_to_token[0, :255].copy_(storage.requests.req_to_token[1, :255])
    storage.requests.req_to_token[1, 254:257] = torch.tensor([3841, 4095, 5120])
    original_mapping = storage.allocator.full_to_swa_index_mapping[3840:4096].clone()
    # Model allocator updates after the reservation took its original snapshot.
    storage.allocator.full_to_swa_index_mapping[4095] = 8191
    storage.allocator.full_to_swa_index_mapping[5120:5376] = torch.arange(8192, 8448)
    reservation.commit(req=live, span=ExtendSpan(start=255, stop=257))
    assert storage.freed == []
    assert storage.requests.req_to_token[0, 255:257].tolist() == [4095, 5120]
    assert live.kv.kv_allocated_len == 257
    assert storage.released_rows == [1]
    assert torch.equal(
        storage.allocator.full_to_swa_index_mapping[3840:4095],
        original_mapping[:255],
    )
    assert storage.allocator.full_to_swa_index_mapping[4095].item() == 8191
    assert storage.allocator.full_to_swa_index_mapping[4096].item() == 0
    assert storage.allocator.full_to_swa_index_mapping[5120].item() == 8192


def _claim_and_hold_capacity(storage, reservation):
    assert storage.requests.claim_transaction_capacity()
    storage.requests.free_slots.remove(reservation.row)
    storage.requests.mark_transaction_row_acquired()
    reservation._transaction_capacity_claimed = True
    reservation._transaction_row_acquired = True


def test_release_row_failure_does_not_return_transaction_capacity():
    storage, reservation, _ = _reservation(capacity=True)
    _claim_and_hold_capacity(storage, reservation)
    storage.fail_release_row = True

    with pytest.raises(FatalMicroExtendResourceError):
        reservation.release()

    assert storage.requests._transaction_capacity_in_use == 1
    assert storage.requests._transaction_rows_in_use == 1
    assert reservation._transaction_capacity_claimed
    assert reservation._transaction_row_acquired
    assert reservation.temp_req.kv.req_pool_idx == 1


def test_commit_release_row_failure_does_not_return_transaction_capacity():
    storage, reservation, _ = _reservation(capacity=True)
    _claim_and_hold_capacity(storage, reservation)
    live = _Req(0, 255)
    storage.requests.req_to_token[0, :255].copy_(storage.requests.req_to_token[1, :255])
    storage.fail_release_row = True

    with pytest.raises(FatalMicroExtendResourceError):
        reservation.commit(req=live, span=ExtendSpan(start=255, stop=257))

    assert storage.requests._transaction_capacity_in_use == 1
    assert storage.requests._transaction_rows_in_use == 1
    assert reservation._transaction_capacity_claimed
    assert reservation._transaction_row_acquired
    assert reservation.temp_req.kv.req_pool_idx == 1


def test_release_uses_real_allocation_not_planned_stop():
    storage, reservation, _ = _reservation(prefix=255, stop=257, capacity=True)
    _claim_and_hold_capacity(storage, reservation)
    # Native allocation never advanced the temporary row frontier.
    reservation.temp_req.kv.kv_allocated_len = 255
    reservation._ids = None
    reservation._planned_stop = 257

    reservation.release()

    assert storage.freed == []
    assert storage.released_rows == [1]
    assert storage.requests._transaction_capacity_in_use == 0
    assert storage.requests._transaction_rows_in_use == 0


def test_release_fallback_recovers_actual_allocated_page_without_adopt():
    storage, reservation, _ = _reservation(prefix=255, stop=512, capacity=True)
    _claim_and_hold_capacity(storage, reservation)
    # Simulate prepare_for_extend having allocated the suffix page and advanced
    # kv_allocated_len, then raised before adopt_suffix recorded _ids.
    storage.requests.req_to_token[1, 256] = 5120
    storage.allocator.full_to_swa_index_mapping[5120:5376] = torch.arange(
        8192, 8448
    )
    reservation.temp_req.kv.kv_allocated_len = 512
    reservation._ids = None
    reservation._span = None
    reservation._planned_stop = 768
    reservation._prefix = 255

    reservation.release()

    assert len(storage.freed) == 1
    assert storage.freed[0].tolist() == list(range(5120, 5376))
    assert storage.released_rows == [1]
    assert storage.requests._transaction_capacity_in_use == 0
    assert storage.requests._transaction_rows_in_use == 0
