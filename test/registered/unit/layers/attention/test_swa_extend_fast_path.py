"""E064-C sliding-window extend fast path: window rail and page plan.

The fast path replaces a full-context extend over the whole sequence with a
256-key window rail. Everything that decides *which* keys a SWA layer reads is
host-side metadata, so it is checked here without a GPU:

  * one row per new token, contiguous and disjoint, exactly ``min(seq, window)``
    keys long (HF semantics: distance <= window - 1),
  * the rail prefix is rebased onto the rail start, which is page aligned,
  * the page plan only ever points at pages the window needs,
  * the batch handed to the paged kernel is a bucket, since the kernel bakes it.

The numerical equivalence of the two kernels is covered separately by
``SGLANG_TL_SWA_EXTEND_VERIFY=1`` against the generic extend kernel.
"""

import types

import pytest
import torch

from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool as _BaseSWAKVPool

PAGE = 256
WINDOW = 256
HEAD_DIM = 128


def _backend(sliding_window_size=WINDOW - 1, pool_tokens=64 * PAGE):
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    backend = object.__new__(TritonAttnBackend)
    backend.page_size = PAGE
    backend.sliding_window_size = sliding_window_size
    backend._swa_stage = {}
    backend._swa_extend_state = None
    backend._swa_extend_batch = None
    backend._swa_extend_window = None
    backend._swa_extend_split_bufs = {}
    backend._swa_extend_paged = None
    backend._swa_extend_paged_warmed = False
    backend.max_kv_splits = 8
    backend.num_head = 16
    backend._swa_extend_ok = True
    backend.forward_metadata = types.SimpleNamespace(
        custom_mask=None, mask_indptr=None
    )
    backend.spec_algorithm = None
    backend.enable_deterministic = False
    backend.dcp_size = 1
    # token ids are the slot ids, so a page index and a slot agree after
    # division; a real pool only relabels them.
    capacity = pool_tokens + PAGE * 64
    backend.req_to_token_pool = types.SimpleNamespace(
        req_to_token=torch.arange(
            64 * capacity, dtype=torch.int32
        ).view(64, capacity)
    )
    backend.token_to_kv_pool = _swa_pool()
    return backend


class _FakeSWAPool(_BaseSWAKVPool):
    """A stand-in that still passes the ``BaseSWAKVPool`` isinstance gate."""

    def __init__(self, dtype=torch.float16):
        self._dtype = dtype

    def get_key_buffer(self, layer_id):
        return torch.zeros(4, dtype=self._dtype)

    def get_value_buffer(self, layer_id):
        return torch.zeros(4, dtype=self._dtype)

    def get_kv_buffer(self, layer_id):
        return self.get_key_buffer(layer_id), self.get_value_buffer(layer_id)

    def set_kv_buffer(self, *args, **kwargs):
        return None

    def get_state_buf_infos(self):
        return []

    def register_mapping(self, *args, **kwargs):
        return None

    def translate_loc_from_full_to_swa(self, kv_indices):
        return kv_indices


def _swa_pool(dtype=torch.float16):
    return _FakeSWAPool(dtype)


def _batch(seq_lens, extend_lens, req_rows=None):
    bs = len(seq_lens)
    req_rows = req_rows if req_rows is not None else list(range(bs))
    return types.SimpleNamespace(
        batch_size=bs,
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        extend_seq_lens_cpu=torch.tensor(extend_lens, dtype=torch.int64),
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64),
    )


@pytest.mark.parametrize(
    "seq_lens,extend_lens",
    [
        ([256], [1]),                      # exactly one window
        ([5000], [1]),                     # long context, single token
        ([5000, 900], [1, 1]),             # variable length batch
        ([5000, 900], [256, 40]),          # short chunk next to a long one
        ([2048], [2048]),                  # fresh request, one full chunk
    ],
)
def test_rail_is_disjoint_and_window_bounded(seq_lens, extend_lens):
    backend = _backend()
    batch = _batch(seq_lens, extend_lens)
    rows = sum(extend_lens)
    state = backend._swa_extend_rail(batch, WINDOW, "cpu")
    assert state["rows"] == rows
    indptr = state["indptr"].tolist()
    assert indptr[0] == 0 and indptr[-1] == state["kv_indices"].numel()
    assert indptr == sorted(indptr)
    lens = (torch.tensor(indptr[1:]) - torch.tensor(indptr[:-1])).tolist()
    expected = []
    for seq, ext in zip(seq_lens, extend_lens):
        pref = seq - ext
        for local in range(ext):
            expected.append(min(pref + local + 1, WINDOW))
    assert lens == expected
    # one row per token: a row must never be empty, and rows must not overlap
    for i in range(rows):
        assert indptr[i + 1] > indptr[i]
    slots = state["kv_indices"].tolist()
    assert len(slots) == sum(lens)


def test_rail_rows_are_contiguous_and_end_on_the_new_token():
    """Row r covers [pos - window + 1, pos]; the last slot is the new token."""
    backend = _backend()
    batch = _batch([5000, 900], [1, 3])
    state = backend._swa_extend_rail(batch, WINDOW, "cpu")
    indptr = state["indptr"].tolist()
    slots = state["kv_indices"].tolist()
    req_rows = batch.req_pool_indices.tolist()
    pos = []
    for seq, ext in zip([5000, 900], [1, 3]):
        pref = seq - ext
        pos.extend(pref + local for local in range(ext))
    req_of_row = []
    for i, ext in enumerate([1, 3]):
        req_of_row.extend([i] * ext)
    for row, (lo, hi) in enumerate(zip(indptr[:-1], indptr[1:])):
        row_slots = slots[lo:hi]
        # a row lists its window's slot ids in order, so consecutive token ids
        assert all(b - a == 1 for a, b in zip(row_slots, row_slots[1:])), (
            "rail row must list contiguous slots in order"
        )
        expected_last = backend.req_to_token_pool.req_to_token[
            req_rows[req_of_row[row]], pos[row]
        ].item()
        assert row_slots[-1] == expected_last


def _layer():
    return types.SimpleNamespace(
        layer_id=4,
        tp_q_head_num=16,
        tp_k_head_num=4,
        qk_head_dim=HEAD_DIM,
        v_head_dim=HEAD_DIM,
        logit_cap=0.0,
        sliding_window_size=WINDOW - 1,
    )


def test_page_plan_covers_only_the_window_and_rebases_the_prefix():
    backend = _backend()
    layer = _layer()
    batch = _batch([5000, 900], [256, 40])
    ctx = backend._swa_extend_paged_ctx(batch, layer)
    table, seq_t, pref_t, qsl_t, max_seq, max_tokens = ctx
    bs = 2
    width = backend._swa_extend_table_width(layer)
    bucket = next(b for b in (1, 2, 4, 8, 16, 32) if b >= bs)
    assert table.shape == (bucket, width)
    assert table.dtype == torch.int32
    starts = [max(0, p - (WINDOW - 1)) // PAGE * PAGE for p in (5000 - 256, 900 - 40)]
    assert all(s % PAGE == 0 for s in starts)
    # rail length is the window plus the new tokens, prefix is rebased onto it
    seq = seq_t.tolist()
    pref = pref_t.tolist()
    ext = [256, 40]
    for i in range(bs):
        assert seq[i] == (5000 - starts[0] if i == 0 else 900 - starts[1])
        assert pref[i] == seq[i] - ext[i]
        # the rail starts page-aligned, so at most one page of dead prefix
        # precedes the window
        if pref[i] >= WINDOW:
            assert 0 <= pref[i] - (WINDOW - 1) < PAGE
        else:
            assert pref[i] == 0 or pref[i] < WINDOW
    # padded rows are inert: zero length, so q_len == 0 there
    qsl = qsl_t.tolist()
    assert qsl[: bs + 1] == [0, 256, 296]
    assert qsl[bs + 1 :] == [296] * (bucket - bs)
    assert max_tokens == 256
    assert max_seq == max(seq)
    # every planned page is a real page of that row's window
    slots = backend.req_to_token_pool.req_to_token
    for i in range(bs):
        row_pages = [int(v) for v in table[i].tolist()]
        for col, page_id in enumerate(row_pages):
            first_slot = starts[i] + col * PAGE
            if first_slot >= starts[i] + seq[i]:
                assert page_id == 0  # beyond the rail: never read
                continue
            expected = int(slots[i, first_slot].item()) // PAGE
            assert page_id == expected


@pytest.mark.parametrize(
    "bs,expected",
    [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (32, 32), (33, None)],
)
def test_batch_bucket(bs, expected):
    from sglang.srt.layers.attention.triton_backend import _SWA_PAGED_BUCKETS

    assert next((b for b in _SWA_PAGED_BUCKETS if b >= bs), None) == expected


def test_window_keys_matches_hf_semantics():
    backend = _backend()
    assert backend._swa_window_keys(_layer()) == WINDOW


def test_table_width_covers_one_chunk_window():
    backend = _backend()
    width = backend._swa_extend_table_width(_layer())
    # one window plus one chunk of new tokens, rounded up, plus a spare page
    assert width == 1 + 8 + 1


def test_blocker_rejects_non_swa_pool_and_non_causal():
    backend = _backend()
    layer = _layer()
    batch = _batch([900], [1])
    batch.forward_mode = types.SimpleNamespace(is_extend=lambda: True)
    batch.extend_prefix_lens_cpu = torch.tensor([899])
    batch.spec_info = None
    reason = backend._swa_extend_blocker(
        layer, batch, False, None, None, None
    )
    assert reason is not None and "causal" in reason

    # a plain (non-SWA) pool has no swa translation
    backend.token_to_kv_pool = types.SimpleNamespace()
    reason = backend._swa_extend_blocker(
        layer, batch, True, None, None, None
    )
    assert reason == "not-swa-pool"

    backend.token_to_kv_pool = _swa_pool()
    assert backend._swa_extend_blocker(layer, batch, True, None, None, None) is None
    # FP8 KV keeps the generic kernel
    backend.token_to_kv_pool = _swa_pool(dtype=torch.uint8)
    assert backend._swa_extend_blocker(layer, batch, True, None, None, None) == "dtype"
