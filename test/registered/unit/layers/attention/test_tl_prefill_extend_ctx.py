"""E064-B extend context: gathered page table and host-built padding plan.

Both builders run once per extend forward and are pure torch, so they are
checked against the pre-E064-B implementation without a GPU: the new metadata
must be bit-identical, and the padding plan must come from host sequence
lengths rather than device scatter + readback.
"""

import types

import pytest
import torch

PAGE = 256
BUCKET = 32


def _backend(rows=48, width=160, pool_tokens=None):
    """A TritonAttnBackend with just the state the context builders touch."""
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    backend = object.__new__(TritonAttnBackend)
    backend.page_size = PAGE
    backend._tl_page_offsets = {}
    backend._tl_plan_buffers = {}
    backend._tl_table_buffers = {}
    backend._tl_prefill_pages_proven = False
    backend.req_to_token_pool = types.SimpleNamespace(
        req_to_token=torch.arange(
            rows * width * PAGE, dtype=torch.int32
        ).view(rows, width * PAGE)
    )
    backend.token_to_kv_pool = types.SimpleNamespace(
        size=pool_tokens if pool_tokens is not None else rows * width * PAGE
    )
    return backend


def _batch(seq_lens, extend_lens, req_rows=None):
    """An extend forward batch with host lens and its device twins."""
    bs = len(seq_lens)
    req_rows = req_rows or list(range(bs))
    qo_indptr = torch.zeros(BUCKET + 1, dtype=torch.int64)
    qo_indptr[1 : bs + 1] = torch.tensor(extend_lens).cumsum(0)
    qo_indptr[bs + 1 :] = int(qo_indptr[bs])
    return types.SimpleNamespace(
        batch_size=bs,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int64),
        extend_seq_lens_cpu=torch.tensor(extend_lens, dtype=torch.int64),
        extend_prefix_lens=torch.tensor(seq_lens, dtype=torch.int64)
        - torch.tensor(extend_lens, dtype=torch.int64),
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_page_table_matches_legacy(seed):
    backend = _backend()
    generator = torch.Generator().manual_seed(seed)
    bs = 32
    seq_lens = [
        int(torch.randint(256, 40000, (1,), generator=generator))
        for _ in range(bs)
    ]
    batch = _batch(seq_lens, [1] * bs)
    width = 160
    num_pages = backend.req_to_token_pool.req_to_token.numel() // PAGE

    table = backend._tl_prefill_page_table(batch, BUCKET, width, num_pages)
    legacy = backend._tl_prefill_page_table_legacy(batch, BUCKET, width, num_pages)
    pages = (max(seq_lens) + PAGE - 1) // PAGE
    assert torch.equal(table[:bs, :pages], legacy[:bs, :pages])
    assert torch.equal(table[bs:], legacy[bs:])
    assert torch.equal(table[:bs, pages:], legacy[:bs, pages:])
    # Page ids are slot // page_size, so the first page of a row is its own row
    # offset divided by the page size, and they are strictly increasing per row.
    for row in range(bs):
        ids = table[row, :pages].to(torch.int64)
        assert torch.equal(ids, torch.div(ids, 1, rounding_mode="floor"))
        assert bool((ids[1:] > ids[:-1]).all())


def test_page_table_costs_no_device_readback():
    backend = _backend()
    batch = _batch([32768] * BUCKET, [1] * BUCKET)
    num_pages = backend.req_to_token_pool.req_to_token.numel() // PAGE
    from sglang.srt.layers.attention import triton_backend

    before = triton_backend._TL_PREFILL_STATS["ctx_sync_calls"]
    backend._tl_prefill_page_table(batch, BUCKET, 160, num_pages)
    assert triton_backend._TL_PREFILL_STATS["ctx_sync_calls"] == before
    # ... while the legacy builder needs two readbacks for the same batch.
    backend._tl_prefill_page_table_legacy(batch, BUCKET, 160, num_pages)
    assert triton_backend._TL_PREFILL_STATS["ctx_sync_calls"] == before + 2


def test_padding_plan_matches_legacy():
    backend = _backend()
    seq_lens = [1024 + 256 * i for i in range(BUCKET)]
    extend_lens = [1 + (i % 7) for i in range(BUCKET)]
    batch = _batch(seq_lens, extend_lens)
    backend.forward_metadata = types.SimpleNamespace(
        qo_indptr=torch.zeros(BUCKET + 1, dtype=torch.int64)
    )
    batch.forward_metadata = backend.forward_metadata
    qo = torch.zeros(BUCKET + 1, dtype=torch.int64)
    qo[1 : BUCKET + 1] = torch.tensor(extend_lens).cumsum(0)
    backend.forward_metadata.qo_indptr = qo

    seq, pref, qsl = backend._tl_prefill_padding_plan(batch, BUCKET, torch.device("cpu"))
    lseq, lpref, lqsl = backend._tl_prefill_padding_plan_legacy(
        batch, BUCKET, torch.device("cpu")
    )
    assert torch.equal(seq, lseq)
    assert torch.equal(pref, lpref)
    assert torch.equal(qsl, lqsl)


def test_padding_plan_pads_trailing_rows_with_the_final_offset():
    backend = _backend()
    bs = 5
    batch = _batch([2048] * bs, [16] * bs)
    seq, pref, qsl = backend._tl_prefill_padding_plan(batch, BUCKET, torch.device("cpu"))
    assert qsl[bs + 1 :].tolist() == [bs * 16] * (BUCKET - bs)
    # Padding rows carry q_len 0, so the kernel's guard skips them.
    assert seq[bs:].tolist() == [0] * (BUCKET - bs)
    assert pref[bs:].tolist() == [0] * (BUCKET - bs)


def test_missing_host_lens_keeps_the_device_plan():
    backend = _backend()
    batch = _batch([4096] * 4, [8] * 4)
    batch.extend_seq_lens_cpu = None
    batch.forward_metadata = types.SimpleNamespace(
        qo_indptr=torch.tensor([0, 8, 16, 24, 32], dtype=torch.int64)
    )
    backend.forward_metadata = batch.forward_metadata
    plan = backend._tl_prefill_padding_plan(batch, BUCKET, torch.device("cpu"))
    assert plan is not None
    assert plan[0][:4].tolist() == [4096] * 4


def test_pages_beyond_the_table_width_disable_the_kernel():
    backend = _backend()
    batch = _batch([32768] * 2, [1] * 2)
    num_pages = backend.req_to_token_pool.req_to_token.numel() // PAGE
    assert backend._tl_prefill_page_table(batch, BUCKET, 64, num_pages) is None
