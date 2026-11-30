import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0),
    reason="The grouped TileLang decoder requires an NVIDIA V100",
)


@pytest.mark.parametrize("cache_dtype", [torch.float16, torch.float8_e5m2])
def test_grouped_decode_matches_paged_reference(cache_dtype):
    from sglang.srt.layers.attention.tilelang_fa_v100 import (
        grouped_decode_forward,
    )

    torch.manual_seed(7)
    tokens = 257
    page_size = 16
    pages = math.ceil(tokens / page_size)
    heads = 6
    dim = 256
    k_scale = 0.75
    v_scale = 1.25

    q = torch.randn(1, heads, dim, device="cuda", dtype=torch.float16)
    logical_k = torch.randn(
        pages,
        page_size,
        1,
        dim,
        device="cuda",
        dtype=torch.float16,
    ).to(cache_dtype)
    logical_v = torch.randn_like(logical_k.to(torch.float16)).to(cache_dtype)
    permutation = torch.randperm(pages, device="cuda")
    physical_k = torch.empty_like(logical_k)
    physical_v = torch.empty_like(logical_v)
    physical_k[permutation] = logical_k
    physical_v[permutation] = logical_v
    page_table = permutation.to(torch.int32).view(1, -1)
    seq_lens = torch.tensor([tokens], device="cuda", dtype=torch.int32)

    actual = grouped_decode_forward(
        q,
        physical_k,
        physical_v,
        page_table,
        seq_lens,
        softmax_scale=dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )

    dense_k = logical_k.flatten(0, 1)[:tokens, 0].float() * k_scale
    dense_v = logical_v.flatten(0, 1)[:tokens, 0].float() * v_scale
    scores = torch.einsum("bhd,nd->bhn", q.float(), dense_k) * dim**-0.5
    expected = torch.softmax(scores, dim=-1) @ dense_v

    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("block_m,threads", [(32, 256)])
def test_grouped_decode_lfm3_shape_matches_reference(block_m, threads):
    """LFM3 FULL-attention decode geometry, including CUDA-graph bucket padding.

    The Triton backend's TileLang decode path compiles exactly this shape
    (GQA 16/4, head_dim 128, page 256) with block_m=32/threads=256, and relies
    on zero-length rows producing zero output so a padded batch bucket is safe.
    """
    from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
        get_paged_decode_kernels,
    )

    torch.manual_seed(17)
    lengths = [1536, 777, 300, 1, 0]
    batch = 8
    page_size = 256
    heads, heads_kv, dim = 16, 4, 128
    group = heads // heads_kv
    max_blocks = 8
    num_pages = 8 * batch
    scale = dim**-0.5

    k_cache = torch.randn(
        num_pages, page_size, heads_kv, dim, device="cuda", dtype=torch.float16
    ) * 0.1
    v_cache = torch.randn(
        num_pages, page_size, heads_kv, dim, device="cuda", dtype=torch.float16
    ) * 0.1
    q = torch.randn(batch, heads, dim, device="cuda", dtype=torch.float16)

    page_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
    cursor = 0
    for row, length in enumerate(lengths):
        pages = -(-length // page_size)
        page_table[row, :pages] = torch.arange(
            cursor, cursor + pages, device="cuda", dtype=torch.int32
        )
        cursor += pages
    seq_lens = torch.zeros(batch, device="cuda", dtype=torch.int32)
    seq_lens[: len(lengths)] = torch.tensor(lengths, device="cuda", dtype=torch.int32)

    partial, combine, _max_splits = get_paged_decode_kernels(
        batch=batch,
        heads=heads,
        heads_kv=heads_kv,
        dim=dim,
        page_size=page_size,
        num_pages=num_pages,
        max_blocks=max_blocks,
        block_m=block_m,
        threads=threads,
    )
    lut = torch.empty(256, dtype=torch.float16, device="cuda")
    # Decode reads the whole row: the window start (KvStart) is 0.
    kv_start = torch.zeros_like(seq_lens)
    partial_o, partial_lse = partial(
        q,
        k_cache,
        v_cache,
        lut,
        page_table,
        seq_lens,
        kv_start,
        float(scale),
        1.0,
        1.0,
    )
    actual = combine(partial_o, partial_lse, seq_lens)

    expected = torch.zeros(batch, heads, dim, device="cuda", dtype=torch.float32)
    for row, length in enumerate(lengths):
        if length == 0:
            continue
        pages = page_table[row, : -(-length // page_size)].long()
        k = k_cache[pages].flatten(0, 1)[:length].float()
        v = v_cache[pages].flatten(0, 1)[:length].float()
        for head in range(heads):
            kv_head = head // group
            scores = (q[row, head].float() @ k[:, kv_head].T) * scale
            expected[row, head] = torch.softmax(scores, dim=-1) @ v[:, kv_head]

    valid = seq_lens > 0
    torch.testing.assert_close(
        actual.float()[valid], expected[valid], atol=2e-3, rtol=2e-3
    )
    assert torch.equal(actual[~valid], torch.zeros_like(actual[~valid]))
