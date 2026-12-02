"""Hydragen/Cascade shared-prefix decode for Volta (E062).

Requests that share physical KV pages are decoded together: the common prefix
is evaluated once for a group of ``group_rows`` requests by folding every GQA
query head of those requests into one ``block_m`` row tile, while each request's
private suffix keeps the E061 grouped decode. Both sides emit log2 LSE and the
merge is an FP32 weighted sum, so the result is exact:

    attn(q, [prefix; suffix]) = merge(attn(q, prefix), attn(q, suffix))

Two kernels plus one out-of-graph torch helper:

* ``group_shared_pages`` finds each group's longest common *physical* page
  prefix from the page table (fixed-shape device ops, no host sync) and the
  caller derives the private suffix start/length per row.
* ``_shared_prefix_partial_kernel`` is the grouped prefix attention with an
  exact split-KV over the shared range.
* ``_shared_merge_kernel`` merges the prefix and suffix partials.

The private suffix runs through ``_decode_partial_kernel`` with ``KvStart`` set
to the suffix start, so no page table is rebuilt.
"""

import os

import torch
import tilelang
import tilelang.language as T

from ._kernels_paged import pass_configs

_LOG2_E = 1.4426950408889634


def group_shared_pages(page_table, seq_lens, groups, group_rows, page_size):
    """Longest common physical page prefix per group, truncated to the shortest row.

    Fixed shapes only, so this runs from the per-step out-of-graph metadata
    hook without a host sync: every op is a device kernel over
    ``groups x group_rows x width`` int32 (a few kilobytes).
    """
    width = page_table.shape[1]
    view = page_table.view(groups, group_rows, width)
    equal = (view == view[:, :1, :]).to(torch.int32)
    # Once a page differs, every later page is out of the shared prefix.
    prefix = equal.cumprod(dim=-1)
    per_member = prefix.sum(dim=-1)
    common = per_member.min(dim=1).values
    limit = (seq_lens.view(groups, group_rows).min(dim=1).values // page_size).to(
        common.dtype
    )
    return torch.minimum(common, limit).to(torch.int32)


@tilelang.jit(out_idx=[-2, -1], pass_configs=pass_configs)
def _shared_prefix_partial_kernel(
    groups: int,
    group_rows: int,
    heads: int,
    heads_kv: int,
    dim: int,
    page_size: int,
    max_blocks: int,
    num_pages: int,
    max_splits: int,
    block_m: int,
    block_n: int,
    threads: int,
    min_tokens_per_split: int,
):
    group_size = heads // heads_kv
    active_rows = group_rows * group_size

    @T.prim_func
    def shared_prefix(
        Q: T.Tensor([groups * group_rows, heads, dim], T.float16),
        KCache: T.Tensor([num_pages, page_size, heads_kv, dim], T.float16),
        VCache: T.Tensor([num_pages, page_size, heads_kv, dim], T.float16),
        PageTable: T.Tensor([groups * group_rows, max_blocks], T.int32),
        SharedTokens: T.Tensor([groups], T.int32),
        SoftmaxScale: T.float32,
        PartialO: T.Tensor([groups, max_splits, group_rows, heads, dim], T.float16),
        PartialLSE: T.Tensor([groups, max_splits, group_rows, heads], T.float32),
    ):
        with T.Kernel(heads_kv, max_splits, groups, threads=threads) as (
            kv_head,
            split_id,
            group_id,
        ):
            q_shared = T.alloc_shared([block_m, dim], T.float16)
            k_shared = T.alloc_shared([block_n, dim], T.float16)
            v_shared = T.alloc_shared([block_n, dim], T.float16)
            probability_shared = T.alloc_shared([block_m, block_n], T.float16)

            scores = T.alloc_fragment([block_m, block_n], T.float32)
            scores_fp16 = T.alloc_fragment([block_m, block_n], T.float16)
            output = T.alloc_fragment([block_m, dim], T.float32)
            row_max = T.alloc_fragment([block_m], T.float32)
            previous_max = T.alloc_fragment([block_m], T.float32)
            row_sum = T.alloc_fragment([block_m], T.float32)
            probability_sum = T.alloc_fragment([block_m], T.float32)
            rescale = T.alloc_fragment([block_m], T.float32)

            context = SharedTokens[group_id]
            active_splits = T.min(
                max_splits,
                T.max(1, T.ceildiv(context, min_tokens_per_split)),
            )
            split_len = T.ceildiv(context, active_splits)
            split_begin = split_id * split_len
            split_end = T.min(context, split_begin + split_len)
            scale_log2 = SoftmaxScale * _LOG2_E

            if split_id < active_splits:
                T.clear(q_shared)
                # Tile row m is (request slot, query head inside its GQA group).
                for m, d in T.Parallel(block_m, dim):
                    if m < active_rows:
                        q_shared[m, d] = Q[
                            group_id * group_rows + T.floordiv(m, group_size),
                            kv_head * group_size + T.floormod(m, group_size),
                            d,
                        ]
                T.clear(output)
                T.fill(row_max, -T.infinity(T.float32))
                T.fill(probability_sum, 0)

                for tile in T.Pipelined(
                    T.ceildiv(split_end - split_begin, block_n),
                    num_stages=0,
                ):
                    tile_begin = split_begin + tile * block_n
                    T.clear(k_shared)
                    for n, d in T.Parallel(block_n, dim):
                        token = tile_begin + n
                        logical_page = T.floordiv(token, page_size)
                        page_offset = token - logical_page * page_size
                        if token < split_end:
                            # Every member of the group owns these pages.
                            physical_page = PageTable[
                                group_id * group_rows, logical_page
                            ]
                            k_shared[n, d] = KCache[
                                physical_page, page_offset, kv_head, d
                            ]
                    for m, n in T.Parallel(block_m, block_n):
                        scores[m, n] = T.if_then_else(
                            (m < active_rows) & (tile_begin + n < split_end),
                            0,
                            -T.infinity(T.float32),
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.copy(row_max, previous_max)
                    T.reduce_max(scores, row_max, dim=1, clear=False)
                    for m in T.Parallel(block_m):
                        row_max[m] = T.if_then_else(
                            row_max[m] == -T.infinity(T.float32),
                            0,
                            T.max(row_max[m], previous_max[m]),
                        )
                        rescale[m] = T.exp2(
                            (previous_max[m] - row_max[m]) * scale_log2
                        )
                        probability_sum[m] *= rescale[m]
                    for m, d in T.Parallel(block_m, dim):
                        output[m, d] *= rescale[m]
                    for m, n in T.Parallel(block_m, block_n):
                        scores[m, n] = T.exp2(
                            (scores[m, n] - row_max[m]) * scale_log2
                        )
                    T.reduce_sum(scores, row_sum, dim=1)
                    for m in T.Parallel(block_m):
                        probability_sum[m] += row_sum[m]

                    T.clear(v_shared)
                    for n, d in T.Parallel(block_n, dim):
                        token = tile_begin + n
                        logical_page = T.floordiv(token, page_size)
                        page_offset = token - logical_page * page_size
                        if token < split_end:
                            physical_page = PageTable[
                                group_id * group_rows, logical_page
                            ]
                            v_shared[n, d] = VCache[
                                physical_page, page_offset, kv_head, d
                            ]
                    for m, n in T.Parallel(block_m, block_n):
                        probability_shared[m, n] = T.cast(scores[m, n], T.float16)
                    T.copy(probability_shared, scores_fp16)
                    T.gemm(
                        scores_fp16,
                        v_shared,
                        output,
                        policy=T.GemmWarpPolicy.Square,
                    )

                for m, d in T.Parallel(block_m, dim):
                    if m < active_rows:
                        PartialO[
                            group_id,
                            split_id,
                            T.floordiv(m, group_size),
                            kv_head * group_size + T.floormod(m, group_size),
                            d,
                        ] = T.cast(
                            output[m, d]
                            / T.if_then_else(
                                probability_sum[m] == 0, 1, probability_sum[m]
                            ),
                            T.float16,
                        )
                for m in T.Parallel(block_m):
                    if m < active_rows:
                        PartialLSE[
                            group_id,
                            split_id,
                            T.floordiv(m, group_size),
                            kv_head * group_size + T.floormod(m, group_size),
                        ] = T.if_then_else(
                            probability_sum[m] == 0,
                            -(2**30),
                            T.log2(probability_sum[m]) + row_max[m] * scale_log2,
                        )

    return shared_prefix


@tilelang.jit(out_idx=[-1], pass_configs=pass_configs)
def _shared_merge_kernel(
    batch: int,
    groups: int,
    group_rows: int,
    heads: int,
    dim: int,
    max_prefix_splits: int,
    max_suffix_splits: int,
    min_tokens_per_split: int,
    threads: int = 128,
):
    total = max_prefix_splits + max_suffix_splits

    @T.prim_func
    def shared_merge(
        PrefixO: T.Tensor(
            [groups, max_prefix_splits, group_rows, heads, dim], T.float16
        ),
        PrefixLSE: T.Tensor(
            [groups, max_prefix_splits, group_rows, heads], T.float32
        ),
        SuffixO: T.Tensor([batch, max_suffix_splits, heads, dim], T.float16),
        SuffixLSE: T.Tensor([batch, max_suffix_splits, heads], T.float32),
        SuffixLens: T.Tensor([batch], T.int32),
        SharedTokens: T.Tensor([groups], T.int32),
        Output: T.Tensor([batch, heads, dim], T.float16),
    ):
        with T.Kernel(heads, batch, threads=threads) as (head, batch_id):
            lse = T.alloc_shared([total], T.float32)
            max_lse = T.alloc_fragment([1], T.float32)
            sum_lse = T.alloc_fragment([1], T.float32)
            out = T.alloc_fragment([dim], T.float32)

            group_id = T.floordiv(batch_id, group_rows)
            slot = T.floormod(batch_id, group_rows)
            # Same split-count rule as the partial kernels, so inactive splits
            # contribute nothing instead of a garbage weight.
            prefix_active = T.min(
                max_prefix_splits,
                T.max(1, T.ceildiv(SharedTokens[group_id], min_tokens_per_split)),
            )
            suffix_active = T.min(
                max_suffix_splits,
                T.max(1, T.ceildiv(SuffixLens[batch_id], min_tokens_per_split)),
            )
            for split in T.Parallel(max_prefix_splits):
                lse[split] = T.if_then_else(
                    split < prefix_active,
                    PrefixLSE[group_id, split, slot, head],
                    -(2**30),
                )
            for split in T.Parallel(max_suffix_splits):
                lse[max_prefix_splits + split] = T.if_then_else(
                    split < suffix_active,
                    SuffixLSE[batch_id, split, head],
                    -(2**30),
                )
            T.fill(max_lse, -(2**30))
            for split in T.serial(total):
                max_lse[0] = T.max(max_lse[0], lse[split])
            T.fill(sum_lse, 0)
            T.fill(out, 0)
            for split in T.serial(total):
                weight = T.exp2(lse[split] - max_lse[0])
                sum_lse[0] += weight
                if split < max_prefix_splits:
                    if split < prefix_active:
                        for d in T.Parallel(dim):
                            out[d] += weight * T.cast(
                                PrefixO[group_id, split, slot, head, d],
                                T.float32,
                            )
                else:
                    index = split - max_prefix_splits
                    if index < suffix_active:
                        for d in T.Parallel(dim):
                            out[d] += weight * T.cast(
                                SuffixO[batch_id, index, head, d],
                                T.float32,
                            )
            for d in T.Parallel(dim):
                Output[batch_id, head, d] = T.cast(
                    out[d] / T.if_then_else(sum_lse[0] == 0, 1, sum_lse[0]),
                    T.float16,
                )

    return shared_merge


# 10 split CTAs per KV head is the measured V100 optimum for the shared range:
# 5 leaves the SMs idle, 20 is identical, and a 128-wide KV tile regresses 30%.
SHARED_PREFIX_SPLITS = int(os.environ.get("SGLANG_V100_SHARED_PREFIX_SPLITS", "10"))
SHARED_PREFIX_BLOCK_N = int(os.environ.get("SGLANG_V100_SHARED_PREFIX_BLOCK_N", "64"))
SHARED_KERNEL_CACHE = {}


def get_shared_decode_kernels(
    *,
    batch: int,
    group_rows: int = 8,
    heads: int,
    heads_kv: int,
    dim: int,
    page_size: int,
    max_blocks: int,
    num_pages: int,
    suffix_splits: int,
    min_tokens_per_split: int,
    prefix_splits: int | None = None,
    prefix_block_m: int = 32,
    prefix_block_n: int | None = None,
    prefix_threads: int = 256,
    suffix_block_m: int = 32,
    suffix_block_n: int | None = None,
    suffix_threads: int = 256,
):
    """(prefix, suffix, merge) for one decode batch size.

    ``group_rows`` requests x GQA query heads must fit ``prefix_block_m``.
    """
    groups = batch // group_rows
    assert groups * group_rows == batch, "batch must be a multiple of group_rows"
    if prefix_splits is None:
        prefix_splits = SHARED_PREFIX_SPLITS
    if prefix_block_n is None:
        prefix_block_n = SHARED_PREFIX_BLOCK_N
    key = (
        batch,
        group_rows,
        heads,
        heads_kv,
        dim,
        page_size,
        max_blocks,
        num_pages,
        suffix_splits,
        min_tokens_per_split,
        prefix_splits,
        prefix_block_m,
        prefix_block_n,
        prefix_threads,
        suffix_block_m,
        suffix_block_n,
        suffix_threads,
    )
    if key in SHARED_KERNEL_CACHE:
        return SHARED_KERNEL_CACHE[key]

    from ._kernels_paged_decode import _decode_partial_kernel

    prefix = _shared_prefix_partial_kernel(
        groups=groups,
        group_rows=group_rows,
        heads=heads,
        heads_kv=heads_kv,
        dim=dim,
        page_size=page_size,
        max_blocks=max_blocks,
        num_pages=num_pages,
        max_splits=prefix_splits,
        block_m=prefix_block_m,
        block_n=prefix_block_n,
        threads=prefix_threads,
        min_tokens_per_split=min_tokens_per_split,
    )
    if suffix_block_n is None:
        suffix_block_n = 32 if dim == 256 else 64
    if suffix_block_n not in (32, 64, 128):
        raise ValueError("suffix_block_n must be one of 32, 64, or 128")
    suffix = _decode_partial_kernel(
        batch,
        heads,
        heads_kv,
        dim,
        page_size,
        max_blocks,
        num_pages,
        suffix_splits,
        suffix_block_m,
        suffix_block_n,
        suffix_threads,
        False,
        False,
        min_tokens_per_split,
    )
    merge = _shared_merge_kernel(
        batch=batch,
        groups=groups,
        group_rows=group_rows,
        heads=heads,
        dim=dim,
        max_prefix_splits=prefix_splits,
        max_suffix_splits=suffix_splits,
        min_tokens_per_split=min_tokens_per_split,
    )
    SHARED_KERNEL_CACHE[key] = (prefix, suffix, merge)
    return SHARED_KERNEL_CACHE[key]
