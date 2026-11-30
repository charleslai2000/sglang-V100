"""Hydragen/Cascade shared-prefix decode prototype (SM70, FP16, page-first KV).

Prototype kernels for the E062 experiment; not wired into the server. The
production path is only built if this wins with all extra work included.

Decomposition, exact (not an approximation):

    attn(q, [prefix ; suffix]) = merge(attn(q, prefix), attn(q, suffix))

where the prefix part is computed once per group of consecutive requests that
share physical pages, by folding `group_rows` requests x `group_size` GQA query
heads into one block_m row tile, and the private suffix reuses the E061 grouped
decode kernel on a page-shifted table. Both sides emit log2 LSE in FP32 and the
merge is a weighted FP32 sum, so the result equals a single softmax over the
whole context up to summation order.

``group_shared_pages`` (torch ops, fixed shapes) finds the shared prefix on
device from the page table, so nothing here needs a host sync.
"""

import math
import os
import sys

import torch
import tilelang
import tilelang.language as T

REPO = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
sys.path.insert(0, os.path.join(REPO, "python"))

from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged import (  # noqa: E402
    pass_configs,
)

_LOG2_E = 1.4426950408889634


def group_shared_pages(pages, seq_lens, groups, group_rows, page_size):
    """Longest common physical page prefix per group, truncated to the shortest row.

    ``pages`` is [rows, width] int32 device, ``seq_lens`` [rows] int32 device.
    Every op has a fixed shape, so this is CUDA-graph safe and needs no host
    sync; it returns the shared *page count* per group.
    """
    width = pages.shape[1]
    view = pages.view(groups, group_rows, width)
    base = view[:, :1, :]
    neq = (view != base).to(torch.int32)
    has_neq = neq.sum(dim=-1) > 0
    first = torch.where(
        has_neq,
        neq.argmax(dim=-1),
        torch.full_like(has_neq, width, dtype=torch.int64),
    )
    common = first.min(dim=1).values
    limit = (seq_lens.view(groups, group_rows).min(dim=1).values // page_size).to(
        common.dtype
    )
    return torch.minimum(common, limit).to(torch.int32)


@tilelang.jit(out_idx=[-2, -1], pass_configs=pass_configs)
def shared_prefix_partial_kernel(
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
    def main(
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
                # Row m of the tile is (request slot, query head in its GQA group).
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

    return main


@tilelang.jit(out_idx=[-1], pass_configs=pass_configs)
def merge_shared_kernel(
    rows: int,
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
    def main(
        PrefixO: T.Tensor(
            [groups, max_prefix_splits, group_rows, heads, dim], T.float16
        ),
        PrefixLSE: T.Tensor(
            [groups, max_prefix_splits, group_rows, heads], T.float32
        ),
        SuffixO: T.Tensor([rows, max_suffix_splits, heads, dim], T.float16),
        SuffixLSE: T.Tensor([rows, max_suffix_splits, heads], T.float32),
        SuffixLens: T.Tensor([rows], T.int32),
        SharedTokens: T.Tensor([groups], T.int32),
        Output: T.Tensor([rows, heads, dim], T.float16),
    ):
        with T.Kernel(heads, rows, threads=threads) as (head, row):
            lse = T.alloc_shared([total], T.float32)
            max_lse = T.alloc_fragment([1], T.float32)
            sum_lse = T.alloc_fragment([1], T.float32)
            out = T.alloc_fragment([dim], T.float32)

            group_id = T.floordiv(row, group_rows)
            slot = T.floormod(row, group_rows)
            prefix_active = T.min(
                max_prefix_splits,
                T.max(
                    1,
                    T.ceildiv(
                        SharedTokens[group_id],
                        min_tokens_per_split,
                    ),
                ),
            )
            suffix_active = T.min(
                max_suffix_splits,
                T.max(
                    1,
                    T.ceildiv(
                        SuffixLens[row],
                        min_tokens_per_split,
                    ),
                ),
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
                    SuffixLSE[row, split, head],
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
                                SuffixO[row, index, head, d],
                                T.float32,
                            )
            for d in T.Parallel(dim):
                Output[row, head, d] = T.cast(
                    out[d] / T.if_then_else(sum_lse[0] == 0, 1, sum_lse[0]),
                    T.float16,
                )

    return main
