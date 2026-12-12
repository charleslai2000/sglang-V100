#!/usr/bin/env python3
"""Graph-replay oracle for native and SM70 TileLang paged decode.

Builds a 16K, b32 page table with the actual E064b sharing geometry: 8K common
prefix pages are shared, then each row has 8K private suffix pages. Both kernels
replay against the same static FP16 KV pool, Q, page table, and sequence lengths.
"""
import argparse
import json
import os
import sys

import torch

M01 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(M01, "../..", "python")))

import triton
import triton.language as tl

from sglang.kernels.ops.attention.decode_attention import (
    _decode_lean_attention_fwd,
    _lean_decode_launch_params,
    decode_attention_fwd_grouped,
    lean_capture_policy,
)
from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton


@triton.jit
def _fill_page_table(table, batch: tl.constexpr, row_pages: tl.constexpr,
                     prefix_pages: tl.constexpr, private_pages: tl.constexpr,
                     private_page_base):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    mask = col < row_pages
    page = tl.where(
        col < prefix_pages,
        col,
        private_page_base + row * private_pages + col - prefix_pages,
    )
    tl.store(table + row * row_pages + col, page, mask=mask)


@triton.jit
def _fill_token_indices(indices, table, batch: tl.constexpr, ctx: tl.constexpr,
                        page: tl.constexpr, row_pages: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    mask = col < ctx
    page_ids = tl.load(table + row * row_pages + col // page, mask=mask, other=0)
    tl.store(indices + row * ctx + col, page_ids * page + col % page, mask=mask)


def make_layout(batch, ctx, shared, page, pool_tokens, heads_kv, dim, device):
    assert ctx % page == shared % page == 0
    num_pages = pool_tokens // page
    prefix_pages = shared // page
    row_pages = ctx // page
    private_pages = row_pages - prefix_pages
    total_pages = prefix_pages + batch * private_pages
    assert total_pages <= num_pages

    # Reserve the FULL-pool geometry. Page assignment is filled at runtime by a
    # GPU kernel, so graph replay can read dynamic page metadata without host sync.
    k = torch.randn(num_pages, page, heads_kv, dim, device=device, dtype=torch.float16) * 0.04
    v = torch.randn_like(k) * 0.04
    table = torch.empty(batch, row_pages, device=device, dtype=torch.int32)
    prefix = torch.arange(prefix_pages, device=device, dtype=torch.int32)
    for row in range(batch):
        table[row, :prefix_pages] = prefix
    seq = torch.full((batch,), ctx, device=device, dtype=torch.int32)
    _fill_page_table[(batch, triton.cdiv(row_pages, 128))](
        table, batch, row_pages, prefix_pages, private_pages,
        prefix_pages,
    )
    q = (torch.randn(batch, 16, dim, device=device, dtype=torch.float16) * 0.2).contiguous()
    return k, v, table, seq, q, total_pages


def graph_call(call, warmup=2, repeats=20):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return graph, start.elapsed_time(end) / repeats


def reference(q, k, v, table, seq, page, scale):
    batch, heads, dim = q.shape
    tokens = torch.arange(int(seq.max()), device=q.device)
    physical = table[:, tokens // page].long() * page + tokens[None, :] % page
    keys = k.view(-1, k.shape[2], dim)[physical].float()
    values = v.view(-1, v.shape[2], dim)[physical].float()
    group = heads // k.shape[2]
    keys = keys[:, :, torch.arange(heads, device=q.device) // group]
    values = values[:, :, torch.arange(heads, device=q.device) // group]
    scores = torch.einsum("bthd,bhd->bht", keys, q.float()) * scale
    scores = scores.masked_fill(tokens[None, None, :] >= seq[:, None, None], -float("inf"))
    return torch.einsum("bht,bthd->bhd", torch.softmax(scores, dim=-1), values)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--shared", type=int, default=8192)
    p.add_argument("--page", type=int, default=256)
    p.add_argument("--pool-tokens", type=int, default=403968)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--native-splits", type=int, default=16)
    p.add_argument("--split-schedule", choices=("native", "lean", "e061-opt"), default="native")
    p.add_argument("--lean-capture", action="store_true")
    p.add_argument("--trace", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(71)
    assert torch.cuda.get_device_capability()[0] == 7
    device = "cuda"
    heads, heads_kv, dim = 16, 4, 128
    k, v, table, seq, q, used_pages = make_layout(
        a.batch, a.ctx, a.shared, a.page, a.pool_tokens, heads_kv, dim, device
    )
    scale = dim**-0.5
    from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
    from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
        get_paged_decode_kernels,
    )

    native_group = heads // heads_kv
    assert lean_capture_policy(heads, native_group, a.batch, False)
    lean_grid, xcd_remap, num_xcds = _lean_decode_launch_params(heads_kv, native_group)
    tilelang_tokens_per_split = max(64, (a.ctx + lean_grid - 1) // lean_grid)
    partial, combine, max_splits = get_paged_decode_kernels(
        batch=a.batch,
        heads=heads,
        heads_kv=heads_kv,
        dim=dim,
        page_size=a.page,
        num_pages=k.shape[0],
        max_blocks=table.shape[1],
        min_tokens_per_split=tilelang_tokens_per_split,
        block_m=32,
        threads=256,
    )
    lut = torch.zeros(256, device=device, dtype=torch.float16)
    kv_start = torch.zeros_like(seq)
    tl_o = torch.empty(a.batch, heads, dim, device=device, dtype=torch.float16)
    def run_tl():
        partial_o, partial_lse = partial(
            q, k, v, lut, table, seq, kv_start, scale, 1.0, 1.0
        )
        tl_o.copy_(combine(partial_o, partial_lse, seq))
    tl_graph, tl_ms = graph_call(run_tl, repeats=a.repeats)
    if a.trace:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(8):
                tl_graph.replay()
                prof.step()
        os.makedirs(os.path.dirname(os.path.abspath(a.trace)), exist_ok=True)
        prof.export_chrome_trace(a.trace)
    kflat, vflat = k.view(-1, heads_kv, dim), v.view(-1, heads_kv, dim)
    kv_indptr = torch.arange(
        0, (a.batch + 1) * a.ctx, a.ctx, device=device, dtype=torch.int32
    )
    # The baseline kernel expects token indices; expand page IDs to physical
    # token slots once, outside capture, so replay only sees fixed metadata.
    tokens_per_row = torch.arange(a.ctx, device=device, dtype=torch.int32)
    kv_indices = (
        table[:, tokens_per_row // a.page].to(torch.int64) * a.page
        + tokens_per_row[None, :] % a.page
    ).reshape(-1)
    max_splits_native = a.native_splits
    native_splits = torch.empty(a.batch, device=device, dtype=torch.int32)
    native_logits = torch.empty(
        max_splits_native, a.batch, heads, dim, device=device, dtype=torch.float32
    )
    native_lse = torch.empty(
        max_splits_native, a.batch, heads, device=device, dtype=torch.float32
    )
    get_num_kv_splits_triton[(1,)](
        native_splits,
        seq,
        a.batch,
        1,
        heads,
        heads_kv,
        max_splits_native,
        80,
        MAX_NUM_SEQ=256,
    )
    torch.cuda.synchronize()
    native_o = torch.empty(a.batch, heads, dim, device=device, dtype=torch.float16)
    lean_Mp = torch.zeros(lean_grid, 4, device=device, dtype=torch.float32)
    lean_Lp = torch.zeros_like(lean_Mp)
    lean_Op = torch.empty(lean_grid, 4, 128, device=device, dtype=torch.float32)
    lean_locks = torch.zeros(lean_grid, device=device, dtype=torch.int32)
    lean_o = torch.empty_like(native_o)

    def run_lean():
        _decode_lean_attention_fwd(
            q, kflat, vflat, lean_o, kv_indptr, kv_indices,
            lean_grid, scale, 1.0, xcd_remap, num_xcds,
            lean_Mp, lean_Lp, lean_Op, lean_locks, page_size=a.page,
        )

    def run_native():
        _fill_token_indices[(a.batch, triton.cdiv(a.ctx, 256))](
            kv_indices, table, a.batch, a.ctx, a.page, table.shape[1]
        )
        decode_attention_fwd_grouped(
            q, kflat, vflat, native_o, kv_indptr, kv_indices, native_logits,
            native_lse, native_splits, max_splits_native, scale, 1.0,
            page_size=a.page,
        )
    native_graph, native_ms = graph_call(run_native, repeats=a.repeats)
    lean_graph, lean_ms = graph_call(run_lean, repeats=a.repeats)

    # Refill the same page table on-device after graph capture, then replay both
    # schedules against the updated metadata. This exercises Lean's replay-time
    # device reads without host-side tensor construction in the replay graph.
    _fill_page_table[(a.batch, triton.cdiv(table.shape[1], 128))](
        table,
        a.batch,
        table.shape[1],
        a.shared // a.page,
        (a.ctx - a.shared) // a.page,
        a.shared // a.page,
    )
    run_tl()
    run_native()
    run_lean()
    torch.cuda.synchronize()

    # Independent fp32 oracle on exactly the same physical pages/layout.
    ref = reference(q, k, v, table, seq, a.page, scale)
    torch.cuda.synchronize()
    delta = (tl_o.float() - ref).abs()
    native_delta = (native_o.float() - ref).abs()
    lean_delta = (lean_o.float() - ref).abs()
    absmax = ref.abs().max().item()
    result = {
        "shape": {"batch": a.batch, "ctx": a.ctx, "shared_prefix": a.shared,
                  "page_size": a.page, "pool_tokens": a.pool_tokens,
                  "pool_pages": k.shape[0], "used_pages": used_pages,
                  "shared_prefix_pages": a.shared // a.page,
                  "private_pages_per_row": (a.ctx-a.shared)//a.page},
        "native_graph": {"replay_ms": native_ms, "repeats": a.repeats,
                         "max_abs_diff_fp32": native_delta.max().item(),
                         "mean_abs_diff_fp32": native_delta.mean().item(),
                         "rel_to_reference_absmax": native_delta.max().item()/absmax,
                         "finite": bool(torch.isfinite(native_o).all().item())},
        "lean_graph": {"replay_ms": lean_ms, "repeats": a.repeats,
                       "max_abs_diff_fp32": lean_delta.max().item(),
                       "mean_abs_diff_fp32": lean_delta.mean().item(),
                       "rel_to_reference_absmax": lean_delta.max().item()/absmax,
                       "finite": bool(torch.isfinite(lean_o).all().item())},
        "tilelang_graph": {"replay_ms": tl_ms, "repeats": a.repeats,
                           "max_abs_diff_fp32": delta.max().item(),
                           "mean_abs_diff_fp32": delta.mean().item(),
                           "rel_to_reference_absmax": delta.max().item()/absmax,
                           "finite": bool(torch.isfinite(tl_o).all().item())},
    }
    del tl_graph, native_graph, lean_graph
    torch.cuda.synchronize()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
