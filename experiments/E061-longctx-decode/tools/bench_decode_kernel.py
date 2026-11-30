"""Isolated SM70 decode-attention kernel comparison at the E061 shapes.

Times the production Triton grouped split-KV decode kernel against the
TileLang FP16 grouped exact split-KV decoder on identical synthetic page-first
KV, so the end-to-end A/B is only attempted when the kernel level can win.

    python bench_decode_kernel.py --batch 32 --ctx 32768 --iters 20
"""
import argparse
import json
import os

import torch

import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))


def build(page_size, num_pages, ctx, batch, heads_kv, dim, device):
    # One distinct (non-shared) history per row: the per-step KV read volume
    # then matches the per-request attention reads of a 32K b32 step.
    tokens = batch * ctx
    pages_per_row = ctx // page_size
    k4 = torch.randn(num_pages, page_size, heads_kv, dim, dtype=torch.float16, device=device)
    v4 = torch.randn(num_pages, page_size, heads_kv, dim, dtype=torch.float16, device=device)
    table = torch.zeros(batch, pages_per_row, dtype=torch.int32, device=device)
    for row in range(batch):
        table[row] = torch.arange(
            row * pages_per_row, (row + 1) * pages_per_row, dtype=torch.int32, device=device
        )
    seq_lens = torch.full((batch,), ctx, dtype=torch.int32, device=device)
    q = torch.randn(batch, 16, dim, dtype=torch.float16, device=device)
    return k4, v4, table, seq_lens, q, tokens


def bench(call, iters, warmup=3):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        call()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--heads-kv", type=int, default=4)
    parser.add_argument("--impl", default="both", choices=["triton", "tl", "both"])
    parser.add_argument(
        "--repeat-page",
        action="store_true",
        help="point every row at page 0: math unchanged, HBM KV traffic ~0",
    )
    parser.add_argument("--splits", default="1,4,8,16")
    args = parser.parse_args()

    device = "cuda"
    module = args.batch * args.ctx
    num_pages = module // args.page_size + 8
    k4, v4, table, seq_lens, q, tokens = build(
        args.page_size, num_pages, args.ctx, args.batch, args.heads_kv, args.dim, device
    )
    kv_bytes = 2 * module * args.heads_kv * args.dim * 2  # K+V, per layer
    if args.repeat_page:
        table.zero_()
    out = {
        "batch": args.batch,
        "repeat_page": bool(args.repeat_page),
        "ctx": args.ctx,
        "kv_gib_per_layer": round(kv_bytes / 2**30, 3),
        "results": [],
    }

    if args.impl in ("triton", "both"):
        from sglang.kernels.ops.attention.decode_attention import (
            decode_attention_fwd_grouped,
        )

        k_flat = k4.view(-1, args.heads_kv, args.dim)
        v_flat = v4.view(-1, args.heads_kv, args.dim)
        kv_indptr = torch.arange(
            0, (args.batch + 1) * args.ctx, args.ctx, dtype=torch.int32, device=device
        )
        kv_indices = torch.arange(module, dtype=torch.int32, device=device)
        o = torch.empty(args.batch, args.heads, args.dim, dtype=torch.float16, device=device)
        for splits in [int(value) for value in args.splits.split(",") if value]:
            logits = torch.empty(
                splits, args.batch, args.heads, args.dim, dtype=torch.float32, device=device
            )
            lse = torch.empty(splits, args.batch, args.heads, dtype=torch.float32, device=device)
            split_tensor = torch.full(
                (args.batch,), splits, dtype=torch.int32, device=device
            )
            call = lambda: decode_attention_fwd_grouped(  # noqa: E731
                q,
                k_flat,
                v_flat,
                o,
                kv_indptr,
                kv_indices,
                logits,
                lse,
                split_tensor,
                splits,
                0.0883883,
                1.0,
                page_size=args.page_size,
            )
            ms = bench(call, args.iters)
            out["results"].append(
                {
                    "impl": "triton",
                    "splits": splits,
                    "ms": round(ms, 3),
                    "gb_s": round(kv_bytes / ms / 1e6, 1),
                }
            )
            print(json.dumps(out["results"][-1]), flush=True)

    if args.impl in ("tl", "both"):
        from sglang.srt.layers.attention.tilelang_fa_v100._paged_adapter import (
            grouped_decode_forward,
        )

        tl_table = table[:, : args.ctx // args.page_size]
        call = lambda: grouped_decode_forward(  # noqa: E731
            q, k4, v4, tl_table, seq_lens, softmax_scale=0.0883883
        )
        ms = bench(call, args.iters)
        out["results"].append(
            {
                "impl": "tilelang",
                "splits": None,
                "ms": round(ms, 3),
                "gb_s": round(kv_bytes / ms / 1e6, 1),
            }
        )
        print(json.dumps(out["results"][-1]), flush=True)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
