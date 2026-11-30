"""Benchmark and verify the Hydragen shared-prefix decode prototype (E062).

Compares, at the real LFM3 FULL-attention decode shape:

  baseline  : E061 grouped decode over the whole context (per request)
  hydragen  : group LCP -> shared-prefix partial (32 real rows) -> private
              suffix partial (E061 kernel on a page-shifted table) -> FP32
              log2-LSE merge

and reports per-stage GPU time plus the numerical error against an fp32
reference.

    python bench_shared_kernel.py --rows 32 --groups 4 --ctx 32768 \
        --shared-frac 0.5 --prefix-splits 5 --iters 10
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, HERE)

from kernels_shared_decode import (  # noqa: E402
    group_shared_pages,
    merge_shared_kernel,
    shared_prefix_partial_kernel,
)

PAGE = 256
MIN_TOKENS_PER_SPLIT = 64


def build(args, device="cuda"):
    rows, groups = args.rows, args.groups
    group_rows = rows // groups
    shared_tokens = int(args.ctx * args.shared_frac) // PAGE * PAGE
    unique_tokens = args.ctx - shared_tokens
    shared_pages = shared_tokens // PAGE
    unique_pages = -(-unique_tokens // PAGE)
    total_pages = groups * shared_pages + rows * unique_pages + 4
    k4 = (
        torch.randn(total_pages, PAGE, args.heads_kv, args.dim, device=device) * 0.1
    ).half()
    v4 = (
        torch.randn(total_pages, PAGE, args.heads_kv, args.dim, device=device) * 0.1
    ).half()
    width = shared_pages + unique_pages
    table = torch.zeros(rows, width, dtype=torch.int32, device=device)
    cursor = 0
    group_base = []
    for group in range(groups):
        group_base.append(cursor)
        cursor += shared_pages
    for row in range(rows):
        group = row // group_rows
        table[row, :shared_pages] = torch.arange(
            group_base[group], group_base[group] + shared_pages,
            dtype=torch.int32, device=device,
        )
        table[row, shared_pages:] = torch.arange(
            cursor, cursor + unique_pages, dtype=torch.int32, device=device
        )
        cursor += unique_pages
    seq = torch.full((rows,), shared_tokens + unique_tokens, dtype=torch.int32, device=device)
    q = torch.randn(rows, args.heads, args.dim, dtype=torch.float16, device=device)
    return {
        "k4": k4,
        "v4": v4,
        "table": table,
        "seq": seq,
        "q": q,
        "num_pages": total_pages,
        "width": width,
        "group_rows": group_rows,
        "shared_tokens": shared_tokens,
        "shared_pages": shared_pages,
        "unique_pages": unique_pages,
    }


def reference(data, args, rows_limit=None):
    """fp32 reference over each row's own pages."""
    out = []
    rows = data["table"].shape[0] if rows_limit is None else rows_limit
    for row in range(rows):
        length = int(data["seq"][row])
        pages = data["table"][row, : -(-length // PAGE)].long()
        k = data["k4"][pages].flatten(0, 1)[:length].float()
        v = data["v4"][pages].flatten(0, 1)[:length].float()
        row_out = torch.zeros(args.heads, args.dim, device="cuda")
        for head in range(args.heads):
            kv_head = head // (args.heads // args.heads_kv)
            scores = (data["q"][row, head].float() @ k[:, kv_head].T) * args.scale
            row_out[head] = torch.softmax(scores, dim=-1) @ v[:, kv_head]
        out.append(row_out)
    return torch.stack(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--heads-kv", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--prefix-splits", type=int, default=5)
    parser.add_argument("--prefix-block-n", type=int, default=64)
    parser.add_argument("--prefix-block-m", type=int, default=32)
    parser.add_argument("--prefix-threads", type=int, default=256)
    parser.add_argument("--suffix-splits", type=int, default=1)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    args.scale = 1.0 / (args.dim**0.5)

    from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
        get_paged_decode_kernels,
    )

    data = build(args)
    rows, groups, group_rows = args.rows, args.groups, data["group_rows"]
    shared_tokens = data["shared_tokens"]
    shared_pages = data["shared_pages"]
    seq = data["seq"]
    table = data["table"]
    width = data["width"]
    lut = torch.empty(256, dtype=torch.float16, device="cuda")
    out = {
        "rows": rows,
        "groups": groups,
        "group_rows": group_rows,
        "ctx": args.ctx,
        "shared_frac": args.shared_frac,
        "shared_tokens": shared_tokens,
        "prefix_splits": args.prefix_splits,
        "prefix_block_m": args.prefix_block_m,
        "prefix_block_n": args.prefix_block_n,
        "prefix_threads": args.prefix_threads,
        "suffix_splits": args.suffix_splits,
    }

    # ---- baseline: E061 grouped decode over the whole context -------------
    base_partial, base_combine, base_splits = get_paged_decode_kernels(
        batch=rows,
        heads=args.heads,
        heads_kv=args.heads_kv,
        dim=args.dim,
        page_size=PAGE,
        num_pages=data["num_pages"],
        max_blocks=width,
        block_m=32,
        threads=256,
    )
    out["baseline_splits"] = base_splits

    def run_baseline():
        partial_o, partial_lse = base_partial(
            data["q"], data["k4"], data["v4"], lut, table, seq, args.scale, 1.0, 1.0
        )
        return base_combine(partial_o, partial_lse, seq)

    # ---- hydragen stages --------------------------------------------------
    pages_lcp = group_shared_pages(table, seq, groups, group_rows, PAGE)

    prefix_kernel = shared_prefix_partial_kernel(
        groups=groups,
        group_rows=group_rows,
        heads=args.heads,
        heads_kv=args.heads_kv,
        dim=args.dim,
        page_size=PAGE,
        max_blocks=width,
        num_pages=data["num_pages"],
        max_splits=args.prefix_splits,
        block_m=args.prefix_block_m,
        block_n=args.prefix_block_n,
        threads=args.prefix_threads,
        min_tokens_per_split=MIN_TOKENS_PER_SPLIT,
    )
    merge = merge_shared_kernel(
        rows=rows,
        groups=groups,
        group_rows=group_rows,
        heads=args.heads,
        dim=args.dim,
        max_prefix_splits=args.prefix_splits,
        max_suffix_splits=args.suffix_splits,
        min_tokens_per_split=MIN_TOKENS_PER_SPLIT,
    )

    def suffix_inputs(start_pages):
        """Page-shifted table and per-row suffix lengths (graph-safe ops)."""
        offsets = torch.arange(width, dtype=torch.int64, device="cuda")[None, :]
        index = (start_pages[:, None] + offsets).clamp_(max=width - 1)
        shifted = torch.gather(table.long(), 1, index).to(torch.int32)
        lengths = (seq - start_pages.to(torch.int32) * PAGE).clamp_(min=0)
        return shifted, lengths

    def run_hydragen():
        start_pages = torch.repeat_interleave(pages_lcp, group_rows)  # [rows]
        shared_tokens_g = (pages_lcp * PAGE).to(torch.int32)  # [groups]
        prefix_o, prefix_lse_t = prefix_kernel(
            data["q"],
            data["k4"],
            data["v4"],
            table,
            shared_tokens_g,
            args.scale,
        )
        shifted, lengths = suffix_inputs(start_pages)
        partial_o, partial_lse = base_partial(
            data["q"],
            data["k4"],
            data["v4"],
            lut,
            shifted,
            lengths,
            args.scale,
            1.0,
            1.0,
        )
        return merge(
            prefix_o,
            prefix_lse_t,
            partial_o,
            partial_lse,
            lengths,
            shared_tokens_g,
        )

    def timed(fn, iters):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    # per-stage timing
    start_pages = torch.repeat_interleave(pages_lcp, group_rows)
    shared_tokens_g = (pages_lcp * PAGE).to(torch.int32)

    def stage_lcp():
        return group_shared_pages(table, seq, groups, group_rows, PAGE)

    def stage_prefix():
        return prefix_kernel(
            data["q"], data["k4"], data["v4"], table, shared_tokens_g, args.scale
        )

    shifted, lengths = suffix_inputs(start_pages)

    def stage_suffix_meta():
        return suffix_inputs(start_pages)

    def stage_suffix():
        return base_partial(
            data["q"], data["k4"], data["v4"], lut, shifted, lengths,
            args.scale, 1.0, 1.0,
        )

    prefix_o, prefix_lse_t = stage_prefix()
    suffix_o, suffix_lse = stage_suffix()

    def stage_merge():
        return merge(
            prefix_o, prefix_lse_t, suffix_o, suffix_lse, lengths, shared_tokens_g
        )

    out["stage_ms"] = {
        "lcp": round(timed(stage_lcp, args.iters), 4),
        "prefix": round(timed(stage_prefix, args.iters), 4),
        "suffix_meta": round(timed(stage_suffix_meta, args.iters), 4),
        "suffix": round(timed(stage_suffix, args.iters), 4),
        "merge": round(timed(stage_merge, args.iters), 4),
    }
    out["baseline_ms"] = round(timed(run_baseline, args.iters), 4)
    out["hydragen_ms"] = round(timed(run_hydragen, args.iters), 4)
    out["speedup"] = round(out["baseline_ms"] / out["hydragen_ms"], 3)
    out["lcp_pages"] = pages_lcp.tolist()
    out["baseline_check"] = None
    out["hydragen_check"] = None

    if args.check:
        ref = reference(data, args, rows_limit=min(rows, 4))
        base_out = run_baseline()[: ref.shape[0]].float()
        hyd_out = run_hydragen()[: ref.shape[0]].float()
        out["baseline_check"] = {
            "max_abs_diff": round((base_out - ref).abs().max().item(), 6),
            "ref_absmax": round(ref.abs().max().item(), 4),
        }
        out["hydragen_check"] = {
            "max_abs_diff": round((hyd_out - ref).abs().max().item(), 6),
            "ref_absmax": round(ref.abs().max().item(), 4),
            "baseline_vs_hydragen": round(
                (base_out - hyd_out).abs().max().item(), 6
            ),
        }

    print(json.dumps(out, indent=2))
    if args.out:
        with open(args.out, "w") as stream:
            json.dump(out, stream, indent=2)


if __name__ == "__main__":
    main()
