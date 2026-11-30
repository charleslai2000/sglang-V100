"""Numerical oracle for the production E062 shared-prefix decode kernels.

Drives the real kernels (`_shared_prefix_partial_kernel`, `_decode_partial_kernel`
with ``KvStart``, `_shared_merge_kernel`) through the same factory the backend
uses, and compares against an fp32 reference over the full context and against
the E061 per-request kernel.

    python oracle_production.py --rows 8 --ctx 16384 --shared-frac 0.5
"""

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))

from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (  # noqa: E402
    _decode_combine_kernel,
    _decode_partial_kernel,
    _min_tokens_per_split,
)
from sglang.srt.layers.attention.tilelang_fa_v100._kernels_shared_decode import (  # noqa: E402
    get_shared_decode_kernels,
    group_shared_pages,
)

PAGE = 256
HEADS, HEADS_KV, DIM = 16, 4, 128


def build(rows, groups, ctx, shared_tokens, device="cuda", seed=0):
    torch.manual_seed(seed)
    group_rows = rows // groups
    shared_pages = shared_tokens // PAGE
    unique_tokens = ctx - shared_tokens
    unique_pages = -(-unique_tokens // PAGE)
    total_pages = groups * shared_pages + rows * unique_pages + 4
    k4 = (torch.randn(total_pages, PAGE, HEADS_KV, DIM, device=device) * 0.2).half()
    v4 = (torch.randn(total_pages, PAGE, HEADS_KV, DIM, device=device) * 0.2).half()
    width = shared_pages + unique_pages
    table = torch.zeros(rows, width, dtype=torch.int32, device=device)
    cursor = groups * shared_pages
    for group in range(groups):
        base = group * shared_pages
        for slot in range(group_rows):
            row = group * group_rows + slot
            span = unique_pages if unique_tokens else 0
            table[row, :shared_pages] = torch.arange(
                base, base + shared_pages, dtype=torch.int32, device=device
            )[:shared_pages]
            if span:
                table[row, shared_pages : shared_pages + span] = torch.arange(
                    cursor, cursor + span, dtype=torch.int32, device=device
                )
            cursor += span
    q = (torch.randn(rows, HEADS, DIM, device=device) * 0.5).half()
    seq = torch.full((rows,), ctx, dtype=torch.int32, device=device)
    return k4, v4, table, q, seq, width, shared_pages


def reference(k4, v4, table, q, seq, page, scale):
    """fp32 attention over the real page table (gather-then-matmul)."""
    out = torch.zeros_like(q, dtype=torch.float32)
    for row in range(q.shape[0]):
        pages = table[row, : -(-int(seq[row]) // page)].long()
        flat = k4[pages].reshape(-1, HEADS_KV, DIM).float()
        flatv = v4[pages].reshape(-1, HEADS_KV, DIM).float()
        length = int(seq[row])
        for head in range(q.shape[1]):
            kv = head // (HEADS // HEADS_KV)
            scores = (q[row, head].float() @ flat[:length, kv].T) * scale
            prob = torch.softmax(scores.float(), dim=-1)
            out[row, head] = prob @ flatv[:length, kv]
    return out


def run(rows, groups, ctx, shared_frac, prefix_splits, device="cuda"):
    shared_tokens = int(ctx * shared_frac) // PAGE * PAGE
    k4, v4, table, q, seq, width, shared_pages = build(
        rows, groups, ctx, shared_tokens, device
    )
    scale = 1.0 / (DIM**0.5)
    group_rows = rows // groups
    suffix_splits = max(1, -(-80 // (rows * HEADS_KV)))
    prefix, suffix, merge = get_shared_decode_kernels(
        batch=rows,
        group_rows=group_rows,
        heads=HEADS,
        heads_kv=HEADS_KV,
        dim=DIM,
        page_size=PAGE,
        max_blocks=width,
        num_pages=k4.shape[0],
        suffix_splits=suffix_splits,
        min_tokens_per_split=_min_tokens_per_split(),
        prefix_splits=prefix_splits,
    )
    # metadata, exactly as the backend builds it out of graph
    shared_pages_t = group_shared_pages(table, seq, groups, group_rows, PAGE)
    shared = shared_pages_t * PAGE
    start_pages = shared_pages_t.repeat_interleave(group_rows)
    suffix_lens = seq - start_pages * PAGE
    lut = torch.zeros(256, dtype=torch.float16, device=device)
    prefix_o, prefix_lse = prefix(q, k4, v4, table, shared, scale)
    suffix_o, suffix_lse = suffix(
        q, k4, v4, lut, table, suffix_lens, start_pages * PAGE, scale, 1.0, 1.0
    )
    out = merge(prefix_o, prefix_lse, suffix_o, suffix_lse, suffix_lens, shared)

    ref = reference(k4, v4, table, q, seq, PAGE, scale)
    delta = (out.float() - ref).abs()
    absmax = ref.abs().max().item()

    # E061 per-request kernel over the full context, as the fallback reference
    base = _decode_partial_kernel(
        rows, HEADS, HEADS_KV, DIM, PAGE, width, k4.shape[0], suffix_splits,
        32, 64, 256, False, False, _min_tokens_per_split(),
    )
    combine = _decode_combine_kernel(
        rows, HEADS, DIM, suffix_splits, 128, _min_tokens_per_split()
    )
    zeros = torch.zeros(rows, dtype=torch.int32, device=device)
    part_o, part_lse = base(q, k4, v4, lut, table, seq, zeros, scale, 1.0, 1.0)
    base_out = combine(part_o, part_lse, seq)
    base_delta = (base_out.float() - ref).abs()

    return {
        "rows": rows,
        "groups": groups,
        "ctx": ctx,
        "shared_frac": shared_frac,
        "shared_tokens": int(shared.min().item()),
        "suffix_tokens": int(suffix_lens.max().item()),
        "prefix_splits": prefix_splits,
        "suffix_splits": suffix_splits,
        "hydragen_max_abs": float(delta.max().item()),
        "hydragen_mean_abs": float(delta.mean().item()),
        "baseline_max_abs": float(base_delta.max().item()),
        "baseline_mean_abs": float(base_delta.mean().item()),
        "absmax": float(absmax),
        "rel_to_absmax": float(delta.max().item() / absmax),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--groups", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--shared-frac", type=float, default=0.5)
    ap.add_argument("--prefix-splits", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    result = run(args.rows, args.groups, args.ctx, args.shared_frac, args.prefix_splits)
    print(json.dumps(result, indent=1))
    if args.out:
        with open(args.out, "w") as stream:
            json.dump(result, stream, indent=1)


if __name__ == "__main__":
    main()
