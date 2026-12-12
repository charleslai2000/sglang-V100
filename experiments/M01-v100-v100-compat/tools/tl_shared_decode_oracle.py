"""E062 shared-prefix decode oracle: Hydragen split vs exact FP32 attention.

Builds a page table where every group of ``group_rows`` requests shares a
physical prefix and then owns a private suffix, runs the three E062 kernels
(grouped prefix partial, E061 suffix partial, FP32 LSE merge), and compares the
merged result with an exact float32 attention over the same KV.

Usage:
    python tl_shared_decode_oracle.py --json out.json
"""

import argparse
import json
import math

import torch

from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
    _min_tokens_per_split,
    get_paged_decode_kernels,
)
from sglang.srt.layers.attention.tilelang_fa_v100._kernels_shared_decode import (
    get_shared_decode_kernels,
    group_shared_pages,
)

PAGE = 256
HEADS = 16
HEADS_KV = 4
DIM = 128
GROUP_ROWS = 8


def build_case(rows, shared_pages, private_pages, seed):
    """Random pool + per-group shared prefix + per-row private suffix."""
    torch.manual_seed(seed)
    device = "cuda"
    groups = rows // GROUP_ROWS
    width = shared_pages + private_pages
    num_pages = groups * shared_pages + rows * private_pages + 4
    k_buf = torch.randn(
        num_pages * PAGE, HEADS_KV, DIM, dtype=torch.float16, device=device
    )
    v_buf = torch.randn(
        num_pages * PAGE, HEADS_KV, DIM, dtype=torch.float16, device=device
    )
    table = torch.zeros(rows, width, dtype=torch.int32, device=device)
    cursor = groups * shared_pages
    for group in range(groups):
        base = group * shared_pages
        table[group * GROUP_ROWS : (group + 1) * GROUP_ROWS, :shared_pages] = (
            torch.arange(base, base + shared_pages, device=device, dtype=torch.int32)
        )
        for slot in range(GROUP_ROWS):
            row = group * GROUP_ROWS + slot
            table[row, shared_pages:] = torch.arange(
                cursor, cursor + private_pages, device=device, dtype=torch.int32
            )
            cursor += private_pages
    seq_lens = torch.full(
        (rows,), width * PAGE, dtype=torch.int32, device=device
    )
    q = torch.randn(rows, HEADS, DIM, dtype=torch.float16, device=device)
    return k_buf, v_buf, table, seq_lens, q


def reference(k_buf, v_buf, table, q, rows, shared_pages, private_pages):
    """Exact FP32 attention over each row's full physical sequence."""
    page = PAGE
    k4 = k_buf.view(-1, page, HEADS_KV, DIM)
    v4 = v_buf.view(-1, page, HEADS_KV, DIM)
    tokens = table.shape[1] * page
    out = torch.empty(rows, HEADS, DIM, dtype=torch.float16, device="cuda")
    groups = HEADS // HEADS_KV
    for row in range(rows):
        pages = table[row].long()
        k = k4[pages].reshape(tokens, HEADS_KV, DIM)
        v = v4[pages].reshape(tokens, HEADS_KV, DIM)
        k = k.float().repeat_interleave(groups, dim=1)
        v = v.float().repeat_interleave(groups, dim=1)
        qq = q[row].float().unsqueeze(1)  # [H, 1, DIM]
        merged = torch.nn.functional.scaled_dot_product_attention(
            qq, k.permute(1, 0, 2), v.permute(1, 0, 2)
        )
        out[row] = merged.squeeze(1)
    return out


def run_case(rows, shared_pages, private_pages, seed):
    device = "cuda"
    k_buf, v_buf, table, seq_lens, q = build_case(
        rows, shared_pages, private_pages, seed
    )
    page = PAGE
    num_pages = k_buf.numel() // (page * HEADS_KV * DIM)
    width = table.shape[1]
    groups = rows // GROUP_ROWS
    prefix, suffix, merge = get_shared_decode_kernels(
        batch=rows,
        group_rows=GROUP_ROWS,
        heads=HEADS,
        heads_kv=HEADS_KV,
        dim=DIM,
        page_size=page,
        max_blocks=width,
        num_pages=num_pages,
        suffix_splits=8,
        min_tokens_per_split=_min_tokens_per_split(),
        suffix_block_m=32,
        suffix_threads=256,
    )
    shared_pages_t = group_shared_pages(table, seq_lens, groups, GROUP_ROWS, page)
    shared_tokens = shared_pages_t * page
    per_row = shared_pages_t.repeat_interleave(GROUP_ROWS)
    start_tokens = per_row * page
    suffix_lens = seq_lens - start_tokens
    lut = torch.zeros((256,), dtype=torch.float16, device=device)
    k4 = k_buf.view(num_pages, page, HEADS_KV, DIM)
    v4 = v_buf.view(num_pages, page, HEADS_KV, DIM)
    scale = 1.0 / math.sqrt(DIM)
    prefix_o, prefix_lse = prefix(q, k4, v4, table, shared_tokens, scale)
    suffix_o, suffix_lse = suffix(
        q, k4, v4, lut, table, suffix_lens, start_tokens, scale, 1.0, 1.0
    )
    merged = merge(
        prefix_o, prefix_lse, suffix_o, suffix_lse, suffix_lens, shared_tokens
    )
    # E061 single-pass reference: same KV, same page table, one kernel.
    e061_partial, e061_combine = get_paged_decode_kernels(
        batch=rows,
        heads=HEADS,
        heads_kv=HEADS_KV,
        dim=DIM,
        page_size=page,
        num_pages=num_pages,
        max_blocks=width,
        block_m=32,
        threads=256,
    )[:2]
    kv_start = torch.zeros((rows,), dtype=torch.int32, device=device)
    e061_o, e061_lse = e061_partial(
        q, k4, v4, lut, table, seq_lens, kv_start, scale, 1.0, 1.0
    )
    e061 = e061_combine(e061_o, e061_lse, seq_lens)[:rows]
    torch.cuda.synchronize()
    ref = reference(k_buf, v_buf, table, q, rows, shared_pages, private_pages)
    delta = (merged.float() - ref.float()).abs()
    e061_delta = (merged.float() - e061.float()).abs()
    changed = (merged != e061).float().mean().item()
    absmax = ref.float().abs().max().item()
    return {
        "rows": rows,
        "shared_pages": int(shared_pages),
        "private_pages": int(private_pages),
        "shared_tokens": int(shared_tokens[0]),
        "suffix_tokens": int(suffix_lens[0]),
        "detected_shared_pages": shared_pages_t.tolist(),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "ref_absmax": absmax,
        "relative": float(delta.max() / max(absmax, 1e-6)),
        "e061_max_abs": float(e061_delta.max()),
        "e061_mean_abs": float(e061_delta.mean()),
        "e061_changed_fraction": float(changed),
        "finite": bool(torch.isfinite(merged).all()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    parser.add_argument("--threshold", type=float, default=0.02)
    args = parser.parse_args()
    cases = [
        run_case(8, 8, 8, seed=1),
        run_case(32, 4, 4, seed=2),
        run_case(32, 16, 4, seed=3),
        run_case(16, 0, 8, seed=4),
        # Service shape: 32K/75% is 96 shared + 32 private pages; 16K/75% is
        # 48 shared + 16 private. Both are covered by the cases below.
        run_case(32, 48, 16, seed=5),
        run_case(32, 96, 32, seed=6),
    ]
    passed = all(
        c["finite"] and c["relative"] <= args.threshold for c in cases
    )
    result = {"threshold": args.threshold, "passed": passed, "cases": cases}
    text = json.dumps(result, indent=1, sort_keys=True)
    print(text)
    if args.json:
        with open(args.json, "w") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
