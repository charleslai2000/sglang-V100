#!/usr/bin/env python3
"""Numeric oracle for the SM70 paged prefill kernel and its in-place variant.

Builds a physical page pool with non-contiguous, page-permuted tables, then
compares the TileLang paged kernel against an exact float32 causal attention
over the same K/V for 1/5/10/256/1024-token extends at several prefix lengths.
"""
import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "source", "python"))

from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged import (  # noqa: E402
    get_paged_kernel,
)

PAGE = 256


def reference(q_rows, k_pages, v_pages, tables, seq_lens, prefix_lens, page):
    """Exact float32 causal attention per request over its physical pages."""
    out = []
    for row, (table, seq, prefix) in enumerate(zip(tables, seq_lens, prefix_lens)):
        k = torch.cat(
            [k_pages[int(p)] for p in table[: (seq + page - 1) // page]], dim=0
        )[:seq]
        v = torch.cat(
            [v_pages[int(p)] for p in table[: (seq + page - 1) // page]], dim=0
        )[:seq]
        q = q_rows[row].float()
        q_len, heads, dim = q.shape
        groups = heads // k.shape[1]
        k = k.float().repeat_interleave(groups, dim=1)
        v = v.float().repeat_interleave(groups, dim=1)
        scores = (
            torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(dim)
        )  # [heads, q, k]
        q_pos = torch.arange(prefix, prefix + q_len, device=q.device)[None, :, None]
        k_pos = torch.arange(seq, device=q.device)[None, None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out.append(
            torch.einsum("hqk,khd->qhd", probs, v).to(torch.float16)
        )
    return torch.cat(out, dim=0)


def run_case(prefix, q_len, heads=16, heads_kv=4, dim=128, seed=0, page=PAGE):
    torch.manual_seed(seed)
    device = "cuda"
    seq = prefix + q_len
    pages = (seq + page - 1) // page
    num_pages = pages * 3  # permuted pages plus unused slack
    k_pages = torch.randn(
        num_pages, page, heads_kv, dim, dtype=torch.float16, device=device
    )
    v_pages = torch.randn(
        num_pages, page, heads_kv, dim, dtype=torch.float16, device=device
    )
    perm = torch.randperm(num_pages, device=device)[:pages].to(torch.int32)
    table = perm.view(1, pages)
    q = torch.randn(1, q_len, heads, dim, dtype=torch.float16, device=device)
    seq_lens = torch.tensor([seq], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    prefs = torch.tensor([prefix], dtype=torch.int32, device=device)

    k4 = k_pages
    v4 = v_pages
    kernel = get_paged_kernel(
        batch=1,
        heads=heads,
        heads_kv=heads_kv,
        dim=dim,
        block_size=page,
        num_pages=num_pages,
        max_blocks=table.shape[1],
        causal=True,
        inplace=True,
    )
    out = torch.empty(1, q_len, heads, dim, dtype=torch.float16, device=device)
    kernel(
        q.view(-1, heads, dim),
        k4,
        v4,
        table,
        seq_lens,
        qsl,
        prefs,
        q_len,
        1.0 / math.sqrt(dim),
        out.view(-1, heads, dim),
    )
    torch.cuda.synchronize()
    got = out.view(-1, heads, dim)
    ref = reference(
        q.view(1, q_len, heads, dim),
        k_pages,
        v_pages,
        table,
        [seq],
        [prefix],
        page,
    )
    diff = (got.float() - ref.float()).abs()
    absmax = ref.float().abs().max().item()
    return {
        "prefix": prefix,
        "q_len": q_len,
        "seq": seq,
        "pages": pages,
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "ref_absmax": absmax,
        "relative": float(diff.max() / max(absmax, 1e-6)),
        "finite": bool(torch.isfinite(got).all()),
    }


def run_swa_case(prefix, q_len, window=256, heads=16, heads_kv=4, dim=128,
                 seed=0):
    """Token-granular window rail: table = window slots + new tokens.

    Mirrors the service's SWA path: page_block_size=1, cache_seqlens = rail
    length, prefix = rail length - q_len, and the kernel's own sliding-window
    mask at window - 1.
    """
    torch.manual_seed(seed)
    device = "cuda"
    rail_prefix = min(prefix, window - 1)
    rail_len = rail_prefix + q_len
    # A token pool large enough for the rail; slots are arbitrary so the test
    # also proves the table need not be page aligned.
    pool_tokens = rail_len * 2
    k_tok = torch.randn(pool_tokens, heads_kv, dim, dtype=torch.float16, device=device)
    v_tok = torch.randn(pool_tokens, heads_kv, dim, dtype=torch.float16, device=device)
    slots = torch.randperm(pool_tokens, device=device)[:rail_len].to(torch.int32)
    table = slots.view(1, rail_len)
    q = torch.randn(1, q_len, heads, dim, dtype=torch.float16, device=device)
    seq_lens = torch.tensor([rail_len], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    prefs = torch.tensor([rail_len - q_len], dtype=torch.int32, device=device)
    k4 = k_tok.view(pool_tokens, 1, heads_kv, dim)
    v4 = v_tok.view(pool_tokens, 1, heads_kv, dim)
    kernel = get_paged_kernel(
        batch=1,
        heads=heads,
        heads_kv=heads_kv,
        dim=dim,
        block_size=1,
        num_pages=pool_tokens,
        max_blocks=rail_len,
        causal=True,
        sliding_window_size=window - 1,
        inplace=True,
    )
    out = torch.empty(1, q_len, heads, dim, dtype=torch.float16, device=device)
    kernel(
        q.view(-1, heads, dim),
        k4,
        v4,
        table,
        seq_lens,
        qsl,
        prefs,
        q_len,
        1.0 / math.sqrt(dim),
        out.view(-1, heads, dim),
    )
    torch.cuda.synchronize()
    k = k_tok[slots.long()]
    v = v_tok[slots.long()]
    groups = heads // heads_kv
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)
    qf = q[0].float()
    scores = torch.einsum("qhd,khd->hqk", qf, kf) / math.sqrt(dim)
    q_pos = torch.arange(rail_len - q_len, rail_len, device=device)[None, :, None]
    k_pos = torch.arange(rail_len, device=device)[None, None, :]
    allowed = (k_pos <= q_pos) & (k_pos >= q_pos - (window - 1))
    scores = scores.masked_fill(~allowed, float("-inf"))
    ref = torch.einsum(
        "hqk,khd->qhd", torch.softmax(scores, dim=-1), vf
    ).to(torch.float16)
    diff = (out.view(-1, heads, dim).float() - ref.float()).abs()
    absmax = ref.float().abs().max().item()
    return {
        "prefix": prefix,
        "q_len": q_len,
        "rail_len": rail_len,
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "ref_absmax": absmax,
        "relative": float(diff.max() / max(absmax, 1e-6)),
        "finite": bool(torch.isfinite(out).all()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    parser.add_argument("--threshold", type=float, default=0.02)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    cases = []
    for q_len in (1, 5, 10, 256, 1024):
        for prefix in (0, 300, 777, 4096):
            if q_len == 1024 and prefix not in (0, 300):
                continue
            cases.append(run_case(prefix, q_len, seed=prefix + q_len))
    swa_cases = []
    for q_len in (1, 5, 10, 256, 1024):
        for prefix in (0, 300, 777, 4096):
            swa_cases.append(
                run_swa_case(prefix, q_len, seed=prefix * 2 + q_len)
            )
    passed = all(
        c["finite"] and c["relative"] <= args.threshold
        for c in cases + swa_cases
    )
    result = {
        "threshold": args.threshold,
        "passed": passed,
        "cases": cases,
        "swa_cases": swa_cases,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as stream:
            json.dump(result, stream, indent=2)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
