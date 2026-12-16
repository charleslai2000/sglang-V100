#!/usr/bin/env python3
"""B8, q_len=2 TileLang FULL/SWA oracle for E067 transaction geometry."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(
    0,
    str(ROOT / "experiments/M01-v100-v100-compat/source/python"),
)
from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged import (  # noqa: E402
    get_paged_kernel,
)


PAGE = 256
BATCH = 8
Q_LEN = 2
HEADS = 16
KV_HEADS = 4
DIM = 128
WINDOW = 256
MAX_DISTANCE = WINDOW - 1


def _reference(q, k_by_row, v_by_row, *, prefixes, causal=True, max_distance=None):
    rows = []
    groups = HEADS // KV_HEADS
    for row, prefix in enumerate(prefixes):
        k = k_by_row[row].float().repeat_interleave(groups, dim=1)
        v = v_by_row[row].float().repeat_interleave(groups, dim=1)
        q_row = q[row].float()
        scores = torch.einsum("qhd,khd->hqk", q_row, k) / math.sqrt(DIM)
        q_pos = torch.arange(prefix, prefix + q_row.shape[0], device=q.device)
        k_pos = torch.arange(k.shape[0], device=q.device)
        allowed = torch.ones_like(scores, dtype=torch.bool)
        if causal:
            allowed &= k_pos[None, :] <= q_pos[:, None]
        if max_distance is not None:
            # Independent absolute-position contract: each query at q sees
            # keys in [max(0, q-D), q].
            allowed &= k_pos[None, :] >= q_pos[:, None] - max_distance
        scores = scores.masked_fill(~allowed, float("-inf"))
        rows.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
    return torch.cat(rows).to(torch.float16)


def run_full(prefixes, seed):
    torch.manual_seed(seed)
    device = "cuda"
    seq_lens = [p + Q_LEN for p in prefixes]
    page_counts = [(n + PAGE - 1) // PAGE for n in seq_lens]
    max_blocks = max(page_counts)
    num_pages = sum(page_counts) + BATCH
    k_pages = torch.randn(
        (num_pages, PAGE, KV_HEADS, DIM), dtype=torch.float16, device=device
    )
    v_pages = torch.randn_like(k_pages)
    order = torch.randperm(num_pages, device=device).tolist()
    tables = torch.zeros((BATCH, max_blocks), dtype=torch.int32, device=device)
    k_by_row, v_by_row = [], []
    cursor = 0
    for row, (seq, count) in enumerate(zip(seq_lens, page_counts)):
        ids = order[cursor : cursor + count]
        cursor += count
        tables[row, :count] = torch.tensor(ids, dtype=torch.int32, device=device)
        k_by_row.append(
            torch.cat([k_pages[i] for i in ids], dim=0)[:seq]
        )
        v_by_row.append(
            torch.cat([v_pages[i] for i in ids], dim=0)[:seq]
        )
    q = torch.randn((BATCH, Q_LEN, HEADS, DIM), dtype=torch.float16, device=device)
    seq_dev = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    qsl = torch.arange(0, (BATCH + 1) * Q_LEN, Q_LEN, dtype=torch.int32, device=device)
    pref_dev = torch.tensor(prefixes, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    kernel = get_paged_kernel(
        batch=BATCH, heads=HEADS, heads_kv=KV_HEADS, dim=DIM,
        block_size=PAGE, num_pages=num_pages, max_blocks=max_blocks,
        causal=True, inplace=True,
    )
    kernel(q.view(-1, HEADS, DIM), k_pages, v_pages, tables, seq_dev, qsl,
           pref_dev, Q_LEN, 1.0 / math.sqrt(DIM), out.view(-1, HEADS, DIM))
    torch.cuda.synchronize()
    ref = _reference(q, k_by_row, v_by_row, prefixes=prefixes)
    diff = (out.view(-1, HEADS, DIM).float() - ref.float()).abs()
    return {
        "kind": "FULL",
        "prefixes": prefixes,
        "q_lens": [Q_LEN] * BATCH,
        "seq_lens": seq_lens,
        "pages_per_row": page_counts,
        "physical_page_ids": [
            tables[row, :count].cpu().tolist()
            for row, count in enumerate(page_counts)
        ],
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "reference_absmax": float(ref.float().abs().max().item()),
        "relative": float(diff.max().item() / max(ref.float().abs().max().item(), 1e-6)),
        "finite": bool(torch.isfinite(out).all().item()),
    }


def run_swa(prefixes, seed):
    torch.manual_seed(seed)
    device = "cuda"
    rail_prefixes = [min(p, MAX_DISTANCE) for p in prefixes]
    rail_lens = [p + Q_LEN for p in rail_prefixes]
    max_blocks = max(rail_lens)
    pool_tokens = sum(rail_lens) * 2 + 32
    k_pool = torch.randn((pool_tokens, KV_HEADS, DIM), dtype=torch.float16, device=device)
    v_pool = torch.randn_like(k_pool)
    order = torch.randperm(pool_tokens, device=device)
    tables = torch.zeros((BATCH, max_blocks), dtype=torch.int32, device=device)
    k_by_row, v_by_row = [], []
    cursor = 0
    for row, count in enumerate(rail_lens):
        ids = order[cursor : cursor + count]
        cursor += count
        tables[row, :count] = ids.to(torch.int32)
        k_by_row.append(k_pool.index_select(0, ids.long()))
        v_by_row.append(v_pool.index_select(0, ids.long()))
    q = torch.randn((BATCH, Q_LEN, HEADS, DIM), dtype=torch.float16, device=device)
    seq_dev = torch.tensor(rail_lens, dtype=torch.int32, device=device)
    qsl = torch.arange(0, (BATCH + 1) * Q_LEN, Q_LEN, dtype=torch.int32, device=device)
    pref_dev = torch.tensor(rail_prefixes, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    kernel = get_paged_kernel(
        batch=BATCH, heads=HEADS, heads_kv=KV_HEADS, dim=DIM,
        block_size=1, num_pages=pool_tokens, max_blocks=max_blocks,
        causal=True, sliding_window_size=MAX_DISTANCE, inplace=True,
    )
    kernel(q.view(-1, HEADS, DIM), k_pool.view(pool_tokens, 1, KV_HEADS, DIM),
           v_pool.view(pool_tokens, 1, KV_HEADS, DIM), tables, seq_dev, qsl,
           pref_dev, Q_LEN, 1.0 / math.sqrt(DIM), out.view(-1, HEADS, DIM))
    torch.cuda.synchronize()
    ref = _reference(
        q, k_by_row, v_by_row, prefixes=rail_prefixes,
        max_distance=MAX_DISTANCE,
    )
    diff = (out.view(-1, HEADS, DIM).float() - ref.float()).abs()
    return {
        "kind": "SWA",
        "formal_prefixes": prefixes,
        "rail_prefixes": rail_prefixes,
        "q_lens": [Q_LEN] * BATCH,
        "rail_lens": rail_lens,
        "physical_token_slots": [
            tables[row, :count].cpu().tolist()
            for row, count in enumerate(rail_lens)
        ],
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "reference_absmax": float(ref.float().abs().max().item()),
        "relative": float(diff.max().item() / max(ref.float().abs().max().item(), 1e-6)),
        "finite": bool(torch.isfinite(out).all().item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.02)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    cases = [
        run_full([111, 136, 125, 133, 137, 132, 147, 139], 6732401),
        run_swa([111, 136, 125, 133, 137, 132, 147, 139], 6732402),
        run_full([254, 255, 256, 257, 4095, 4096, 4097, 510], 6732403),
        run_swa([254, 255, 256, 257, 4095, 4096, 4097, 510], 6732404),
    ]
    passed = all(
        row["finite"] and row["relative"] <= args.threshold for row in cases
    )
    result = {
        "batch_size": BATCH,
        "q_len_per_row": Q_LEN,
        "page_size": PAGE,
        "swa_window": WINDOW,
        "swa_max_distance": MAX_DISTANCE,
        "threshold": args.threshold,
        "passed": passed,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "out": str(args.out),
        "passed": passed,
        "cases": [
            {k: row[k] for k in ("kind", "max_abs", "mean_abs", "relative", "finite")}
            for row in cases
        ],
    }, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
