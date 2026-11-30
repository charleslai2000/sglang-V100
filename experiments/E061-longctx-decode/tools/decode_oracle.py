"""Numerical oracle for the SM70 FP16 grouped decode kernel path.

Compares the TileLang grouped exact split-KV decoder against an fp32 reference
over the same page-first KV, including ragged batch rows and zero-length
(padded) rows, which the CUDA-graph bucket padding relies on.

    python decode_oracle.py
"""
import os
import sys

import torch

REPO = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
)
sys.path.insert(0, os.path.join(REPO, "python"))

PAGE = 256
DIM = 128
HEADS = 16
HEADS_KV = 4
GROUP = HEADS // HEADS_KV


def reference(q, k4, v4, table, seq_lens, scale):
    """fp32 eager attention over each row's own pages."""
    batch, heads, _ = q.shape
    out = torch.zeros(batch, heads, DIM, dtype=torch.float32, device=q.device)
    for row in range(batch):
        length = int(seq_lens[row])
        if length == 0:
            continue
        pages = table[row, : (length + PAGE - 1) // PAGE].long()
        k = k4[pages].reshape(-1, HEADS_KV, DIM)[:length].float()
        v = v4[pages].reshape(-1, HEADS_KV, DIM)[:length].float()
        for head in range(heads):
            kv_head = head // GROUP
            scores = (q[row, head].float() @ k[:, kv_head].T) * scale
            probs = torch.softmax(scores, dim=-1)
            out[row, head] = probs @ v[:, kv_head]
    return out


def case(name, lengths, seed, bucket=None):
    torch.manual_seed(seed)
    device = "cuda"
    batch = bucket or len(lengths)
    max_pages = (max(lengths) + PAGE - 1) // PAGE if max(lengths) else 1
    num_pages = max_pages * len(lengths) + 4
    k4 = (torch.randn(num_pages, PAGE, HEADS_KV, DIM, device=device) * 0.05).half()
    v4 = (torch.randn(num_pages, PAGE, HEADS_KV, DIM, device=device) * 0.05).half()
    table = torch.zeros(batch, max_pages, dtype=torch.int32, device=device)
    cursor = 0
    for row, length in enumerate(lengths):
        pages = (length + PAGE - 1) // PAGE
        table[row, :pages] = torch.arange(
            cursor, cursor + pages, dtype=torch.int32, device=device
        )
        cursor += pages
    seq_lens = torch.zeros(batch, dtype=torch.int32, device=device)
    seq_lens[: len(lengths)] = torch.tensor(lengths, dtype=torch.int32, device=device)
    q = torch.randn(batch, HEADS, DIM, dtype=torch.float16, device=device)
    scale = 1.0 / (DIM**0.5)

    from sglang.srt.layers.attention.tilelang_fa_v100._paged_adapter import (
        grouped_decode_forward,
    )

    out = grouped_decode_forward(q, k4, v4, table, seq_lens, softmax_scale=scale)
    torch.cuda.synchronize()
    ref = reference(q, k4, v4, table, seq_lens, scale)
    valid = seq_lens > 0
    diff = (out.float() - ref).abs()
    absmax = ref.abs().max().item()
    real = diff[valid]
    padded = diff[~valid] if (~valid).any() else None
    result = {
        "case": name,
        "lengths": list(lengths),
        "bucket": batch,
        "max_abs_diff": round(real.max().item(), 6),
        "mean_abs_diff": round(real.mean().item(), 7),
        "ref_absmax": round(absmax, 4),
        "rel_to_absmax": round(real.max().item() / absmax, 6),
        "padded_max": None if padded is None else round(padded.max().item(), 6),
        "finite": bool(torch.isfinite(out).all().item()),
    }
    print(result, flush=True)
    return result


def main():
    results = [
        case("uniform_1k", [1024] * 8, seed=7),
        case("ragged", [32768, 12345, 777, 300, 4096, 256, 255, 1], seed=11),
        case("padded_bucket32", [32768, 8192, 1024], seed=13, bucket=32),
        case("page_unaligned", [300, 257, 1, 4095], seed=17),
    ]
    worst = max(r["rel_to_absmax"] for r in results)
    padded = [r["padded_max"] for r in results if r["padded_max"] is not None]
    print(
        f"worst rel_to_absmax={worst:.2e} padded_max={max(padded) if padded else 0:.2e}"
    )
    assert all(r["finite"] for r in results), "non-finite output"
    assert worst < 2e-3, f"tolerance exceeded: {worst}"
    print("ORACLE OK")


if __name__ == "__main__":
    main()
