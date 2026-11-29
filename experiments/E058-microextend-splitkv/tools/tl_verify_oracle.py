"""Micro-extend verify kernel vs an FP32 reference (page=256, D128, GQA 16/4).

Covers what the production dispatch relies on: batch buckets 1/2/4/8, extend
lengths 1..10, page-misaligned prefixes and per-sequence ragged extents. The
padded tail rows of a bucket carry zero-length sequences, exactly as the
backend builds them.
"""
import torch

from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged import get_paged_kernel
from sglang.srt.layers.attention.tilelang_fa_v100._paged_adapter import paged_forward

torch.manual_seed(0)
D, H, HK, PBS = 128, 16, 4, 256
SCALE = float(1.0 / D) ** 0.5


def build(batch, prefix, extend):
    lens = [p + e for p, e in zip(prefix, extend)]
    need = sum((l + PBS - 1) // PBS for l in lens)
    num_pages = need * 3 + 8
    max_blocks = (max(lens) + PBS - 1) // PBS
    k_cache = torch.zeros(num_pages, PBS, HK, D, device="cuda", dtype=torch.float16)
    v_cache = torch.zeros_like(k_cache)
    qt, logical = [], []
    for b in range(batch):
        qt.append(torch.randn(extend[b], H, D, device="cuda", dtype=torch.float16))
        logical.append(
            (
                torch.randn(lens[b], HK, D, device="cuda", dtype=torch.float16),
                torch.randn(lens[b], HK, D, device="cuda", dtype=torch.float16),
            )
        )
    q = torch.cat(qt, 0)
    block_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
    logical_pages = []
    running = 0
    for b in range(batch):
        k, v = logical[b]
        n_pages = (lens[b] + PBS - 1) // PBS
        pages = (torch.arange(running, running + n_pages, device="cuda", dtype=torch.int32) * 3 + 1)
        block_table[b, :n_pages] = pages
        logical_pages.append(pages)
        for t in range(lens[b]):
            p, off = int(pages[t // PBS]), t % PBS
            k_cache[p, off] = k[t]
            v_cache[p, off] = v[t]
        running += n_pages
    qsl = torch.tensor([0] + list(torch.cumsum(torch.tensor(extend), 0).tolist()),
                       device="cuda", dtype=torch.int32)
    return dict(q=q, qt=qt, k_cache=k_cache, v_cache=v_cache, logical=logical,
                block_table=block_table, lens=lens, prefix=prefix, extend=extend,
                qsl=qsl, num_pages=num_pages, max_blocks=max_blocks)


def reference(case):
    out = torch.zeros(case["q"].shape, dtype=torch.float32, device="cuda")
    start = 0
    for b in range(len(case["extend"])):
        k, v = case["logical"][b]
        k = k.float().repeat_interleave(H // HK, dim=1)
        v = v.float().repeat_interleave(H // HK, dim=1)
        for i in range(case["extend"][b]):
            upto = case["prefix"][b] + i + 1
            s = torch.einsum("hd,thd->ht", case["qt"][b][i].float(), k[:upto]) * SCALE
            out[start + i] = torch.einsum("ht,thd->hd", torch.softmax(s, -1), v[:upto])
        start += case["extend"][b]
    return out


def run(case, mode):
    kw = dict(block_size=PBS, num_kv_heads=HK, softmax_scale=SCALE, causal=True)
    if mode == "verify":
        kw["linear_verify"] = True
    elif mode == "ordinary":
        kw["max_tokens_hint"] = max(case["extend"])
    res = paged_forward(case["q"], case["k_cache"], case["v_cache"], case["block_table"],
                        torch.tensor(case["lens"], device="cuda", dtype=torch.int32),
                        case["qsl"],
                        torch.tensor(case["prefix"], device="cuda", dtype=torch.int32),
                        **kw)
    return res[0] if isinstance(res, (tuple, list)) else res


CASES = [
    (1, [300], [1]),
    (1, [777], [10]),
    (1, [4096], [5]),
    (2, [300, 1024], [1, 10]),
    (4, [777, 1300, 2048, 4096], [10, 5, 1, 8]),
    (8, [300, 511, 777, 1024, 1300, 2048, 4096, 6000], [1, 2, 3, 4, 5, 8, 10, 7]),
]
worst = 0.0
for batch, prefix, extend in CASES:
    assert len(prefix) == batch == len(extend)
    case = build(batch, prefix, extend)
    ref = reference(case)
    vout = run(case, "verify")
    oout = run(case, "ordinary")
    d = (vout.float() - ref).abs()
    dd = (vout.float() - oout.float()).abs()
    tol = 2e-2 * ref.abs().max().item()
    worst = max(worst, d.max().item() / tol)
    print(
        f"batch={batch} extend={extend} prefix={prefix} "
        f"max|Δref|={d.max().item():.5f} mean={d.mean().item():.6f} "
        f"max|Δordinary|={dd.max().item():.5f} "
        f"tol={tol:.4f} {'PASS' if d.max().item() < tol else 'FAIL'}"
    )
print("worst / tol =", round(worst, 3))
