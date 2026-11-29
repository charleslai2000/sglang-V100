"""Three-way micro-extend timing: Triton, ordinary TileLang, grouped split-KV.

Kernel-level only (no HTTP): hot prefix already resident, 1..10 new tokens.
"""
import statistics
import sys

import torch

sys.path.insert(0, "/data/workspace/3rdparty/sglang-V100/python")
from sglang.kernels.ops.attention.extend_attention import (  # noqa: E402
    extend_attention_fwd,
)
from sglang.srt.layers.attention.tilelang_fa_v100._paged_adapter import (  # noqa: E402
    paged_forward,
)

D, H, HK, PBS = 128, 16, 4, 256
SCALE = float(1.0 / D) ** 0.5


def build(prefix, extend):
    batch = len(prefix)
    lens = [p + e for p, e in zip(prefix, extend)]
    need = sum((l + PBS - 1) // PBS for l in lens)
    num_pages = need * 3 + 8
    k_cache = torch.randn(num_pages, PBS, HK, D, device="cuda", dtype=torch.float16)
    v_cache = torch.randn(num_pages, PBS, HK, D, device="cuda", dtype=torch.float16)
    q = torch.randn(sum(extend), H, D, device="cuda", dtype=torch.float16)
    new_k = torch.randn(sum(extend), HK, D, device="cuda", dtype=torch.float16)
    new_v = torch.randn(sum(extend), HK, D, device="cuda", dtype=torch.float16)
    table = torch.zeros(batch, (max(lens) + PBS - 1) // PBS, device="cuda", dtype=torch.int32)
    running = 0
    for b in range(batch):
        n_pages = (lens[b] + PBS - 1) // PBS
        pages = torch.arange(running, running + n_pages, device="cuda", dtype=torch.int32) * 3 + 1
        table[b, :n_pages] = pages
        # scatter the new tokens so the frozen prefix is genuinely hot
        start = sum(extend[:b])
        for t in range(prefix[b], lens[b]):
            p, off = int(pages[t // PBS]), t % PBS
            k_cache[p, off] = new_k[start + t - prefix[b]]
            v_cache[p, off] = new_v[start + t - prefix[b]]
        running += n_pages
    qsl = torch.tensor([0] + list(torch.cumsum(torch.tensor(extend), 0).tolist()),
                       device="cuda", dtype=torch.int32)
    return dict(batch=batch, lens=lens, prefix=prefix, extend=extend, q=q,
                k_cache=k_cache, v_cache=v_cache, table=table, qsl=qsl,
                new_k=new_k, new_v=new_v, num_pages=num_pages)


def triton(case):
    """Triton reference path over a dense pool, same maths."""
    total = sum(case["lens"])
    k_pool = torch.empty(total, HK, D, device="cuda", dtype=torch.float16)
    v_pool = torch.empty(total, HK, D, device="cuda", dtype=torch.float16)
    kv_indices, kv_indptr = [], [0]
    running = 0
    for b, plen in enumerate(case["prefix"]):
        k_pool[running : running + case["lens"][b]] = 0.0
        kv_indices.append(torch.arange(running, running + plen, device="cuda", dtype=torch.int64))
        kv_indptr.append(kv_indptr[-1] + plen)
        running += case["lens"][b]
    kv_indices = torch.cat(kv_indices)
    o = torch.empty_like(case["q"])

    def call():
        extend_attention_fwd(
            case["q"], case["new_k"], case["new_v"], o,
            k_pool, v_pool,
            case["qsl"], torch.tensor(kv_indptr, device="cuda", dtype=torch.int32),
            kv_indices, None, True, None,
            max(case["extend"]), 1.0, 1.0, sm_scale=SCALE,
        )
        return o

    return call


def tilelang(case, verify):
    kw = dict(block_size=PBS, num_kv_heads=HK, softmax_scale=SCALE, causal=True)
    if verify:
        kw["linear_verify"] = True
    else:
        kw["max_tokens_hint"] = max(case["extend"])
    seq = torch.tensor(case["lens"], device="cuda", dtype=torch.int32)
    pref = torch.tensor(case["prefix"], device="cuda", dtype=torch.int32)

    def call():
        return paged_forward(case["q"], case["k_cache"], case["v_cache"], case["table"],
                             seq, case["qsl"], pref, **kw)[0]

    return call


def time_call(fn, iters=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(iters)]
    for s, e in evs:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in evs) * 1000.0  # us


print(f"{'prefix':>6} {'ext':>3} {'bs':>2} | {'triton':>9} {'tl_ord':>9} {'tl_verify':>9} "
      f"| {'vs triton':>9} {'vs ord':>7}")
for prefix_len in (4096, 16384, 32768):
    for ext in (5, 8, 10):
        for bs in (1, 2, 4, 8):
            case = build([prefix_len] * bs, [ext] * bs)
            t = time_call(triton(case))
            o = time_call(tilelang(case, False))
            v = time_call(tilelang(case, True))
            print(f"{prefix_len:>6} {ext:>3} {bs:>2} | {t:>9.1f} {o:>9.1f} {v:>9.1f} "
                  f"| {t / v:>8.2f}x {o / v:>6.2f}x", flush=True)
