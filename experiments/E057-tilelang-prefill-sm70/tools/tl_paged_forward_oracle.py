"""Numerical check: tilelang paged prefill vs an FP32 reference (page=256, D128)."""
import torch
from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged import get_paged_kernel

torch.manual_seed(0)
D, H, HK, PBS = 128, 16, 4, 256
lens = [600, 1024, 1300]            # total KV length per sequence
prefix = [300, 777, 1024]           # cached prefix: 300 and 777 are page-misaligned
extend = [l - p for l, p in zip(lens, prefix)]
batch = len(lens)
total_kv = sum(lens)
num_pages = ((total_kv + PBS - 1) // PBS) * 3 + 8
max_blocks = (max(lens) + PBS - 1) // PBS
k_cache = torch.zeros(num_pages, PBS, HK, D, device="cuda", dtype=torch.float16)
v_cache = torch.zeros_like(k_cache)
# LFM3 post-RoPE Q/K magnitudes are O(1) after normalization; use that range
qt = [torch.randn(extend[i], H, D, device="cuda", dtype=torch.float16) * 1.0 for i in range(batch)]
q = torch.cat(qt, 0)
block_table = torch.zeros(batch, max_blocks, device="cuda", dtype=torch.int32)
running = 0
logical = []
for b in range(batch):
    k = torch.randn(lens[b], HK, D, device="cuda", dtype=torch.float16) * 1.0
    v = torch.randn(lens[b], HK, D, device="cuda", dtype=torch.float16) * 1.0
    logical.append((k, v))
    n_pages = (lens[b] + PBS - 1) // PBS
    pages = torch.arange(running, running + n_pages, device="cuda", dtype=torch.int32)
    # physical pages are deliberately scattered but never shared between seqs
    pages = pages * 3 + 1
    block_table[b, : pages.numel()] = pages
    for t in range(lens[b]):
        pg, off = t // PBS, t % PBS
        p = int(pages[pg])
        k_cache[p, off] = k[t]
        v_cache[p, off] = v[t]
    running += n_pages
qsl = torch.tensor([0] + list(torch.cumsum(torch.tensor(extend), 0).tolist()), device="cuda", dtype=torch.int32)
cache_len = torch.tensor(lens, device="cuda", dtype=torch.int32)
pref = torch.tensor(prefix, device="cuda", dtype=torch.int32)
# go through the production adapter: exercises max_tokens (per-row extend) and
# the variable-length batch path rather than calling the kernel directly
from sglang.srt.layers.attention.tilelang_fa_v100._paged_adapter import paged_forward
res = paged_forward(q, k_cache, v_cache, block_table, cache_len, qsl, pref,
                    block_size=PBS, num_kv_heads=HK,
                    softmax_scale=float(1.0 / D) ** 0.5, causal=True)
out = res[0] if isinstance(res, (tuple, list)) else res
print('out shape', tuple(out.shape), out.dtype, 'n_out', len(res) if isinstance(res,(tuple,list)) else 1)

ref = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
start = 0
for b in range(batch):
    k, v = logical[b]
    k = k.float().repeat_interleave(H // HK, dim=1)
    v = v.float().repeat_interleave(H // HK, dim=1)
    for i in range(extend[b]):
        qi = start + i
        upto = prefix[b] + i + 1
        s = torch.einsum("hd,thd->ht", qt[b][i].float(), k[:upto]) * (1.0 / D) ** 0.5
        p = torch.softmax(s, dim=-1)
        ref[qi] = torch.einsum("ht,thd->hd", p, v[:upto])
    start += extend[b]
diff = (out.float() - ref).abs()
print(f"max|Δ|={diff.max().item():.5f} mean|Δ|={diff.mean().item():.6f} ref_absmax={ref.abs().max().item():.3f}")
tol = 2e-2 * ref.abs().max().item()   # FP16 output, tight relative bound
print(f"tol={tol:.4f} ({'PASS' if diff.max().item() < tol else 'FAIL'})")
