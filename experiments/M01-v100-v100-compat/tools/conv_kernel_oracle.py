import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.causal_conv1d_triton_w7 import causal_conv1d_fn
from sglang.srt.models.lfm3_conv import lfm3_short_conv_decode


def prefill_case(lengths, with_initial):
    torch.manual_seed(2026 + sum(lengths) + int(with_initial))
    dim, slots = 64, len(lengths) + 1
    total = sum(lengths)
    x = torch.randn(dim, total, device="cuda", dtype=torch.float16).contiguous()
    weight = torch.randn(dim, 7, device="cuda", dtype=torch.float16).contiguous()
    bias = torch.randn(dim, device="cuda", dtype=torch.float16)
    state = torch.randn(slots, dim, 6, device="cuda", dtype=torch.float16)
    ref_state = state.clone()
    indices = torch.arange(1, len(lengths) + 1, device="cuda", dtype=torch.int32)
    flags = torch.full((len(lengths),), with_initial, device="cuda", dtype=torch.bool)
    starts = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    out = causal_conv1d_fn(
        x, weight, bias, state, starts, lengths,
        cache_indices=indices, has_initial_state=flags, activation=None,
    )
    refs = []
    begin = 0
    for i, length in enumerate(lengths):
        seg = x[:, begin : begin + length]
        hist = ref_state[i + 1] if with_initial else torch.zeros_like(ref_state[i + 1])
        cat = torch.cat([hist, seg], dim=-1)
        refs.append(
            F.conv1d(
                cat.float().unsqueeze(0),
                weight.float().unsqueeze(1),
                bias.float(),
                groups=dim,
            )[0].to(torch.float16)
        )
        ref_state[i + 1] = cat[:, -6:]
        begin += length
    ref = torch.cat(refs, dim=-1)
    torch.cuda.synchronize()
    err = (out - ref).abs()
    state_err = (state - ref_state).abs().max().item()
    print(f"prefill lengths={lengths} initial={with_initial} max={err.max().item():.7g} mean={err.mean().item():.7g} state={state_err:.7g}")
    assert state_err == 0
    assert err.max().item() <= 4e-3


def decode_case(rows=17):
    torch.manual_seed(77)
    dim, slots = 64, rows + 1
    proj = torch.randn(rows, 3 * dim, device="cuda", dtype=torch.float16)
    weight = torch.randn(dim, 7, device="cuda", dtype=torch.float16)
    bias = torch.randn(dim, device="cuda", dtype=torch.float16)
    state = torch.randn(slots, dim, 6, device="cuda", dtype=torch.float16)
    ref_state = state.clone()
    indices = torch.arange(1, rows + 1, device="cuda", dtype=torch.int64)
    got = lfm3_short_conv_decode(proj, weight, bias, state, indices)
    out = []
    for i, slot in enumerate(indices.tolist()):
        b, c, x = proj[i].chunk(3)
        bx = b * x
        window = torch.cat([ref_state[slot], bx[:, None]], dim=-1)
        conv = (window * weight).sum(-1).to(torch.float16) + bias
        out.append(c * conv)
        ref_state[slot] = window[:, -6:]
    ref = torch.stack(out)
    torch.cuda.synchronize()
    err = (got - ref).abs()
    state_err = (state - ref_state).abs().max().item()
    print(f"decode rows={rows} max={err.max().item():.7g} mean={err.mean().item():.7g} state={state_err:.7g}")
    assert torch.equal(state, ref_state)
    assert torch.equal(got, ref)


if __name__ == "__main__":
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    prefill_case([1], False)
    prefill_case([3, 9, 17, 31], True)
    prefill_case([2, 8, 9, 15, 33], False)
    decode_case()
    print("ALL CONV ORACLES PASS")
