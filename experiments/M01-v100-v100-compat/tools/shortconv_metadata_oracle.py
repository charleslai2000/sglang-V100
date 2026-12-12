"""V100 oracle for LFM3 ShortConv prefill with precomputed CPU sequence lengths."""

import torch
import torch.nn.functional as F

from sglang.srt.models.lfm3 import Lfm3ShortConv


def run_case(lengths, has_state):
    torch.manual_seed(9100 + sum(lengths) + int(has_state))
    device = "cuda"
    dim = 64
    batch = len(lengths)
    total = sum(lengths)
    obj = Lfm3ShortConv.__new__(Lfm3ShortConv)
    torch.nn.Module.__init__(obj)
    obj.conv_weight = torch.nn.Parameter(
        torch.randn(dim, 7, device=device, dtype=torch.float16), requires_grad=False
    )
    obj.conv_bias = torch.nn.Parameter(
        torch.randn(dim, device=device, dtype=torch.float16), requires_grad=False
    )
    x_token_major = torch.randn(total, dim, device=device, dtype=torch.float16)
    x = x_token_major.transpose(0, 1)  # legacy non-contiguous channel-major view
    state0 = torch.randn(batch + 1, dim, 6, device=device, dtype=torch.float16)
    if not has_state:
        state0[1:].zero_()  # MambaPool alloc zero-initializes fresh request slots.
    state_seed = state0.clone()
    indices = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    starts = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], device=device, dtype=torch.int32
    )
    flags = torch.full((batch,), has_state, device=device, dtype=torch.bool)

    got_state = state0.clone()
    got = obj._conv_prefill_torch(
        x,
        got_state,
        indices,
        starts,
        seq_lens_cpu=list(lengths),
    )

    fallback_state = state0.clone()
    fallback = obj._conv_prefill_torch(
        x,
        fallback_state,
        indices,
        starts,
        seq_lens_cpu=None,
    )

    ref_state = state_seed.clone()
    outputs = []
    cursor = 0
    for row, length in enumerate(lengths):
        segment = x[:, cursor : cursor + length]
        history = ref_state[row + 1] if has_state else torch.zeros_like(ref_state[row + 1])
        joined = torch.cat((history, segment), dim=-1)
        outputs.append(
            F.conv1d(
                joined.float().unsqueeze(0),
                obj.conv_weight.float().unsqueeze(1),
                obj.conv_bias.float(),
                groups=dim,
            )[0].to(torch.float16)
        )
        ref_state[row + 1] = joined[:, -6:]
        cursor += length
    ref = torch.cat(outputs, dim=-1)
    torch.cuda.synchronize()

    output_err = (got - ref).abs().max().item()
    state_err = (got_state - ref_state).abs().max().item()
    path_err = (got - fallback).abs().max().item()
    fallback_state_err = (got_state - fallback_state).abs().max().item()
    print(
        f"lengths={lengths} initial={has_state} output={output_err:.7g} "
        f"state={state_err:.7g} metadata_vs_fallback={path_err:.7g} "
        f"state_metadata_vs_fallback={fallback_state_err:.7g}"
    )
    assert output_err <= 4e-3
    assert state_err == 0
    assert path_err == 0 and fallback_state_err == 0


if __name__ == "__main__":
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    run_case([1, 3, 9, 17], False)
    run_case([2, 8, 9, 15, 33], True)
    print("ALL CPU-LENGTH METADATA ORACLES PASS")
