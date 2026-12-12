import torch
from sglang.kernels.ops.mamba.cutedsl_gated_conv import gated_causal_conv1d_decode


def main():
    print("device", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    dim, width, slots = 32, 7, 2
    proj = torch.randn(1, dim * 3, device="cuda", dtype=torch.float16)
    state = torch.zeros(slots, dim, width - 1, device="cuda", dtype=torch.float16)
    weight = torch.randn(dim, width, device="cuda", dtype=torch.float16)
    slot = torch.tensor([0], device="cuda", dtype=torch.int64)
    try:
        output = gated_causal_conv1d_decode(proj, state, weight, None, slot)
        torch.cuda.synchronize()
        print("cute_sm70=PASS", output.shape)
    except Exception as exc:
        print("cute_sm70=FAIL", type(exc).__name__, str(exc))
        raise


if __name__ == "__main__":
    main()
