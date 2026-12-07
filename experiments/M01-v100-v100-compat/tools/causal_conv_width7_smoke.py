import torch

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn


def main():
    torch.manual_seed(42)
    batch, dim, width = 2, 128, 7
    lengths = [7, 12]
    total = sum(lengths)
    x = torch.randn(dim, total, device="cuda", dtype=torch.float16)
    weight = torch.randn(dim, width, device="cuda", dtype=torch.float16)
    states = torch.zeros(batch, dim, width - 1, device="cuda", dtype=torch.float16)
    qsl = torch.tensor([0, lengths[0], total], device="cuda", dtype=torch.int32)

    out = causal_conv1d_fn(
        x,
        weight,
        None,
        states,
        qsl,
        lengths,
        activation=None,
    )
    torch.cuda.synchronize()

    references = []
    start = 0
    for length in lengths:
        seq = x[:, start : start + length]
        per_channel = [
            torch.nn.functional.conv1d(
                torch.nn.functional.pad(seq[d : d + 1, None], (width - 1, 0)),
                weight[d : d + 1, None],
            )[0, 0]
            for d in range(dim)
        ]
        references.append(torch.stack(per_channel))
        start += length
    reference = torch.cat(references, dim=1)
    diff = (out - reference).abs()
    print(
        {
            "shape": list(out.shape),
            "width": width,
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
        }
    )


if __name__ == "__main__":
    main()
