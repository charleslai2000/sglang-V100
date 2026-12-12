"""V100 microbench: legacy transposed view vs contiguous K=7 Triton input.

Measures projection-gating, transpose/copy, and Triton kernel separately with
CUDA events. Triton compilation is timed on the first invocation and excluded
from steady-state medians. Inputs/state/weights are shared across candidates.
"""
import argparse
import statistics
import torch

from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn


def timed_ms(fn, reps):
    samples = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), samples


def run(lengths, dim, reps):
    torch.manual_seed(777 + sum(lengths) + dim)
    dev = "cuda"
    total, batch = sum(lengths), len(lengths)
    proj = torch.randn(total, 3 * dim, device=dev, dtype=torch.float16)
    weight = torch.randn(dim, 7, device=dev, dtype=torch.float16)
    bias = torch.randn(dim, device=dev, dtype=torch.float16)
    state_seed = torch.randn(batch + 1, dim, 6, device=dev, dtype=torch.float16)
    slots = torch.arange(1, batch + 1, device=dev, dtype=torch.int32)
    qsl = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=dev, dtype=torch.int32)
    flags = torch.ones(batch, device=dev, dtype=torch.int32)
    lens_cpu = list(lengths)

    def gate():
        b, c, x = proj.chunk(3, dim=-1)
        return b * x, c

    # Compile/prewarm gate and Triton independently before collection.
    bx, c = gate()
    view = bx.transpose(0, 1)
    packed = view.contiguous()
    print(f"shape batch={batch} total={total} D={dim} lengths={lengths[:4]}... view_stride={view.stride()} packed_stride={packed.stride()}")

    def kernel(inp, state):
        return causal_conv1d_fn(inp, weight, bias, query_start_loc=qsl,
            seq_lens_cpu=lens_cpu, cache_indices=slots, has_initial_state=flags,
            conv_states=state, activation=None)

    # First invocation includes any lazy JIT compilation and is reported.
    state = state_seed.clone()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record(); out_view = kernel(view, state); t1.record(); t1.synchronize()
    compile_view = t0.elapsed_time(t1)
    state = state_seed.clone()
    t0.record(); out_pack = kernel(packed, state); t1.record(); t1.synchronize()
    compile_pack = t0.elapsed_time(t1)
    err = (out_view - out_pack).abs().max().item()

    gate_ms, _ = timed_ms(gate, reps)
    copy_ms, _ = timed_ms(lambda: bx.transpose(0, 1).contiguous(), reps)
    view_state, pack_state = state_seed.clone(), state_seed.clone()
    view_ms, view_samples = timed_ms(lambda: kernel(view, view_state), reps)
    pack_ms, pack_samples = timed_ms(lambda: kernel(packed, pack_state), reps)
    print({"compile_first_view_ms": round(compile_view, 3),
           "compile_first_packed_ms": round(compile_pack, 3),
           "gate_ms": round(gate_ms, 4), "transpose_copy_ms": round(copy_ms, 4),
           "kernel_view_ms": round(view_ms, 4), "kernel_packed_ms": round(pack_ms, 4),
           "view_stride": view.stride(), "packed_stride": packed.stride(),
           "max_output_diff": err,
           "view_samples": [round(x, 4) for x in view_samples],
           "packed_samples": [round(x, 4) for x in pack_samples]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--dim", type=int, default=2048)
    args = parser.parse_args()
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    for lens in ([16384], [2048] * 8, [512] * 32, [1] * 32):
        run(lens, args.dim, args.reps)
