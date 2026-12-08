"""CUDA-event oracle for width-7 Prefill and fused Decode on equal rows.

Uses actual row groups: batch rows [0:8] each contain 512 Prefill tokens;
rows [8:32] contain one Decode token each. Their input projections, weights,
initial Conv states, and cache indices are identical between split and
all-Prefill dispatch. Reports kernel execution and full row-batch execution
separately, and checks output and final state with fp16-ordering tolerance.
"""
import statistics
import torch
from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn
from sglang.srt.models.lfm3_conv import lfm3_short_conv_decode


def median_event_ms(fn, repeats):
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return statistics.median(values), values


def main():
    device = "cuda"
    prefill_rows, decode_rows, dim, prefill_len, repeats = 8, 24, 2048, 512, 31
    lengths = [prefill_len] * prefill_rows + [1] * decode_rows
    total_tokens = sum(lengths)
    torch.manual_seed(411)
    proj = torch.randn(total_tokens, 3 * dim, device=device, dtype=torch.float16)
    weight = torch.randn(dim, 7, device=device, dtype=torch.float16)
    bias = torch.randn(dim, device=device, dtype=torch.float16)
    initial_state = torch.randn(33, dim, 6, device=device, dtype=torch.float16)
    starts = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], device=device, dtype=torch.int32
    )
    prefill_starts = starts[: prefill_rows + 1]
    prefill_slots = torch.arange(1, prefill_rows + 1, device=device, dtype=torch.int32)
    decode_slots = torch.arange(prefill_rows + 1, 33, device=device, dtype=torch.int32)
    all_slots = torch.arange(1, 33, device=device, dtype=torch.int32)
    flags = torch.ones(32, device=device, dtype=torch.int32)
    input_gate = proj[:, :dim] * proj[:, 2 * dim :]
    view = input_gate.T
    prefill_view = view[:, : prefill_rows * prefill_len]
    prefill_contiguous = prefill_view.contiguous()
    decode_proj = proj[prefill_rows * prefill_len :]
    prefill_cpu_lens = lengths[:prefill_rows]

    def prefill(x, state, qsl, lens, slots):
        return causal_conv1d_fn(
            x,
            weight,
            bias,
            query_start_loc=qsl,
            seq_lens_cpu=lens,
            cache_indices=slots,
            has_initial_state=flags[: len(lens)],
            conv_states=state,
            activation=None,
        )

    def fused_decode(state):
        return lfm3_short_conv_decode(
            decode_proj, weight, bias, state, decode_slots
        )

    def all_prefill(state):
        return prefill(view, state, starts, lengths, all_slots)

    # Prewarm all kernel specializations and exclude JIT from steady-state samples.
    prefill(prefill_view, initial_state.clone(), prefill_starts, prefill_cpu_lens, prefill_slots)
    prefill(prefill_contiguous, initial_state.clone(), prefill_starts, prefill_cpu_lens, prefill_slots)
    fused_decode(initial_state.clone())
    all_prefill(initial_state.clone())
    torch.cuda.synchronize()

    # Matched numerical paths. Prefill output/state is bit-identical. Decode order
    # differs in fp16 multiply rounding and is checked against the measured delta.
    state_split = initial_state.clone()
    out_split_prefill = prefill(
        prefill_view, state_split, prefill_starts, prefill_cpu_lens, prefill_slots
    )
    out_split_decode = fused_decode(state_split)
    state_all = initial_state.clone()
    out_all = all_prefill(state_all)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_all[:, : prefill_rows * prefill_len], out_split_prefill, atol=0, rtol=0)
    out_all_decode_gated = out_all[:, prefill_rows * prefill_len :] * proj[
        prefill_rows * prefill_len :, dim : 2 * dim
    ].T
    decode_max_error = (out_all_decode_gated - out_split_decode.T).abs().max().item()
    torch.testing.assert_close(out_all_decode_gated, out_split_decode.T, atol=0.04, rtol=2e-3)
    state_max_error = (state_all - state_split).abs().max().item()
    torch.testing.assert_close(state_all, state_split, atol=0.04, rtol=2e-3)

    view_ms, _ = median_event_ms(
        lambda: prefill(prefill_view, initial_state.clone(), prefill_starts, prefill_cpu_lens, prefill_slots), repeats
    )
    copy_ms, _ = median_event_ms(lambda: input_gate.T.contiguous(), repeats)
    contiguous_ms, _ = median_event_ms(
        lambda: prefill(prefill_contiguous, initial_state.clone(), prefill_starts, prefill_cpu_lens, prefill_slots), repeats
    )
    decode_ms, _ = median_event_ms(lambda: fused_decode(initial_state.clone()), repeats)
    split_ms, _ = median_event_ms(
        lambda: (
            prefill(prefill_view, initial_state.clone(), prefill_starts, prefill_cpu_lens, prefill_slots),
            fused_decode(initial_state.clone()),
        ), repeats
    )
    all_prefill_ms, _ = median_event_ms(lambda: all_prefill(initial_state.clone()), repeats)
    print(
        {
            "gpu": torch.cuda.get_device_name(),
            "prefill_rows": prefill_rows,
            "prefill_tokens": prefill_rows * prefill_len,
            "decode_rows": decode_rows,
            "all_tokens": total_tokens,
            "steady_kernel_ms": {
                "prefill_transpose_view": round(view_ms, 4),
                "transpose_copy_only": round(copy_ms, 4),
                "prefill_contiguous": round(contiguous_ms, 4),
                "fused_decode": round(decode_ms, 4),
                "mixed_split_dispatch": round(split_ms, 4),
                "all_prefill_control": round(all_prefill_ms, 4),
            },
            "correctness": {
                "prefill_output_max_error": 0.0,
                "decode_output_max_error": decode_max_error,
                "final_state_max_error": state_max_error,
                "decode_atol_rtol": [0.04, 0.002],
            },
            "jit": "all Triton specializations prewarmed; excluded from medians",
            "host_wait": "event timings include GPU execution; no per-layer CPU synchronization",
        }
    )


if __name__ == "__main__":
    main()
