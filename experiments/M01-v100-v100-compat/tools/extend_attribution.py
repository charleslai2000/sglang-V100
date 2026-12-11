#!/usr/bin/env python3
"""Attribute incremental-Prefill (micro-Extend) windows in a Kineto trace.

Extend forwards are identified by the Triton prefill attention kernels
(``_fwd_grouped_kernel_stage1``) whose duration is far above the decode-graph
replays. Consecutive long events are grouped into one forward window, and the
window is broken down by kernel family, so the cost can be attributed to
attention, short-conv, norm/rope, store-kv, GEMM and everything else.
"""
import argparse
import collections
import gzip
import json


def families(name):
    if "_fwd_grouped_kernel_stage1" in name or "_fwd_kernel_stage2" in name:
        return "attn.prefill_triton"
    if "short_conv" in name:
        return "conv.short"
    if "RMSNorm" in name or "rms_norm" in name:
        return "norm"
    if "rope" in name:
        return "rope"
    if "store_kvcache" in name:
        return "store_kv"
    if "cutlass" in name or "gemm" in name or "cublas" in name:
        return "gemm"
    if "act_and_mul" in name or "silu" in name:
        return "mlp.act"
    if "elementwise" in name or "copy" in name:
        return "elementwise"
    if "track_mamba" in name or "mamba" in name:
        return "mamba"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--threshold-ms", type=float, default=2.0)
    parser.add_argument("--gap-ms", type=float, default=60.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    with gzip.open(args.trace) as stream:
        events = json.load(stream)["traceEvents"]
    kernels = sorted(
        (
            event
            for event in events
            if event.get("cat") == "kernel" and event.get("dur", 0) > 0
        ),
        key=lambda event: event["ts"],
    )
    long_attn = [
        event
        for event in kernels
        if "_fwd_grouped_kernel_stage1" in event["name"]
        and event["dur"] / 1000.0 >= args.threshold_ms
    ]
    windows = []
    for event in long_attn:
        if windows and event["ts"] - windows[-1][-1]["ts"] <= args.gap_ms * 1000:
            windows[-1].append(event)
        else:
            windows.append([event])
    result = {"trace": args.trace, "windows": []}
    for index, anchors in enumerate(windows):
        start = anchors[0]["ts"] - 3000
        stop = anchors[-1]["ts"] + 60000
        members = [event for event in kernels if start <= event["ts"] <= stop]
        by_family = collections.Counter()
        by_name = collections.Counter()
        for event in members:
            by_family[families(event["name"])] += event["dur"]
            by_name[event["name"].split("(")[0][:80]] += event["dur"]
        span_ms = (members[-1]["ts"] + members[-1]["dur"] - members[0]["ts"]) / 1000
        gpu_ms = sum(event["dur"] for event in members) / 1000
        result["windows"].append(
            {
                "index": index,
                "anchor_attn_ms": [round(event["dur"] / 1000, 1) for event in anchors],
                "span_ms": round(span_ms, 1),
                "gpu_ms": round(gpu_ms, 1),
                "gpu_busy": round(gpu_ms / max(span_ms, 1e-9), 3),
                "families_ms": {
                    key: round(value / 1000, 1)
                    for key, value in by_family.most_common()
                },
                "top_kernels_ms": {
                    key: round(value / 1000, 1)
                    for key, value in by_name.most_common(8)
                },
            }
        )
    print(json.dumps(result, indent=2)[:12000])
    if args.out:
        with open(args.out, "w") as stream:
            json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
