#!/usr/bin/env python3
"""Replay production b32 decode states and capture one layer's Attention oracle.

The capture hook is installed only in this diagnostic process via sitecustomize.
At a requested generated step it records the actual layer Q, full production K/V
pool tensors, page table, sequence lengths and output for one request row, plus
an independent FP32 page-table-aware attention result for both TileLang and
native runs. It does not alter model tensors or forward execution.
"""
import json
import os
import sys

import torch

M01 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(M01, "../.."))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "experiments/E064b-service-perf/tools"))
sys.path.insert(0, M01)
sys.path.insert(0, os.path.join(M01, "tools"))

import bench
import harness


def load_contexts():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--page", type=int, default=256)
    parser.add_argument("--prefix-groups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--interleave", action="store_true")
    return bench.build_contexts(parser.parse_args([]))


def main():
    port = int(os.environ["M01_PROBE_PORT"])
    out = os.environ["M01_PROBE_OUTPUT"]
    token_ids_path = os.environ["M01_PROBE_TOKEN_IDS"]
    row = int(os.environ.get("M01_PROBE_ROW", "23"))
    fresh_seed = 7 + 16384 * 7 + 1000 + row
    fresh = bench.token_stream(1, seed=fresh_seed)
    context = load_contexts()["history"][row]
    prompt = context + fresh
    case = {
        "row": row,
        "prompt_len": len(prompt),
        "generated_offset": int(os.environ["M01_PROBE_STEP"]),
        "fresh_token": fresh[0],
    }

    def generate(prompt_ids, count, topk):
        return bench.generate(
            port,
            prompt_ids,
            count,
            logprobs=True,
            input_logprobs=False,
            top_logprobs_num=topk,
            timeout=1800,
        )

    # Warm this exact history + first generated token; measured cache hit must
    # be complete before a diagnostic result is retained.
    prefix = generate(prompt, 1, 0)
    case["prefix_warm"] = {
        "cached_tokens": prefix["cached_tokens"],
        "prompt_tokens": prefix["prompt_tokens"],
        "output_ids": prefix["output_ids"],
    }
    if prefix["cached_tokens"] is None or prefix["cached_tokens"] < len(prompt) - 1:
        raise RuntimeError(f"history failed to hit: {case['prefix_warm']}")

    ids = json.load(open(token_ids_path))[str(row)]
    step = int(os.environ["M01_PROBE_STEP"])
    if len(ids) <= step:
        raise RuntimeError(f"reference output lacks step {step}")
    # Continue the measured prefix with the native reference IDs up to, but not
    # including, the sampled target step. This keeps future attention inputs
    # identical despite the known greedy flip.
    fixed_prefix = prompt + ids[:step]
    # Exact prefix KV may not cover generated IDs; re-prefill only the one row.
    case["fixed_history_len"] = len(fixed_prefix)
    captured = generate(fixed_prefix, 1, 8)
    case["fixed_prefix_warm"] = {
        "cached_tokens": captured["cached_tokens"],
        "prompt_tokens": captured["prompt_tokens"],
        "output_ids": captured["output_ids"],
        "output_logprob": captured["token_logprobs"][0],
        "topk": captured["output_top_logprobs"][0],
    }
    # The sitecustomize hook writes actual model Q/K/V/page metadata for the
    # requested row and step. Verify it fired before marking the artifact useful.
    trace = os.environ.get("M01_DIVERGENCE_CAPTURE")
    if not trace or not os.path.exists(trace):
        raise RuntimeError("capture hook did not produce the requested Attention tensors")
    matches = []
    with open(trace) as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("boundary") == "attention_capture" and event.get("row") == row:
                matches.append(event)
    if not matches:
        raise RuntimeError("no production Attention capture for selected row")
    case["attention_capture"] = matches[-1]
    with open(out, "w") as stream:
        json.dump(case, stream, indent=2)
    print(json.dumps({"output": out, "row": row, "captured": len(matches)}))


if __name__ == "__main__":
    main()
