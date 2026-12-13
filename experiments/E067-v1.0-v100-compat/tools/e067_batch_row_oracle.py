#!/usr/bin/env python3
"""Compare each captured grouped Micro-Extend row to independent teacher forcing."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/E068-e066-v1-migration/tools"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--result-prefix", required=True,
                        help="Filename suffix, e.g. e067-capacity2-run4")
    parser.add_argument("--result-indices", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--main-indices", type=int, nargs="*", default=[1, 2])
    parser.add_argument("--runner-port", type=int, default=29874)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import torch
    from e068_teacher_forcing import load_runner, teacher_force

    capture = json.loads(Path(args.capture).read_text().splitlines()[0])
    results_dir = Path(args.results_dir)
    rows_by_rid = {row["rid"]: row for row in capture["row_slices"]}
    runner = config = None
    result = {"forward_batch_size": capture["batch_size"], "rows": [], "main_holders": []}
    try:
        runner, config = load_runner(args.runner_port)
        for index in args.result_indices:
            sdk = json.loads((results_dir / f"rid{index}-{args.result_prefix}.json").read_text())
            rid = sdk["rid"]
            if rid not in rows_by_rid:
                raise AssertionError(f"grouped Forward has no slice for {rid}")
            row = rows_by_rid[rid]
            prompt = [int(x) for x in sdk["prompt_token_ids"]]
            generated = [int(x) for x in sdk["response_token_ids"]]
            formal_before = prompt + generated[:2]
            span_tokens = [int(x) for x in row["token_ids"]]
            if span_tokens != [generated[1], 101, 102]:
                raise AssertionError((rid, span_tokens, generated[:2]))
            sequence = formal_before + [101, 102]
            oracle = teacher_force(runner, config, sequence,
                                   rid=f"e067-row-oracle-{index}",
                                   chunk_size=args.chunk_size)
            start = len(formal_before) - 1
            native = [float(x) for x in row["input_token_logprobs"]]
            reference = [float(x) for x in oracle.causal_logprobs[start:start + len(span_tokens)]]
            if len(native) != len(span_tokens) or len(reference) != len(span_tokens):
                raise AssertionError((rid, len(native), len(reference), start))
            deltas = [abs(a-b) for a, b in zip(native, reference)]
            entry = {
                "rid": rid, "row": row["row"],
                "formal_prefix_tokens": len(formal_before),
                "row_token_ids": span_tokens, "positions": row["positions"],
                "native_input_logprobs": native,
                "teacher_forced_input_logprobs": reference,
                "absolute_deltas": deltas,
                "max_absolute_delta": max(deltas), "tolerance": 0.02,
                "pass": all(math.isfinite(d) and d <= 0.02 for d in deltas),
            }
            result["rows"].append(entry)
        for index in args.main_indices:
            sdk = json.loads((results_dir / f"rid{index}-{args.result_prefix}.json").read_text())
            if sdk.get("finish_reason") != "length" or not sdk.get("usage_consistent_with_response_token_ids"):
                raise AssertionError(f"invalid main-holder SDK result: {sdk}")
            result["main_holders"].append({"rid": sdk["rid"], "finish_reason": sdk["finish_reason"],
                                           "usage_consistent": sdk["usage_consistent_with_response_token_ids"]})
        result["pass"] = (
            len(result["rows"]) == capture["batch_size"]
            and all(row["pass"] for row in result["rows"])
            and len(result["main_holders"]) == len(args.main_indices)
        )
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0 if result["pass"] else 1
    finally:
        if runner is not None:
            runner.token_to_kv_pool_allocator = None
            runner.req_to_token_pool = None
            runner.model = None
            del runner
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
