#!/usr/bin/env python3
"""E068 score oracle: compare the SDK's returned Probe/CandidateScore/SequenceScore
conditional logprobs with the same-request teacher-forced reference.

Structural completeness is mandatory: every operation in the plan must appear in
the capture and in the SDK response, every requested candidate/target must have
an oracle value, and a missing scoring position fails the run.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("SGLANG_ENABLE_LOGPROB_CHUNK", "1")
os.environ.setdefault("SGLANG_LOGPROB_CHUNK_SIZE", "256")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from e068_teacher_forcing import load_runner, teacher_force

SCORE_TOL = 2e-2  # the E068 span-oracle tolerance, reused unchanged
SCORING_MODES = ("transient_probe", "sequence_score")


def validate_operation(operation_id, plan, captured, sdk_item):
    step = next((x for x in plan if x.get("operation_id") == operation_id), None)
    row = captured.get(operation_id)
    if step is None or row is None or sdk_item is None:
        raise RuntimeError(
            f"{operation_id}: missing from plan/capture/SDK response"
        )
    formal = [int(x) for x in row["formal_token_ids"]]
    origin = [int(x) for x in row["origin_input_ids"]]
    output_before = [int(x) for x in row["output_ids"]]
    if formal != origin + output_before:
        raise RuntimeError(f"{operation_id}: formal IDs are not origin+outputs")
    cursor = [int(x) for x in row["tx_cursor_token_ids"]]
    if cursor != formal[-len(cursor) :]:
        raise RuntimeError(f"{operation_id}: cursor is not the formal suffix")
    operation_ids = [int(x) for x in row["operation_token_ids"]]
    supplied = formal + operation_ids
    start, stop = (int(x) for x in row["forward_span"])
    forward_ids = [int(x) for x in row["forward_token_ids"]]
    if not 0 <= start < stop <= len(supplied):
        raise RuntimeError(f"{operation_id}: invalid span {start}:{stop}")
    if forward_ids != supplied[start:stop]:
        raise RuntimeError(
            f"{operation_id}: forward IDs {forward_ids} != supplied span {supplied[start:stop]}"
        )
    candidates = [int(x) for x in row["candidate_token_ids"]]
    if candidates != [int(x) for x in step.get("candidate_token_ids", ())]:
        raise RuntimeError(f"{operation_id}: candidate IDs differ from the plan")
    targets = [int(x) for x in row["score_positions"]]
    if targets != [int(x) for x in sdk_item.get("score_positions", ())]:
        raise RuntimeError(f"{operation_id}: captured targets != SDK targets")
    return {
        "step": step,
        "row": row,
        "sdk": sdk_item,
        "supplied": supplied,
        "candidates": candidates,
        "targets": targets,
        "start": start,
        "stop": stop,
        "formal": formal,
        "operation_ids": operation_ids,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-result", required=True)
    parser.add_argument("--score-inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-sizes", default="256,2048")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--master-port", type=int, default=29863)
    args = parser.parse_args()

    sdk = json.load(open(args.sdk_result))
    plan = sdk.get("runtime_test_plan") or []
    sdk_ops = {}
    for item in sdk.get("cognitive_operation_results") or []:
        operation_id = item.get("operation_id")
        if not operation_id or operation_id in sdk_ops:
            raise RuntimeError(f"missing or duplicate SDK operation ID: {operation_id!r}")
        sdk_ops[operation_id] = item
    all_rows = [
        json.loads(line)
        for line in open(args.score_inputs, encoding="utf-8")
        if line.strip()
    ]
    if not all_rows:
        raise RuntimeError("no scheduler score-input records were captured")
    # A capture file may hold several requests (one per run); compare only the
    # SDK response's own request.
    captured_rows = [row for row in all_rows if row.get("rid") == sdk.get("rid")]
    if not captured_rows:
        raise RuntimeError(
            f"no scheduler score-input records for RID {sdk.get('rid')!r}"
        )
    captured = {}
    for row in captured_rows:
        operation_id = row.get("operation_id")
        if not operation_id or operation_id in captured:
            raise RuntimeError(f"missing or duplicate captured operation ID: {operation_id!r}")
        captured[operation_id] = row
    sampling = {row["rid"]: row.get("sampling_params") for row in captured_rows}

    chunk_sizes = [int(x) for x in args.chunk_sizes.split(",") if x.strip()]
    if not chunk_sizes:
        raise RuntimeError("no reference chunk size given")
    runner, config = load_runner(args.master_port)
    report = {
        "rid": sdk["rid"],
        "chunk_sizes": chunk_sizes,
        "score_tolerance": SCORE_TOL,
        "sampling_params": sampling.get(sdk["rid"]),
        "operations": {},
        "errors": [],
        "max_abs_error": {},
    }
    # Every scoring operation the plan asked for must be compared; a plan step
    # that produced no result is a failure, never a partial pass.
    scoring_ops = [
        str(step.get("operation_id"))
        for step in plan
        if step.get("mode") in SCORING_MODES
    ]
    if not scoring_ops:
        raise RuntimeError("the plan contains no scoring operation")
    extra_captured = sorted(
        set(captured) - set(str(step.get("operation_id")) for step in plan)
    )
    if extra_captured:
        raise RuntimeError(f"captured operations outside the plan: {extra_captured}")
    extra_sdk = sorted(set(sdk_ops) - set(str(step.get("operation_id")) for step in plan))
    if extra_sdk:
        raise RuntimeError(f"SDK operations outside the plan: {extra_sdk}")
    ok = True
    for operation_id in scoring_ops:
        try:
            validated = validate_operation(operation_id, plan, captured, sdk_ops.get(operation_id))
        except RuntimeError as exc:
            report["errors"].append({"operation_id": operation_id, "error": str(exc)})
            ok = False
            continue
        supplied = validated["supplied"]
        candidates = validated["candidates"]
        targets = validated["targets"]
        references = [
            teacher_force(
                runner, config, supplied, f"oracle-{operation_id}-{size}", size
            )
            for size in chunk_sizes
        ]
        log_probs = references[0].log_probs
        causal = references[0].causal_logprobs
        entry = {
            "mode": validated["row"]["mode"],
            "supplied_len": len(supplied),
            "span": [validated["start"], validated["stop"]],
            "candidate_token_ids": candidates,
            "score_positions": targets,
        }
        if candidates:
            entry["oracle_scores"] = [
                float(log_probs[0, token_id].item()) for token_id in candidates
            ]
            top = torch.topk(log_probs[0], args.top_k)
            entry["oracle_topk"] = [
                {"token_id": int(t), "logprob": float(v)}
                for v, t in zip(top.values.tolist(), top.indices.tolist())
            ]
        else:
            if not targets:
                report["errors"].append(
                    {"operation_id": operation_id, "error": "no scoring target requested"}
                )
                ok = False
                continue
            if any(position <= 0 or position >= len(supplied) for position in targets):
                report["errors"].append(
                    {"operation_id": operation_id, "error": f"target outside supplied inputs: {targets}"}
                )
                ok = False
                continue
            entry["target_token_ids"] = [supplied[p] for p in targets]
            entry["oracle_scores"] = [
                float(causal[position - 1].item()) for position in targets
            ]
        entry["oracle_scores_by_chunk"] = {}
        for size, reference in zip(chunk_sizes, references):
            if candidates:
                entry["oracle_scores_by_chunk"][str(size)] = [
                    float(reference.log_probs[0, token_id].item())
                    for token_id in candidates
                ]
            else:
                entry["oracle_scores_by_chunk"][str(size)] = [
                    float(reference.causal_logprobs[position - 1].item())
                    for position in targets
                ]
        if len(references) > 1:
            # Same reference computation, different recompute chunking: this is
            # the numeric-path spread the comparison must be read against.
            spread = []
            for other in references[1:]:
                if candidates:
                    other_values = [
                        float(other.log_probs[0, token_id].item())
                        for token_id in candidates
                    ]
                else:
                    other_values = [
                        float(other.causal_logprobs[position - 1].item())
                        for position in targets
                    ]
                spread.extend(
                    abs(a - b)
                    for a, b in zip(entry["oracle_scores"], other_values)
                )
            entry["reference_spread"] = max(spread)
            entry["reference_chunk_sizes"] = chunk_sizes
        sdk_values = validated["sdk"].get("result")
        if not isinstance(sdk_values, list) or len(sdk_values) != len(entry["oracle_scores"]):
            report["errors"].append(
                {
                    "operation_id": operation_id,
                    "error": f"SDK score count {None if sdk_values is None else len(sdk_values)} "
                    f"!= oracle count {len(entry['oracle_scores'])}",
                }
            )
            ok = False
            continue
        if any(not isinstance(v, (int, float)) for v in sdk_values):
            report["errors"].append(
                {"operation_id": operation_id, "error": "SDK returned a non-numeric score"}
            )
            ok = False
            continue
        deltas = [
            abs(float(sdk_value) - float(oracle))
            for sdk_value, oracle in zip(sdk_values, entry["oracle_scores"])
        ]
        entry["sdk_scores"] = [float(v) for v in sdk_values]
        entry["abs_delta"] = deltas
        entry["max_abs_delta"] = max(deltas)
        entry["mean_abs_delta"] = sum(deltas) / len(deltas)
        entry["pass"] = entry["max_abs_delta"] <= SCORE_TOL
        report["max_abs_error"][operation_id] = entry["max_abs_delta"]
        if not entry["pass"]:
            ok = False
        report["operations"][operation_id] = entry
    report["verdict"] = "PASS" if ok and not report["errors"] else "FAIL"
    json.dump(report, open(args.output, "w"), indent=2)
    for operation_id, entry in report["operations"].items():
        print(
            f"{operation_id:20s} max|d|={entry['max_abs_delta']:.6g} "
            f"mean|d|={entry['mean_abs_delta']:.6g} pass={entry['pass']}"
        )
    for error in report["errors"]:
        print("ERROR", error)
    print(report["verdict"])
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
