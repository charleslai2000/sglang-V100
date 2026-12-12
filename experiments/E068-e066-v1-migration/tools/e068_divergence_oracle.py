#!/usr/bin/env python3
"""Classify the first greedy divergence of the cognitive run against its controls.

Controls, all on the same committed token history and never after a divergence:

* the same incremental history without the Probe step (full-stream identity),
* a native decode with the request's actual sampling parameters (aligned),
* a native decode with the misaligned reference parameters, which is what the
  earlier span oracle used.

Teacher forcing of the exact run token sequence then gives the full-vocabulary
distribution at the divergence position, both raw (model probabilities) and
under the request's sampling policy (repetition penalty applied to every token
already in the request's output history).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("SGLANG_ENABLE_LOGPROB_CHUNK", "1")
os.environ.setdefault("SGLANG_LOGPROB_CHUNK_SIZE", "256")

import torch

from e068_teacher_forcing import load_runner, teacher_force

SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "max_new_tokens",
    "min_new_tokens",
    "ignore_eos",
    "sampling_seed",
    "logit_bias",
)


def load_capture(path, rid):
    rows = [
        json.loads(line)
        for line in open(path, encoding="utf-8")
        if line.strip() and json.loads(line).get("rid") == rid
    ]
    if not rows:
        raise RuntimeError(f"{path}: no score-input rows for {rid!r}")
    return rows


def sampling_of(rows):
    wanted = rows[0].get("sampling_params") or {}
    return {name: wanted.get(name) for name in SAMPLING_KEYS}


def command_len(rows):
    """Committed length after the last Append in the capture."""
    spans = [
        (int(row["forward_span"][0]), int(row["forward_span"][1]))
        for row in rows
        if row.get("mode") == "append"
    ]
    if not spans:
        return None
    return max(stop for _start, stop in spans)


def policy_logprobs(raw_logits, seen_tokens, repetition_penalty):
    """The sampler's distribution: the repetition penalty is applied to the logits
    of every token already in the request's output history."""
    logits = raw_logits.clone()
    penalty_value = None if repetition_penalty is None else float(repetition_penalty)
    if penalty_value is not None and penalty_value != 1.0:
        seen = sorted({int(t) for t in seen_tokens})
        if seen:
            penalty = torch.ones_like(logits)
            penalty[:, torch.tensor(seen, dtype=torch.long)] = penalty_value
            logits = torch.where(logits < 0, logits * penalty, logits / penalty)
    return torch.log_softmax(logits, dim=-1)


def distribution(log_probs, tokens, position, top_k=8):
    row = log_probs[0]
    token = int(tokens[position])
    top = torch.topk(row, top_k)
    entry = {
        "position": position,
        "token_at_position": token,
        "token_logprob": float(row[token].item()),
        "token_rank": int((row > row[token]).sum().item()) + 1,
        "topk": [
            {"token_id": int(t), "logprob": float(v)}
            for v, t in zip(top.values.tolist(), top.indices.tolist())
        ],
        "argmax_token": int(top.indices[0].item()),
        "argmax_logprob": float(top.values[0].item()),
    }
    entry["gap_to_argmax"] = entry["argmax_logprob"] - entry["token_logprob"]
    return entry


def first_mismatch(left, right):
    agree = 0
    for a, b in zip(left, right):
        if a != b:
            break
        agree += 1
    if agree == min(len(left), len(right)):
        return None
    return agree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-result", required=True, help="full cognitive run (A)")
    parser.add_argument("--capture-a", required=True)
    parser.add_argument("--compare-result", help="cognitive run without the Probe (B)")
    parser.add_argument("--capture-b")
    parser.add_argument("--native-result", help="native decode with the aligned sampling params")
    parser.add_argument("--native-misaligned-result", help="native decode with the reference parameters")
    parser.add_argument("--commit-len", type=int)
    parser.add_argument("--offset", type=int)
    parser.add_argument("--chunk-sizes", default="256,2048")
    parser.add_argument("--output", required=True)
    parser.add_argument("--master-port", type=int, default=29864)
    args = parser.parse_args()

    run_a = json.load(open(args.sdk_result))
    rows_a = load_capture(args.capture_a, run_a["rid"])
    ids_a = [int(t) for t in run_a["response_token_ids"]]
    origin = [int(t) for t in rows_a[0]["origin_input_ids"]]
    prompt_ids = [int(t) for t in (run_a.get("prompt_token_ids") or [])]
    if prompt_ids and prompt_ids != origin:
        raise RuntimeError("captured origin IDs differ from the SDK prompt IDs")
    tokens_a = origin + ids_a
    sampling = sampling_of(rows_a)
    commit = args.commit_len or command_len(rows_a)
    if commit is None:
        raise RuntimeError("no Append commit length in the capture; pass --commit-len")
    segment_a = ids_a[commit - len(origin) :]
    report = {
        "rid_a": run_a["rid"],
        "origin_len": len(origin),
        "commit_len": commit,
        "sampling_params": sampling,
        "streams": {
            "a_segment": segment_a,
            "a_ids": ids_a,
        },
        "controls": {},
        "errors": [],
        "analysis_complete": False,
    }

    offset = args.offset
    if args.compare_result:
        run_b = json.load(open(args.compare_result))
        rows_b = load_capture(args.capture_b, run_b["rid"])
        ids_b = [int(t) for t in run_b["response_token_ids"]]
        if [int(t) for t in rows_b[0]["origin_input_ids"]] != origin:
            raise RuntimeError("control run uses a different prompt")
        sampling_b = sampling_of(rows_b)
        if sampling_b != sampling:
            raise RuntimeError(
                f"sampling parameters differ between cognitive runs: {sampling} vs {sampling_b}"
            )
        report["streams"]["b_ids"] = ids_b
        report["streams"]["b_identical"] = ids_a == ids_b
        report["streams"]["b_first_mismatch"] = first_mismatch(ids_a, ids_b)
        report["rid_b"] = run_b["rid"]

    for name, path in (
        ("native_aligned", args.native_result),
        ("native_misaligned", args.native_misaligned_result),
    ):
        if not path:
            continue
        native = json.load(open(path))
        native_ids = [int(t) for t in native["output_ids"]]
        mismatch = first_mismatch(segment_a, native_ids)
        report["streams"][f"{name}_ids"] = native_ids
        report["streams"][f"{name}_agree_prefix"] = (
            len(segment_a) if mismatch is None else mismatch
        )
        report["streams"][f"{name}_first_mismatch"] = mismatch
        if name == "native_misaligned" and mismatch is not None and offset is None:
            offset = mismatch
    if offset is None:
        offset = args.offset
    if offset is None:
        raise RuntimeError("no divergence offset given and every control agrees")

    absolute = commit + offset
    if not 0 < absolute < len(tokens_a):
        raise RuntimeError(f"divergence position {absolute} outside the sequence")

    runner, config = load_runner(args.master_port)
    chunk_sizes = [int(x) for x in args.chunk_sizes.split(",") if x.strip()]
    positions = [("divergence", absolute)]
    if absolute - 1 > 0:
        positions.insert(0, ("previous", absolute - 1))
    for label, position in positions:
        entry = {"absolute_position": position, "offset": position - commit}
        for chunk_size in chunk_sizes:
            forced = teacher_force(
                runner,
                config,
                tokens_a[:position],
                f"oracle-{label}-{chunk_size}",
                chunk_size,
            )
            entry[f"raw_chunk_{chunk_size}"] = distribution(
                forced.log_probs, tokens_a, position
            )
            policy = policy_logprobs(
                forced.raw_logits,
                ids_a[: position - len(origin)],
                sampling.get("repetition_penalty"),
            )
            policy_entry = distribution(policy, tokens_a, position)
            policy_entry["policy_argmax_matches_run"] = (
                policy_entry["argmax_token"] == int(tokens_a[position])
            )
            entry[f"policy_chunk_{chunk_size}"] = policy_entry
        report["controls"][label] = entry

    divergence = report["controls"]["divergence"]
    primary_chunk = chunk_sizes[0]
    raw = divergence[f"raw_chunk_{primary_chunk}"]
    policy = divergence[f"policy_chunk_{primary_chunk}"]
    aligned = report["streams"].get("native_aligned_first_mismatch")
    misaligned = report["streams"].get("native_misaligned_first_mismatch")
    report["classification"] = {
        "run_token_id": int(tokens_a[absolute]),
        "raw_argmax_token": raw["argmax_token"],
        "raw_run_token_rank": raw["token_rank"],
        "raw_run_token_gap_to_argmax": raw["gap_to_argmax"],
        "policy_argmax_token": policy["argmax_token"],
        "policy_run_token_rank": policy["token_rank"],
        "policy_run_token_gap_to_argmax": policy["gap_to_argmax"],
        "policy_argmax_matches_run": policy["policy_argmax_matches_run"],
        "probe_exonerated": report["streams"].get("b_identical"),
        "aligned_native_agrees_full_segment": aligned is None,
        "misaligned_native_mismatch_offset": misaligned,
        "misaligned_offset_equals_divergence": misaligned == offset,
        "chunk_sensitivity": {
            size: {
                "argmax_token": divergence[f"raw_chunk_{size}"]["argmax_token"],
                "run_token_logprob": divergence[f"raw_chunk_{size}"]["token_logprob"],
            }
            for size in chunk_sizes
        },
    }
    report["analysis_complete"] = all(
        key in report["streams"]
        for key in ("b_identical", "native_aligned_first_mismatch")
    ) and bool(report["controls"])
    json.dump(report, open(args.output, "w"), indent=2)
    summary = {
        key: report["classification"][key]
        for key in (
            "run_token_id",
            "raw_argmax_token",
            "raw_run_token_rank",
            "policy_argmax_token",
            "policy_argmax_matches_run",
            "probe_exonerated",
            "aligned_native_agrees_full_segment",
            "misaligned_offset_equals_divergence",
        )
    }
    print(json.dumps(summary, indent=1))
    return 0 if report["analysis_complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
