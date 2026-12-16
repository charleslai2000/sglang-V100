#!/usr/bin/env python3
"""Compare first common-history Decode divergences from one E067-D2 pair."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch


def _events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def _state_map(event):
    return {row["name"]: row for row in event["penalizers_before_sample"]["prepared"]}


def _apply_state(raw, event):
    logits = raw.float().clone()
    states = _state_map(event)
    for name, attr in (
        ("BatchedRepetitionPenalizer", "cumulated_repetition_penalties"),
        ("BatchedFrequencyPenalizer", "cumulated_frequency_penalties"),
        ("BatchedPresencePenalizer", "cumulated_presence_penalties"),
    ):
        state = states.get(name)
        if state is None:
            continue
        values = state[attr]
        ids = torch.tensor(values["token_ids"], dtype=torch.long)
        penalties = torch.tensor(values["values"], dtype=torch.float32)
        if name == "BatchedRepetitionPenalizer":
            factors = torch.ones_like(logits)
            if ids.numel():
                factors[ids] = penalties
            logits = torch.where(logits < 0, logits * factors, logits / factors)
        elif ids.numel():
            logits[ids] -= penalties
    min_new = float(event["sampling_params"].get("min_new_tokens") or 0)
    if min_new > 0:
        raise ValueError("min_new_tokens is active but stop-token mask was not captured")
    return logits


def _top2(logits):
    values, ids = torch.topk(logits, 2)
    return {"ids": ids.tolist(), "values": values.tolist(), "margin": float(values[0] - values[1])}


def _expected_state(event):
    history = event["output_history"]
    counts = Counter(history)
    params = event["sampling_params"]
    rep = float(params.get("repetition_penalty") or 1.0)
    freq = float(params.get("frequency_penalty") or 0.0)
    presence = float(params.get("presence_penalty") or 0.0)
    expected = {}
    if rep != 1.0:
        expected["BatchedRepetitionPenalizer"] = {
            str(token): rep for token in sorted(counts)
        }
    if freq != 0.0:
        expected["BatchedFrequencyPenalizer"] = {
            str(token): count * freq for token, count in sorted(counts.items())
        }
    if presence != 0.0:
        expected["BatchedPresencePenalizer"] = {
            str(token): presence for token in sorted(counts)
        }
    return expected


def _apply_independent_reference(raw, event):
    field_names = {
        "BatchedRepetitionPenalizer": "cumulated_repetition_penalties",
        "BatchedFrequencyPenalizer": "cumulated_frequency_penalties",
        "BatchedPresencePenalizer": "cumulated_presence_penalties",
    }
    states = []
    for name, values in _expected_state(event).items():
        tokens = sorted(int(token) for token in values)
        states.append({
            "name": name,
            field_names[name]: {
                "token_ids": tokens,
                "values": [values[str(token)] for token in tokens],
            },
        })
    return _apply_state(raw, {
        "sampling_params": event["sampling_params"],
        "penalizers_before_sample": {"prepared": states},
    })


def _state_matches_reference(event):
    observed = _state_map(event)
    expected = _expected_state(event)
    mismatches = {}
    for name, values in expected.items():
        row = observed.get(name)
        if row is None:
            mismatches[name] = "not prepared"
            continue
        actual = row.get({
            "BatchedRepetitionPenalizer": "cumulated_repetition_penalties",
            "BatchedFrequencyPenalizer": "cumulated_frequency_penalties",
            "BatchedPresencePenalizer": "cumulated_presence_penalties",
        }[name], {})
        actual_map = dict(zip((str(x) for x in actual.get("token_ids", [])), actual.get("values", [])))
        expected_f32 = {key: torch.tensor(value, dtype=torch.float32).item() for key, value in values.items()}
        if actual_map != expected_f32:
            mismatches[name] = {"expected": expected_f32, "actual": actual_map}
    unexpected = sorted(set(observed) - set(expected))
    if unexpected:
        # An inactive/default penalizer may be prepared as part of another row's
        # batch. Its neutral state is harmless but must be reported explicitly.
        mismatches["unexpected_prepared"] = unexpected
    return not mismatches, mismatches


def analyze(root: Path):
    c0_rows = [row for row in _events(root / "decode-C0.jsonl") if row.get("event") == "decode_sample"]
    c1_rows = [row for row in _events(root / "decode-C1.jsonl") if row.get("event") == "decode_sample"]
    c0_measured = [row for row in c0_rows if "-r0-" in row["rid"]]
    c1_measured = [row for row in c1_rows if "-r0-" in row["rid"]]
    c0_by_key = {(int(row["rid"].rsplit("q", 1)[1]), row["output_index"]): row for row in c0_measured}
    c1_first = [row for row in c1_measured if row.get("first_divergence")]
    result = []
    for current in c1_first:
        logical = int(current["rid"].rsplit("q", 1)[1])
        key = (logical, current["output_index"])
        previous = c0_by_key.get(key)
        if previous is None:
            continue
        same_history = current["output_history"] == previous["output_history"]
        same_position = current["position"] == previous["position"]
        same_input = current["input_token"] == previous["input_token"]
        if not (same_history and same_position and same_input):
            result.append({
                "logical_request": logical, "output_index": current["output_index"],
                "common_history": False, "position_match": same_position,
                "input_match": same_input, "classification": "NOT_COMPARABLE",
            })
            continue
        tensor_file = current.get("selected_tensor")
        if not tensor_file or not Path(tensor_file).is_file():
            raise RuntimeError(f"missing selected logits tensor for {current['rid']} output {current['output_index']}")
        tensors = torch.load(tensor_file, map_location="cpu", weights_only=True)
        raw = tensors["raw_logits"].float()
        expected_c0_ok, expected_c0_diff = _state_matches_reference(previous)
        expected_c1_ok, expected_c1_diff = _state_matches_reference(current)
        applied_c0 = _apply_state(raw, previous)
        applied_c1 = _apply_state(raw, current)
        applied_ref = _apply_independent_reference(raw, current)
        observed_actual = tensors["penalty_logits"].float()
        delta = (observed_actual - applied_ref).abs()
        c0_top1 = previous["raw_top2"]["ids"][0]
        c1_top1 = current["raw_top2"]["ids"][0]
        expected_argmax = int(torch.argmax(applied_ref))
        sample_matches_argmax = expected_argmax == int(current["sampled_token"])
        penalty_equal = torch.equal(applied_c0, applied_c1)
        params_equal = current["sampling_params"] == previous["sampling_params"]
        if not expected_c0_ok or not expected_c1_ok:
            classification = "PENALTY_STATE_MISMATCH"
        elif float(delta.max()) > 1e-5:
            classification = "PENALTY_APPLICATION_MISMATCH"
        elif params_equal and penalty_equal and sample_matches_argmax and (
            c0_top1 != c1_top1 or previous["raw_top2"] != current["raw_top2"]
        ):
            classification = "PRE_SAMPLING_MODEL_LOGITS_DIVERGED"
        elif params_equal and penalty_equal and sample_matches_argmax:
            classification = "PRE_SAMPLING_MODEL_PATH_OR_OTHER_LOGIT_TRANSFORM"
        else:
            classification = "SAMPLING_PATH_REQUIRES_FURTHER_DISCRIMINATION"
        result.append({
            "logical_request": logical,
            "rid_c0": previous["rid"], "rid_c1": current["rid"],
            "output_index": current["output_index"],
            "common_history": True, "history_sha256_c0": previous["output_history_sha256"],
            "history_sha256_c1": current["output_history_sha256"],
            "position": current["position"], "input_token": current["input_token"],
            "c0_sampled_token": previous["sampled_token"],
            "c1_sampled_token": current["sampled_token"],
            "c0_raw_top2": previous["raw_top2"], "c1_raw_top2": current["raw_top2"],
            "c0_penalty_top2": previous["penalty_applied_top2_before_grammar"],
            "c1_penalty_top2": current["penalty_applied_top2_before_grammar"],
            "c0_state_matches_independent_reference": expected_c0_ok,
            "c0_state_differences": expected_c0_diff,
            "c1_state_matches_independent_reference": expected_c1_ok,
            "c1_state_differences": expected_c1_diff,
            "actual_penalty_logits_max_abs_delta_from_independent": float(delta.max()),
            "same_c1_raw_argmax_after_c0_state": int(torch.argmax(applied_c0)),
            "same_c1_raw_argmax_after_c1_state": int(torch.argmax(applied_c1)),
            "same_c1_raw_argmax_after_independent_state": expected_argmax,
            "c1_sample_matches_independent_argmax": sample_matches_argmax,
            "sampling_params_equal": params_equal,
            "classification": classification,
        })
    target_checkpoints = []
    for index in (112, 113, 114):
        current = next((row for row in c1_measured if int(row["rid"].rsplit("q", 1)[1]) == 11 and row["output_index"] == index), None)
        previous = c0_by_key.get((11, index))
        if current is None or previous is None:
            continue
        if current["output_history"] != previous["output_history"]:
            target_checkpoints.append({"output_index": index, "common_history": False})
            continue
        tensor_file = current.get("selected_tensor")
        if not tensor_file or not Path(tensor_file).is_file():
            target_checkpoints.append({"output_index": index, "common_history": True, "tensor_captured": False})
            continue
        tensors = torch.load(tensor_file, map_location="cpu", weights_only=True)
        raw = tensors["raw_logits"].float()
        state_ok_c0, _ = _state_matches_reference(previous)
        state_ok_c1, _ = _state_matches_reference(current)
        ref = _apply_independent_reference(raw, current)
        actual = tensors["penalty_logits"].float()
        target_checkpoints.append({
            "output_index": index, "common_history": True, "tensor_captured": True,
            "history_sha256": current["output_history_sha256"],
            "c0_sampled_token": previous["sampled_token"],
            "c1_sampled_token": current["sampled_token"],
            "c0_raw_top2": previous["raw_top2"], "c1_raw_top2": current["raw_top2"],
            "c0_penalty_top2": previous["penalty_applied_top2_before_grammar"],
            "c1_penalty_top2": current["penalty_applied_top2_before_grammar"],
            "c0_state_matches_independent_reference": state_ok_c0,
            "c1_state_matches_independent_reference": state_ok_c1,
            "independent_reference_top2_on_c1_raw_logits": _top2(ref),
            "actual_c1_penalty_logits_max_abs_delta": float((actual - ref).abs().max()),
            "same_history_argmax": int(torch.argmax(ref)),
        })
    return {
        "first_divergence_count": len(c1_first), "comparable_count": len(result),
        "first_divergences": result, "logical_011_checkpoints": target_checkpoints,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pair_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.pair_dir)
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
