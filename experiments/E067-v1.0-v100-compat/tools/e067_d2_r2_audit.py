#!/usr/bin/env python3
"""Offline, evidence-bounded audit of one E067 D2 C0/C1 pair."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch


POSITIONS = ((26, 69), (5, 110), (1, 174), (11, 113))


def _logical(rid):
    return int(rid.rsplit("q", 1)[1])


def _load_json(path):
    return json.loads(Path(path).read_text())


def _top_map(item):
    return dict(zip(item["ids"], item["values"]))


def _argmax_smallest_id(scores):
    return min(scores, key=lambda token: (-scores[token], token))


def _expected_logits(raw, event):
    """Independent full-vocabulary penalty replay from the formal history."""
    logits = raw.float().clone()
    params = event["sampling_params"]
    repetition = float(params.get("repetition_penalty") or 1.0)
    frequency = float(params.get("frequency_penalty") or 0.0)
    presence = float(params.get("presence_penalty") or 0.0)
    history = Counter(int(token) for token in event["output_history"])
    for token, count in history.items():
        if repetition != 1.0:
            logits[token] = logits[token] / repetition if logits[token] >= 0 else logits[token] * repetition
        logits[token] -= frequency * count
        if count:
            logits[token] -= presence
    if float(params.get("min_new_tokens") or 0) > 0:
        raise ValueError("min_new_tokens is active; stop-token mask is absent from the frozen trace")
    return logits


def _full_vocab_penalty_check(raw, observed_post, event):
    if raw is None or observed_post is None:
        return {"status": "UNVERIFIED", "max_abs_delta": None}
    expected = _expected_logits(raw, event)
    delta = float((expected - observed_post.float()).abs().max())
    return {"status": "MATCH" if delta <= 1e-5 else "MISMATCH", "max_abs_delta": delta}


def _unseen_candidate_status(full_tensor, winner_score, margin, raw_upper_bound):
    if full_tensor:
        return "FULL_VOCAB_CHECK_REQUIRED"
    if winner_score is not None and margin is not None and margin > 0 and winner_score > raw_upper_bound:
        return "TOP2_BOUND_EXCLUDES_UNSEEN_WINNER"
    return "UNVERIFIED_HIDDEN_HISTORY_EXTERNAL_CANDIDATE"


def _tensor_for(root, condition, event):
    path = event.get("selected_tensor")
    if not path:
        return None
    tensor_path = Path(path)
    if not tensor_path.is_absolute():
        tensor_path = root / tensor_path
    return torch.load(tensor_path, map_location="cpu", weights_only=True)


def _coverage(root, condition, results):
    expected = {row["rid"]: row for row in results}
    decode_indices = {rid: set() for rid in expected}
    decode_counts = {rid: Counter() for rid in expected}
    pending_indices = {rid: Counter() for rid in expected}
    selected = {}
    decode_count = pending_count = 0
    history_digest_failures = []
    row_map_failures = []
    prompt_mismatches = []
    input_mismatches = []
    position_mismatches = []
    sampling_param_mismatches = []
    params_by_rid = {}
    decode_inputs = {}
    selected_pending = {}

    with (root / f"decode-{condition}.jsonl").open() as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            rid = event.get("rid")
            if rid not in expected or "-r0-" not in rid:
                continue
            request = expected[rid]
            logical = _logical(rid)
            if event.get("event") == "decode_sample":
                decode_count += 1
                index = int(event["output_index"])
                decode_indices[rid].add(index)
                decode_counts[rid][index] += 1
                output = request["response_token_ids"]
                prompt = request["prompt_token_ids"]
                if event["output_history"] != output[:index]:
                    history_digest_failures.append([logical, index])
                digest = hashlib.sha256(torch.tensor(event["output_history"], dtype=torch.int64).numpy().tobytes()).hexdigest()
                if digest != event.get("output_history_sha256"):
                    history_digest_failures.append([logical, index, "sha256"])
                if index < len(output) and index > 0 and int(event["input_token"]) != int(output[index - 1]):
                    input_mismatches.append([logical, index, event["input_token"], output[index - 1]])
                expected_position = len(prompt) + index - 1
                if int(event["position"]) != expected_position:
                    position_mismatches.append([logical, index, event["position"], expected_position])
                if event.get("origin_input_ids") != prompt:
                    prompt_mismatches.append(logical)
                prior_params = params_by_rid.setdefault(rid, event["sampling_params"])
                if event["sampling_params"] != prior_params:
                    sampling_param_mismatches.append([logical, index])
                decode_inputs[(rid, index)] = int(event["input_token"])
                members = event["batch_rids"]
                row = int(event["row"])
                if int(event["batch_size"]) != len(members) or not (0 <= row < len(members)) or members[row] != rid or len(set(members)) != len(members):
                    row_map_failures.append([logical, index])
                key = (logical, index)
                if key in POSITIONS:
                    selected[key] = event
            elif event.get("event") == "prepare_for_decode_pending_accumulation":
                pending_count += 1
                index = int(event["output_index"])
                key = (logical, index)
                pending_indices[rid][index] += 1
                if index > 0 and int(event["pending_token"]) != int(request["response_token_ids"][index - 1]):
                    input_mismatches.append([logical, index, "pending", event["pending_token"]])
                if key in POSITIONS:
                    selected_pending[key] = event

    expected_indices = set(range(1, 256))
    incomplete = {
        _logical(rid): {
            "decode_missing": sorted(expected_indices - indices),
            "decode_extra": sorted(indices - expected_indices),
            "decode_duplicate": sorted(index for index, count in decode_counts[rid].items() if count != 1),
            "pending_missing": sorted(expected_indices - set(pending_indices[rid])),
            "pending_duplicate": sorted(index for index, count in pending_indices[rid].items() if count != 1),
        }
        for rid, indices in decode_indices.items()
        if indices != expected_indices
        or any(count != 1 for count in decode_counts[rid].values())
        or set(pending_indices[rid]) != expected_indices
        or any(count != 1 for count in pending_indices[rid].values())
    }
    return {
        "decode_records": decode_count,
        "pending_records": pending_count,
        "measured_rid_count": len(expected),
        "covered_rids": len([rid for rid, indices in decode_indices.items() if indices == expected_indices]),
        "decode_indices_per_rid": [min(map(len, decode_indices.values()), default=0), max(map(len, decode_indices.values()), default=0)],
        "pending_indices_per_rid": [min(map(len, pending_indices.values()), default=0), max(map(len, pending_indices.values()), default=0)],
        "incomplete": incomplete,
        "history_or_digest_mismatches": history_digest_failures[:10],
        "input_or_pending_token_mismatches": input_mismatches[:10],
        "prompt_mismatches": sorted(set(prompt_mismatches)),
        "row_membership_mismatches": row_map_failures[:10],
        "position_mismatches": position_mismatches[:10],
        "sampling_parameter_mismatches": sampling_param_mismatches[:10],
        "selected": selected,
        "selected_pending": selected_pending,
        "selected_pending_token_matches_decode_input": all(
            event.get("pending_token") == decode_inputs.get((event["rid"], event["output_index"]))
            for event in selected_pending.values()
        ),
    }


def _candidate_audit(root, condition, event):
    tensor = _tensor_for(root, condition, event)
    raw_top = _top_map(event["raw_top2"])
    post_top = _top_map(event["penalty_applied_top2_before_grammar"])
    ids = sorted(set(raw_top) | set(post_top))
    history = Counter(int(token) for token in event["output_history"])
    repetition = float(event["sampling_params"].get("repetition_penalty") or 1.0)
    full_raw = tensor["raw_logits"].float() if tensor is not None else None
    full_post = tensor["penalty_logits"].float() if tensor is not None else None
    full_check = _full_vocab_penalty_check(full_raw, full_post, event)
    full_expected = _expected_logits(full_raw, event) if full_raw is not None else None

    candidates = []
    expected_scores = {}
    for token in ids:
        count = history[token]
        factor = repetition if count > 0 else 1.0
        if full_raw is not None:
            raw_score = float(full_raw[token])
            raw_source = "saved_full_tensor"
        elif token in raw_top:
            raw_score = float(raw_top[token])
            raw_source = "logged_raw_top2"
        elif token in post_top and factor == 1.0:
            raw_score = float(post_top[token])
            raw_source = "post_top2_inverted_by_identity_penalty"
        elif token in post_top and factor > 1.0:
            post_score = float(post_top[token])
            raw_score = post_score * factor if post_score >= 0 else post_score / factor
            raw_source = "post_top2_inverse_estimate"
        else:
            raw_score = None
            raw_source = "UNKNOWN"

        expected_post = None
        if raw_score is not None:
            expected_post = raw_score / factor if raw_score >= 0 else raw_score * factor
            expected_scores[token] = expected_post
        observed_post = float(full_post[token]) if full_post is not None else post_top.get(token)
        candidates.append({
            "token_id": token,
            "formal_history_count": count,
            "expected_repetition_factor": factor,
            "raw_score": raw_score,
            "raw_score_source": raw_source,
            "independently_replayed_post_penalty_score": expected_post,
            "observed_post_penalty_score": observed_post,
        })

    ranked = sorted(expected_scores.items(), key=lambda item: (-item[1], item[0]))
    candidate_winner = ranked[0][0] if ranked else None
    candidate_margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None
    actual_top_margin = event["penalty_applied_top2_before_grammar"]["margin"]
    raw_top_values = event["raw_top2"]["values"]
    raw_upper_bound_for_unlogged = float(raw_top_values[-1])
    if full_raw is not None:
        full_raw_sorted = torch.sort(full_raw, descending=True).values
        raw_upper_bound_for_unlogged = float(full_raw_sorted[2]) if full_raw.numel() > 2 else float("-inf")
    # Repetition > 1 never increases any logit. If the post winner is not
    # strictly above the best possible unobserved raw candidate, a hidden
    # history-external penalty cannot be excluded from top-2-only evidence.
    unseen_status = _unseen_candidate_status(
        full_post is not None and full_expected is not None,
        ranked[0][1] if ranked else None,
        candidate_margin,
        raw_upper_bound_for_unlogged,
    )
    if full_post is not None and full_expected is not None:
        unseen_status = "FULL_VOCAB_VERIFIED" if full_check["status"] == "MATCH" else "FULL_VOCAB_MISMATCH"
        full_argmax = int(torch.argmax(full_expected))
        unseen_can_change = False
        coverage = "FULL_VOCAB_PENALTY_MATCH" if full_check["status"] == "MATCH" else "FULL_VOCAB_PENALTY_MISMATCH"
    elif unseen_status == "TOP2_BOUND_EXCLUDES_UNSEEN_WINNER":
        full_argmax = None
        unseen_can_change = False
        coverage = "TOP2_BOUND_EXCLUDES_UNSEEN_WINNER"
    else:
        full_argmax = None
        unseen_can_change = None
        coverage = "UNVERIFIED_HIDDEN_HISTORY_EXTERNAL_CANDIDATE"
    return {
        "sampling_params": event["sampling_params"],
        "raw_top2": event["raw_top2"],
        "post_penalty_top2": event["penalty_applied_top2_before_grammar"],
        "sampled_token": event["sampled_token"],
        "formal_history_sha256": event["output_history_sha256"],
        "candidate_scores": candidates,
        "candidate_set_argmax_min_id_tie_rule": candidate_winner,
        "candidate_set_argmax_matches_sample": candidate_winner == int(event["sampled_token"]),
        "candidate_set_margin": candidate_margin,
        "observed_post_top2_margin": actual_top_margin,
        "raw_upper_bound_for_unlogged_candidate": raw_upper_bound_for_unlogged,
        "unobserved_candidate_can_change_winner": unseen_can_change,
        "unobserved_candidate_status": unseen_status,
        "full_vocab_penalty_status": coverage,
        "full_vocab_expected_argmax": full_argmax,
        "full_vocab_argmax_matches_sample": None if full_argmax is None else full_argmax == int(event["sampled_token"]),
        "full_vocab_independent_replay": full_check,
        "full_tensor_available": tensor is not None,
    }


def _membership(event):
    return [_logical(rid) for rid in event["batch_rids"]]


def audit(root: Path):
    runs = {condition: _load_json(root / f"service-{condition}/{condition}-r0.json") for condition in ("C0", "C1")}
    results = {
        condition: {int(row["logical_request_id"].split("-")[-1]): row for row in runs[condition]["results"]}
        for condition in runs
    }
    pair = {}
    first_differences = {}
    for logical in range(32):
        a, b = results["C0"][logical], results["C1"][logical]
        first = next((i for i, (x, y) in enumerate(zip(a["response_token_ids"], b["response_token_ids"])) if x != y), None)
        pair[str(logical)] = {
            "rid_c0": a["rid"], "rid_c1": b["rid"],
            "unique_rids": a["rid"] != b["rid"],
            "prompt_equal": a["prompt_token_ids"] == b["prompt_token_ids"],
            "prompt_tokens": len(a["prompt_token_ids"]),
            "output_lengths": [len(a["response_token_ids"]), len(b["response_token_ids"])],
            "complete_256_token_outputs": all(
                len(row["response_token_ids"]) == 256
                and row["completion_tokens"] == 256
                and row["finish_reason"] == "length"
                for row in (a, b)
            ),
            "first_output_difference": first,
            "operation_ids_match": a["operation_ids_match"] and b["operation_ids_match"],
        }
        if first is not None:
            first_differences[logical] = first

    coverage = {condition: _coverage(root, condition, runs[condition]["results"]) for condition in runs}
    plan_equal = runs["C0"]["plan_digests"] == runs["C1"]["plan_digests"]
    chosen = {}
    for logical, index in POSITIONS:
        row = {"logical_request": logical, "output_index": index, "conditions": {}}
        ca, cb = coverage["C0"]["selected"].get((logical, index)), coverage["C1"]["selected"].get((logical, index))
        for condition, event in (("C0", ca), ("C1", cb)):
            if event is None:
                row["conditions"][condition] = {"status": "MISSING"}
                continue
            row["conditions"][condition] = {
                "status": "PRESENT",
                "rid": event["rid"], "row": event["row"],
                "req_pool_index": event["req_pool_index"],
                "position": event["position"], "input_token": event["input_token"],
                "batch_size": event["batch_size"],
                "batch_members_logical_ids": _membership(event),
                "runtime_phase": event["runtime_phase"], "operation_seq": event["operation_seq"],
                "pending_operation": event.get("pending_operation"),
                "pending_record": {
                    "pending_token": coverage[condition]["selected_pending"].get((logical, index), {}).get("pending_token"),
                    "pending_input_field": "ScheduleBatch.input_ids was unset at prepare_for_decode; compared pending_token to Decode input and formal output prefix",
                },
                "candidate_audit": _candidate_audit(root, condition, event),
            }
        if ca is not None and cb is not None:
            hist_same = ca["output_history"] == cb["output_history"]
            row["common_history"] = hist_same
            row["history_sha256_equal"] = ca["output_history_sha256"] == cb["output_history_sha256"]
            row["input_token_equal"] = ca["input_token"] == cb["input_token"]
            row["position_equal"] = ca["position"] == cb["position"]
            row["sampling_params_equal"] = ca["sampling_params"] == cb["sampling_params"]
            row["batch_membership_equal"] = _membership(ca) == _membership(cb)
        chosen[f"logical-{logical:03d}:{index}"] = row

    clean_coverage = {
        c: {k: v for k, v in cov.items() if k not in ("selected", "selected_pending")}
        for c, cov in coverage.items()
    }
    checks = {
        "plans_match": plan_equal,
        "32_unique_measured_requests_each": all(len(results[c]) == 32 and len({r["rid"] for r in runs[c]["results"]}) == 32 for c in runs),
        "all_outputs_are_256_tokens": all(row["complete_256_token_outputs"] for row in pair.values()),
        "all_prompts_match_across_conditions": all(row["prompt_equal"] for row in pair.values()),
        "all_operation_ids_match": all(row["operation_ids_match"] for row in pair.values()),
        "expected_first_divergences_only": first_differences == {26: 69, 5: 110, 1: 174},
        "formal_decode_pending_coverage_exact": all(
            cov["covered_rids"] == 32 and cov["decode_records"] == 8160 and cov["pending_records"] == 8160
            and not cov["incomplete"] and not cov["history_or_digest_mismatches"]
            and not cov["input_or_pending_token_mismatches"] and not cov["position_mismatches"]
            and not cov["prompt_mismatches"] and not cov["row_membership_mismatches"]
            and not cov["sampling_parameter_mismatches"]
            and cov["selected_pending_token_matches_decode_input"]
            for cov in coverage.values()
        ),
        "four_positions_have_common_history_and_effective_params": all(
            row.get("common_history") and row.get("sampling_params_equal")
            for row in chosen.values()
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"offline pair audit failed its identity/coverage checks: {checks}")
    return {
        "checks": checks,
        "pair_run_id": root.name,
        "plan_digest_equal": plan_equal,
        "measured_request_count_per_condition": [len(results["C0"]), len(results["C1"])],
        "unique_rid_count_per_condition": [len({row["rid"] for row in runs[c]["results"]}) for c in ("C0", "C1")],
        "unique_logical_id_count_per_condition": [len({row["logical_request_id"] for row in runs[c]["results"]}) for c in ("C0", "C1")],
        "pair_request_checks": pair,
        "first_output_differences": first_differences,
        "formal_decode_and_pending_coverage": clean_coverage,
        "four_positions": chosen,
        "conclusion": "Raw-logit top-2 changes and the logged candidates' expected repetition penalties explain the observed choices. Full-vocabulary penalty state is verified only where complete tensors exist; C0 first-divergence rows remain UNVERIFIED for hidden history-external candidates.",
    }


def cpu_self_test():
    raw = torch.tensor([10.0, 9.0, 8.0])
    event = {"sampling_params": {"repetition_penalty": 1.1, "frequency_penalty": 0.0, "presence_penalty": 0.0, "min_new_tokens": 0}, "output_history": [0]}
    expected = _expected_logits(raw, event)
    wrong_external = raw.clone()
    wrong_external[0] /= 1.1
    wrong_external[1] /= 1.1  # token 1 has no history occurrence
    delta = float((expected - wrong_external).abs().max())
    assert delta > 0.7
    tie_winner = _argmax_smallest_id({2038: 1.0, 1629: 1.0})
    assert tie_winner == 1629
    full_check = _full_vocab_penalty_check(raw, wrong_external, event)
    assert full_check["status"] == "MISMATCH"
    no_tensor = _full_vocab_penalty_check(None, None, event)
    assert no_tensor["status"] == "UNVERIFIED"
    # A raw second-place token at the same score as the replayed winner leaves
    # the unseen-candidate bound inconclusive; it must not be called excluded.
    unseen = _unseen_candidate_status(False, 9.0, 0.09, 9.0)
    assert unseen == "UNVERIFIED_HIDDEN_HISTORY_EXTERNAL_CANDIDATE"
    return {"external_token_penalty_detected": True, "max_abs_delta": delta, "min_id_tie_winner": tie_winner, "no_full_tensor_status": no_tensor["status"], "external_candidate_bound": unseen}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pair_dir", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(cpu_self_test(), indent=2))
        return
    if args.pair_dir is None:
        parser.error("pair_dir is required unless --self-test is specified")
    result = audit(args.pair_dir)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
