#!/usr/bin/env python3
"""Independent autoregressive LFM3 reference for captured E067 transactions."""
import argparse
import json
import math
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True)
    parser.add_argument("--tx", required=True)
    parser.add_argument("--sdk-results", nargs="+", required=True)
    parser.add_argument("--model", default="/var/tmp/lfm3")
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    sdk_by_rid = {}
    for path in args.sdk_results:
        sdk = json.loads(Path(path).read_text())
        if sdk["rid"] in sdk_by_rid:
            raise RuntimeError(f"duplicate SDK RID {sdk['rid']}")
        sdk_by_rid[sdk["rid"]] = sdk
    tx_by_key = {}
    for tx in read_jsonl(args.tx):
        key = (tx.get("rid"), tx.get("operation_id"))
        if tx.get("decision") == "pending" and all(key):
            tx_by_key[key] = tx
    captured = {}
    capture_forwards = []
    for forward in read_jsonl(args.capture):
        if forward.get("forward_kind") != "transaction":
            continue
        capture_forwards.append(forward)
        for row in forward.get("row_slices", []):
            captured.setdefault(row["rid"], []).append((forward, row))

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.float16,
        attn_implementation="eager",
    ).eval().cuda()
    rows = []
    errors = []
    for key, tx in sorted(tx_by_key.items()):
        rid, operation_id = key
        if rid not in captured or rid not in sdk_by_rid:
            errors.append(f"missing capture or SDK row for {key}")
            continue
        sdk = sdk_by_rid[rid]
        plan = {op["operation_id"]: op for op in sdk["runtime_test_plan"]}
        sdk_ops = {op["operation_id"]: op for op in sdk["cognitive_operation_results"]}
        if operation_id not in plan or operation_id not in sdk_ops:
            errors.append(f"missing SDK operation/plan for {key}")
            continue
        after = int(plan[operation_id]["after_output_tokens"])
        planned_inputs = [int(x) for x in plan[operation_id]["token_ids"]]
        planned_candidates = [
            int(x) for x in (plan[operation_id].get("candidate_token_ids") or [])
        ]
        planned_score_positions = [
            int(x) for x in (plan[operation_id].get("score_positions") or [])
        ]
        if [int(x) for x in tx["append_token_ids"]] != planned_inputs:
            raise RuntimeError(f"transaction input identity mismatch for {key}")
        if [int(x) for x in tx["candidate_token_ids"]] != planned_candidates:
            raise RuntimeError(f"transaction candidate identity mismatch for {key}")
        prompt = [int(x) for x in sdk["prompt_token_ids"]]
        output = [int(x) for x in sdk["response_token_ids"]]
        formal_prefix = prompt + output[: max(after - 1, 0)]
        full = [int(x) for x in tx["input_token_ids"] + tx["append_token_ids"]]
        start, stop = [int(x) for x in tx["forward_span"]]
        row_tokens = [int(x) for x in full[start:stop]]
        row_matches = [
            (forward, row)
            for forward, row in captured[rid]
            if [int(x) for x in row.get("token_ids", [])] == row_tokens
            and [int(x) for x in row.get("positions", [])] == list(range(start, stop))
        ]
        if len(row_matches) != 1:
            raise RuntimeError(f"capture row match count {len(row_matches)} for {key}")
        forward, captured_row = row_matches[0]
        if full[:start] != formal_prefix:
            raise RuntimeError(
                f"formal prefix identity mismatch for {key}: captured prefix length {start}, "
                f"SDK replay prefix length {len(formal_prefix)}"
            )
        if full[start:stop] != row_tokens or stop != len(full):
            raise RuntimeError(f"transaction row identity mismatch for {key}")
        if start != len(formal_prefix) or after < 1:
            raise RuntimeError(f"invalid online Decode boundary for {key}")

        with torch.inference_mode():
            out = model(
                input_ids=torch.tensor([prompt], dtype=torch.long, device="cuda"),
                use_cache=True,
            )
            cache = out.past_key_values
            logits = out.logits[0, -1].float()
            # The first after-1 generated tokens have been consumed by normal
            # Decode steps; the final generated token remains pending and is
            # consumed as the first token of the native transaction Forward.
            for token in output[: max(after - 1, 0)]:
                out = model(
                    input_ids=torch.tensor([[token]], dtype=torch.long, device="cuda"),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache, logits = out.past_key_values, out.logits[0, -1].float()

            span_lps = []
            for index, token in enumerate(row_tokens):
                out = model(
                    input_ids=torch.tensor([[token]], dtype=torch.long, device="cuda"),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache, logits = out.past_key_values, out.logits[0, -1].float()
                target = full[start + index + 1] if start + index + 1 < len(full) else 0
                span_lps.append(float(torch.log_softmax(logits, dim=-1)[target].item()))
            next_lps = torch.log_softmax(logits, dim=-1)

        native = [float(x) for x in captured_row["input_token_logprobs"]]
        if len(native) != len(span_lps):
            raise RuntimeError(f"native span length mismatch for {key}")
        span_deltas = [abs(a - b) for a, b in zip(native, span_lps)]
        candidates = [int(x) for x in tx["candidate_token_ids"]]
        sdk_scores = sdk_ops[operation_id].get("result")
        oracle_scores = [float(next_lps[token].item()) for token in candidates]
        score_deltas = (
            [abs(float(a) - b) for a, b in zip(sdk_scores, oracle_scores)]
            if candidates and isinstance(sdk_scores, list) and len(sdk_scores) == len(oracle_scores)
            else []
        )
        score_positions = [
            int(x) for x in (sdk_ops[operation_id].get("score_positions") or [])
        ]
        if planned_score_positions:
            if len(score_positions) != len(planned_score_positions):
                errors.append(f"SDK SequenceScore position count mismatch for {key}")
            score_rows = [position - start - 1 for position in score_positions]
            if any(row < 0 or row >= len(span_lps) for row in score_rows):
                errors.append(f"SequenceScore position outside transaction span for {key}")
                score_rows = []
            sequence_sdk_scores = (
                [float(x) for x in sdk_scores]
                if isinstance(sdk_scores, list)
                else []
            )
            sequence_hf_scores = [span_lps[row] for row in score_rows]
            sequence_native_scores = [native[row] for row in score_rows]
            sequence_hf_deltas = [
                abs(a - b)
                for a, b in zip(sequence_sdk_scores, sequence_hf_scores)
            ]
            sequence_native_deltas = [
                abs(a - b)
                for a, b in zip(sequence_sdk_scores, sequence_native_scores)
            ]
            sequence_score_pass = (
                len(sequence_sdk_scores) == len(score_rows)
                and all(
                    math.isfinite(delta) and delta <= args.tolerance
                    for delta in sequence_hf_deltas
                )
            )
        else:
            score_rows = []
            sequence_sdk_scores = []
            sequence_hf_scores = []
            sequence_native_scores = []
            sequence_hf_deltas = []
            sequence_native_deltas = []
            sequence_score_pass = None
        score_pass = (
            len(score_deltas) == len(candidates)
            and all(math.isfinite(d) and d <= args.tolerance for d in score_deltas)
            if candidates
            else sequence_score_pass
            if planned_score_positions
            else None
        )
        span_pass = all(math.isfinite(d) and d <= args.tolerance for d in span_deltas)
        operation_pass = span_pass and (score_pass is not False)
        rows.append({
            "rid": rid,
            "operation_id": operation_id,
            "mode": tx["mode"],
            "decode_boundary": after,
            "plan_identity_verified": True,
            "forward_capture_monotonic": forward.get("captured_at_monotonic"),
            "batch_size": forward.get("batch_size"),
            "prefix_identity_verified": True,
            "row_token_ids": row_tokens,
            "native_span_logprobs": native,
            "hf_stream_span_logprobs": span_lps,
            "span_absolute_deltas": span_deltas,
            "max_span_delta": max(span_deltas, default=0.0),
            "span_pass": span_pass,
            "candidate_token_ids": candidates,
            "sdk_candidate_logprobs": sdk_scores,
            "hf_stream_candidate_logprobs": oracle_scores,
            "candidate_absolute_deltas": score_deltas,
            "max_candidate_delta": max(score_deltas, default=0.0),
            "candidate_pass": score_pass if candidates else None,
            "sequence_score_positions": score_positions,
            "sequence_score_rows": score_rows,
            "sdk_sequence_logprobs": sequence_sdk_scores,
            "hf_stream_sequence_logprobs": sequence_hf_scores,
            "captured_batch_sequence_logprobs": sequence_native_scores,
            "sequence_hf_absolute_deltas": sequence_hf_deltas,
            "sequence_native_absolute_deltas": sequence_native_deltas,
            "sequence_score_pass": sequence_score_pass,
            "operation_pass": operation_pass,
            "pass": span_pass and (score_pass is not False),
        })

    result = {
        "pass": bool(rows) and not errors and all(row["pass"] for row in rows),
        "capture": str(Path(args.capture).resolve()),
        "transaction_evidence": str(Path(args.tx).resolve()),
        "capture_forward_count": len(capture_forwards),
        "matched_operation_count": len(rows),
        "probe_count": sum(row["mode"] == "transient_probe" for row in rows),
        "candidate_score_count": sum(bool(row["candidate_token_ids"]) for row in rows),
        "sequence_score_count": sum(bool(row["sequence_score_positions"]) for row in rows),
        "append_count": sum(row["mode"] == "append" for row in rows),
        "model": str(Path(args.model).resolve()),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": "float16",
        "attention_implementation": "eager",
        "tolerance": args.tolerance,
        "rows": rows,
        "errors": errors,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "pass": result["pass"],
        "matched_operation_count": len(rows),
        "span_fail_count": sum(not row["span_pass"] for row in rows),
        "candidate_fail_count": sum(
            row["candidate_pass"] is False for row in rows
        ),
        "sequence_score_fail_count": sum(
            row["sequence_score_pass"] is False for row in rows
        ),
        "max_span_delta": max((row["max_span_delta"] for row in rows), default=None),
        "max_candidate_delta": max((row["max_candidate_delta"] for row in rows), default=None),
        "errors": errors,
    }, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
