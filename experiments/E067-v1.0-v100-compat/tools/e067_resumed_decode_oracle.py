#!/usr/bin/env python3
"""Compare resumed-Req Decode logits against teacher forcing using actual transaction records."""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/E068-e066-v1-migration/tools"))


def _records_for_operation(tx_path, rid, operation_id):
    grouped = {}
    for line in Path(tx_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("rid") != rid or not row.get("operation_id"):
            continue
        grouped.setdefault(row["operation_id"], []).append(row)
    if operation_id:
        if operation_id not in grouped:
            raise RuntimeError(
                f"transaction log has no {operation_id} for RID {rid}"
            )
        return operation_id, grouped[operation_id]
    if len(grouped) != 1:
        raise RuntimeError(
            f"RID {rid} has {len(grouped)} transaction operations; pass --operation-id"
        )
    operation_id, records = next(iter(grouped.items()))
    return operation_id, records


def _same_field(records, field, required_with):
    values = []
    for row in records:
        value = row.get(field)
        if value is not None:
            values.append(value)
    if not values:
        raise RuntimeError(f"transaction records for {required_with} lack {field}")
    first = values[0]
    if any(value != first for value in values[1:]):
        raise RuntimeError(f"inconsistent transaction field {field} for {required_with}")
    return first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True)
    parser.add_argument("--sdk-result", required=True)
    parser.add_argument("--tx", required=True)
    parser.add_argument("--operation-id", help="Transaction operation that must precede this Decode")
    parser.add_argument("--runner-port", type=int, default=29873)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from e068_teacher_forcing import load_runner, teacher_force

    capture = json.loads(Path(args.capture).read_text())
    sdk = json.loads(Path(args.sdk_result).read_text())
    logits = torch.load(capture["logits_file"], map_location="cpu", weights_only=True)
    history = [int(x) for x in capture["request_history_token_ids"]]
    if capture["rid"] != sdk["rid"]:
        raise RuntimeError(f"capture RID {capture['rid']} != SDK RID {sdk['rid']}")
    if not capture.get("is_decode"):
        raise RuntimeError("observer capture was not a normal Decode forward")
    if capture.get("runtime_phase_at_observer") != "DECODE":
        raise RuntimeError(
            f"observer phase {capture.get('runtime_phase_at_observer')} is not DECODE"
        )
    if int(capture.get("operation_seq_at_observer", 0)) < 1:
        raise RuntimeError("Decode capture preceded any completed transaction")
    if capture.get("pending_operation_at_observer") is not None:
        raise RuntimeError("Decode capture still has a pending transaction operation")
    if capture.get("forward_input_ids") != [capture["pending_token_id"]]:
        raise RuntimeError("Decode forward input does not equal captured pending token")
    if capture["pending_token_id"] != int(capture["output_ids"][-1]):
        raise RuntimeError("captured pending token does not match same Req's committed output_ids")
    if history[:-1] != [int(x) for x in capture["origin_input_ids"]] + [
        int(x) for x in capture["output_ids"][:-1]
    ]:
        raise RuntimeError("captured exact Decode history is not origin IDs plus committed output prefix")
    if len(capture["positions"]) != 1 or capture["positions"][0] != len(history) - 1:
        raise RuntimeError(
            f"decode position {capture['positions']} != expected {len(history)-1}"
        )
    if capture["seq_lens"] != [len(history)]:
        raise RuntimeError(
            f"Decode seq_lens {capture['seq_lens']} != exact history length {len(history)}"
        )
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise RuntimeError(f"expected a single Decode logit row, got {tuple(logits.shape)}")

    operation_id, records = _records_for_operation(
        args.tx, capture["rid"], args.operation_id
    )
    decisions = sorted({row.get("decision") for row in records if row.get("decision")})
    mode = _same_field(records, "mode", operation_id)
    forward_span = _same_field(records, "forward_span", operation_id)
    append_token_ids = _same_field(records, "append_token_ids", operation_id)
    if mode != "append":
        if "discard" not in decisions:
            raise RuntimeError(
                f"non-Append operation {operation_id} lacks Discard decision: {decisions}"
            )
        pre_records = [
            row for row in records if row.get("decision") in {"pending", "discard"}
        ]
        source = pre_records[0] if pre_records else records[0]
        operation_input = _same_field(
            [row for row in records if row.get("decision") in {"pending", "discard"}]
            or records,
            "input_token_ids",
            operation_id,
        )
        if history != [int(x) for x in operation_input]:
            raise RuntimeError(
                "resumed Decode history does not equal actual non-Append transaction input"
            )
        metadata = {
            "operation_id": operation_id,
            "mode": mode,
            "decisions": decisions,
            "forward_span": [int(x) for x in forward_span],
            "append_token_ids": [int(x) for x in append_token_ids],
            "input_token_ids_len": len(operation_input),
            "metadata_source_decision": source.get("decision"),
            "metadata_source_stage": source.get("snapshot_stage"),
        }
    else:
        if "commit" not in decisions:
            raise RuntimeError(
                f"Append operation {operation_id} lacks Commit decision: {decisions}"
            )
        commit_records = [
            row for row in records if row.get("decision") == "commit"
        ]
        commit_input = _same_field(commit_records, "input_token_ids", operation_id)
        pre_records = [
            row
            for row in records
            if row.get("decision") == "pending"
            or (
                row.get("decision") == "discard"
                and row.get("snapshot_stage") == "before_cleanup"
            )
        ]
        if not pre_records:
            raise RuntimeError(f"Append operation {operation_id} has no pre-decision record")
        pre_input = _same_field(pre_records, "input_token_ids", operation_id)
        append_ids = [int(x) for x in append_token_ids]
        expected_commit_prefix = [int(x) for x in pre_input] + append_ids
        if (
            len(commit_input) != len(expected_commit_prefix) + 1
            or [int(x) for x in commit_input[:-1]] != expected_commit_prefix
        ):
            raise RuntimeError(
                "Append Commit record input does not equal prior input + appended tokens + sampled token"
            )
        if history != [int(x) for x in commit_input]:
            raise RuntimeError(
                "resumed Decode history does not equal actual Append Commit input record"
            )
        metadata = {
            "operation_id": operation_id,
            "mode": mode,
            "decisions": decisions,
            "forward_span": [int(x) for x in forward_span],
            "append_token_ids": append_ids,
            "committed_input_len": len(commit_input),
            "pre_commit_input_len": len(pre_input),
            "metadata_source_decision": "commit",
            "metadata_source_stage": commit_records[0].get("snapshot_stage"),
        }

    runner = config = None
    try:
        runner, config = load_runner(args.runner_port)
        reference = teacher_force(
            runner,
            config,
            history,
            rid="e067-resumed-decode-reference",
            chunk_size=args.chunk_size,
        )
        pending = int(capture["pending_token_id"])
        native_logprobs = torch.log_softmax(logits[0].float(), dim=-1)
        reference_next_logprobs = reference.log_probs[0]
        scored_token = int(native_logprobs.argmax())
        native_lp = float(native_logprobs[scored_token])
        reference_lp = float(reference_next_logprobs[scored_token])
        delta = abs(native_lp - reference_lp)
        result = {
            "rid": capture["rid"],
            "same_request_commit_then_decode": True,
            "forward_observer": "ForwardObserver.after_forward",
            "forward_mode": capture["forward_mode"],
            "can_run_graph": capture["can_run_graph"],
            "runtime_phase_at_observer": capture.get("runtime_phase_at_observer"),
            "operation_seq_at_observer": capture.get("operation_seq_at_observer"),
            "transaction_metadata": metadata,
            "transaction_forward_span": metadata["forward_span"],
            "prompt_tokens": len(capture["origin_input_ids"]),
            "committed_output_tokens_at_observation": len(capture["output_ids"]),
            "exact_decode_history_tokens": len(history),
            "decode_input_pending_token_id": pending,
            "argmax_scored_next_token_id": scored_token,
            "decode_position": capture["positions"][0],
            "decode_seq_len": capture["seq_lens"][0],
            "native_raw_logits_shape": list(logits.shape),
            "teacher_forcing_chunk_size": args.chunk_size,
            "sampling_parameters": {
                "temperature": 0,
                "top_k": 1,
                "top_p": 1,
                "repetition_penalty": 1.0,
                "logit_bias": {},
                "grammar": None,
            },
            "native_decode_argmax_token_logprob": native_lp,
            "teacher_forcing_argmax_token_logprob": reference_lp,
            "absolute_logprob_delta": delta,
            "native_decode_argmax_token_id": scored_token,
            "teacher_forcing_argmax_token_id": int(reference_next_logprobs.argmax()),
            "argmax_matches": int(native_logprobs.argmax())
            == int(reference_next_logprobs.argmax()),
            "tolerance": 0.02,
            "pass": math.isfinite(delta) and delta <= 0.02,
            "capture_file": str(Path(args.capture).resolve()),
        }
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
