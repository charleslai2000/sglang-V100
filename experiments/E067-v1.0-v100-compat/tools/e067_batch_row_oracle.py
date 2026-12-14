#!/usr/bin/env python3
"""Match grouped Micro-Extend rows to actual transaction records and teacher forcing."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/E068-e066-v1-migration/tools"))


_METADATA_FIELDS = (
    "mode",
    "forward_span",
    "req_kv_committed_len",
    "input_token_ids",
    "append_token_ids",
    "candidate_token_ids",
    "score_positions",
    "span_input_logprobs",
)
_INVARIANT_FIELDS = (
    "mode",
    "forward_span",
    "append_token_ids",
    "candidate_token_ids",
    "score_positions",
    "span_input_logprobs",
)


def _dedupe_transactions(tx_path):
    operations = {}
    for line in Path(tx_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row.get("rid"), row.get("operation_id"))
        if not all(key):
            continue
        operations.setdefault(key, []).append(row)
    result = {}
    for key, records in operations.items():
        decisions = {row.get("decision") for row in records}
        shared_input_sources = [
            row for row in records if row.get("decision") == "pending"
        ]
        if not shared_input_sources:
            shared_input_sources = [
                row
                for row in records
                if row.get("decision") == "discard"
                and row.get("snapshot_stage") == "before_cleanup"
            ]
        if not shared_input_sources:
            raise RuntimeError(f"transaction {key} has no pre-decision metadata record")
        metadata = {}
        for field in _METADATA_FIELDS:
            values = [
                row[field]
                for row in shared_input_sources
                if row.get(field) is not None
            ]
            if not values:
                raise RuntimeError(f"transaction record for {key} is missing {field}")
            first = values[0]
            if any(value != first for value in values[1:]):
                raise RuntimeError(
                    f"inconsistent pre-decision transaction metadata {field} for {key}"
                )
            metadata[field] = first
        for field in _INVARIANT_FIELDS:
            for row in records:
                value = row.get(field)
                if value is not None and value != metadata[field]:
                    raise RuntimeError(
                        f"transaction metadata {field} changed for {key}: "
                        f"{value!r} != {metadata[field]!r}"
                    )
        metadata["decisions"] = sorted(d for d in decisions if d)
        metadata["metadata_source"] = {
            "decision": shared_input_sources[0].get("decision"),
            "snapshot_stage": shared_input_sources[0].get("snapshot_stage"),
        }
        mode = metadata["mode"]
        if mode == "append":
            if "commit" not in decisions:
                raise RuntimeError(f"Append transaction {key} has no Commit decision: {decisions}")
        elif "discard" not in decisions:
            raise RuntimeError(f"Score transaction {key} has no Discard decision: {decisions}")
        result[key] = metadata
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True)
    parser.add_argument("--tx", required=True)
    parser.add_argument("--sdk-results", nargs="+", required=True)
    parser.add_argument("--runner-port", type=int, default=29874)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--min-grouped-rows", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import torch
    from e068_teacher_forcing import load_runner, teacher_force

    operations = _dedupe_transactions(args.tx)
    sdk_by_rid = {}
    for path in args.sdk_results:
        sdk = json.loads(Path(path).read_text())
        if sdk["rid"] in sdk_by_rid:
            raise RuntimeError(f"duplicate SDK result RID: {sdk['rid']}")
        sdk_by_rid[sdk["rid"]] = sdk

    capture_lines = [
        json.loads(line)
        for line in Path(args.capture).read_text().splitlines()
        if line.strip()
    ]
    grouped_lines = [
        line for line in capture_lines if line.get("forward_kind") == "transaction"
    ]
    if not grouped_lines:
        raise RuntimeError("no transaction ForwardObserver capture records found")

    matched = []
    matched_keys = set()
    for line_index, capture in enumerate(grouped_lines):
        for row in capture.get("row_slices", []):
            rid = row["rid"]
            token_ids = [int(x) for x in row["token_ids"]]
            positions = [int(x) for x in row["positions"]]
            native = [float(x) for x in row["input_token_logprobs"]]
            candidates = []
            for key, metadata in operations.items():
                if key[0] != rid:
                    continue
                full = [
                    int(x)
                    for x in metadata["input_token_ids"] + metadata["append_token_ids"]
                ]
                start, stop = [int(x) for x in metadata["forward_span"]]
                if start != int(metadata["req_kv_committed_len"]):
                    raise RuntimeError(f"transaction {key} span start != committed length")
                if not (0 <= start < stop <= len(full)) or stop != len(full):
                    raise RuntimeError(
                        f"transaction {key} forward_span {[start, stop]} is not "
                        f"the suffix of candidate length {len(full)}"
                    )
                if full[start:stop] == token_ids and list(range(start, stop)) == positions:
                    candidates.append(key)
            if len(candidates) != 1:
                raise RuntimeError(
                    f"captured row in forward {line_index} for {rid} matched "
                    f"{len(candidates)} transaction records: {candidates}"
                )
            key = candidates[0]
            if key in matched_keys:
                raise RuntimeError(f"operation {key} matched more than one captured row")
            matched_keys.add(key)
            metadata = operations[key]
            full = [
                int(x)
                for x in metadata["input_token_ids"] + metadata["append_token_ids"]
            ]
            start, stop = [int(x) for x in metadata["forward_span"]]
            recorded_span_logprobs = [
                float(x) for x in metadata["span_input_logprobs"]
            ]
            if len(recorded_span_logprobs) != len(native):
                raise RuntimeError(
                    f"transaction {key} recorded span_input_logprobs length mismatch"
                )
            transaction_vs_native = [
                abs(a - b) for a, b in zip(recorded_span_logprobs, native)
            ]
            if any(
                not math.isfinite(delta) or delta > 1e-6
                for delta in transaction_vs_native
            ):
                raise RuntimeError(
                    f"capture row for {key} does not equal its transaction record logprobs: "
                    f"{transaction_vs_native}"
                )
            matched.append({
                "capture_line": line_index,
                "batch_size": capture.get("batch_size"),
                "row": row["row"],
                "operation_key": [key[0], key[1]],
                "mode": metadata["mode"],
                "decisions": metadata["decisions"],
                "forward_span": [start, stop],
                "full_sequence": full,
                "row_token_ids": token_ids,
                "positions": positions,
                "native_input_logprobs": native,
                "transaction_span_input_logprobs": recorded_span_logprobs,
                "transaction_vs_native_max_delta": max(transaction_vs_native),
                "sdk_rid": rid,
            })

    runner = config = None
    oracle_cache = {}
    try:
        runner, config = load_runner(args.runner_port)
        result = {
            "capture": str(Path(args.capture).resolve()),
            "transaction_evidence": str(Path(args.tx).resolve()),
            "transaction_capture_forward_count": len(grouped_lines),
            "rows": [],
            "errors": [],
        }
        for entry in matched:
            rid = entry["sdk_rid"]
            if rid not in sdk_by_rid:
                raise RuntimeError(f"missing SDK result for RID {rid}")
            sdk = sdk_by_rid[rid]
            operation_id = entry["operation_key"][1]
            sdk_ops = {
                op.get("operation_id"): op
                for op in (sdk.get("cognitive_operation_results") or [])
            }
            if operation_id not in sdk_ops:
                raise RuntimeError(f"SDK result {rid} has no operation {operation_id}")
            full = tuple(entry["full_sequence"])
            if full not in oracle_cache:
                oracle_cache[full] = teacher_force(
                    runner,
                    config,
                    list(full),
                    rid=f"e067-row-oracle-{len(oracle_cache)}",
                    chunk_size=args.chunk_size,
                )
            oracle = oracle_cache[full]
            start, stop = entry["forward_span"]
            if oracle.causal_logprobs.numel() < stop:
                raise RuntimeError(
                    f"teacher forcing returned {oracle.causal_logprobs.numel()} logprobs "
                    f"for sequence {len(full)}, need {stop}"
                )
            reference = [
                float(x) for x in oracle.causal_logprobs[start:stop].tolist()
            ]
            native = entry["native_input_logprobs"]
            deltas = [abs(a - b) for a, b in zip(native, reference)]
            span_pass = all(
                math.isfinite(d) and d <= args.tolerance for d in deltas
            )

            sdk_op = sdk_ops[operation_id]
            metadata = operations[tuple(entry["operation_key"])]
            sdk_scores = sdk_op.get("result")
            oracle_scores = None
            score_deltas = []
            score_pass = True
            candidate_ids = [int(x) for x in metadata["candidate_token_ids"]]
            score_positions = [int(x) for x in metadata["score_positions"]]
            if entry["mode"] == "append":
                score_pass = sdk_scores is None
            elif candidate_ids:
                oracle_next = oracle.log_probs[0]
                oracle_scores = [
                    float(oracle_next[int(token)].item())
                    for token in candidate_ids
                ]
                if not isinstance(sdk_scores, list) or len(sdk_scores) != len(oracle_scores):
                    score_pass = False
                else:
                    score_deltas = [
                        abs(float(a) - float(b))
                        for a, b in zip(sdk_scores, oracle_scores)
                    ]
                    score_pass = all(
                        math.isfinite(d) and d <= args.tolerance
                        for d in score_deltas
                    )
            elif score_positions:
                oracle_scores = [
                    float(oracle.causal_logprobs[position - 1].item())
                    for position in score_positions
                ]
                if not isinstance(sdk_scores, list) or len(sdk_scores) != len(oracle_scores):
                    score_pass = False
                else:
                    score_deltas = [
                        abs(float(a) - float(b))
                        for a, b in zip(sdk_scores, oracle_scores)
                    ]
                    score_pass = all(
                        math.isfinite(d) and d <= args.tolerance
                        for d in score_deltas
                    )
            else:
                score_pass = False
                result["errors"].append(
                    f"operation {entry['operation_key']} has neither candidates nor positions"
                )

            row_pass = bool(span_pass and score_pass)
            result["rows"].append({
                "rid": rid,
                "operation_id": operation_id,
                "mode": entry["mode"],
                "decisions": entry["decisions"],
                "batch_size": entry["batch_size"],
                "row": entry["row"],
                "forward_span": entry["forward_span"],
                "formal_prefix_tokens": start,
                "row_token_ids": entry["row_token_ids"],
                "positions": entry["positions"],
                "native_input_logprobs": native,
                "transaction_span_input_logprobs": entry[
                    "transaction_span_input_logprobs"
                ],
                "transaction_vs_native_max_delta": entry[
                    "transaction_vs_native_max_delta"
                ],
                "teacher_forced_input_logprobs": reference,
                "absolute_deltas": deltas,
                "max_absolute_delta": max(deltas) if deltas else None,
                "span_pass": span_pass,
                "sdk_scores": sdk_scores,
                "oracle_scores": oracle_scores,
                "score_absolute_deltas": score_deltas,
                "score_pass": score_pass,
                "tolerance": args.tolerance,
                "pass": row_pass,
            })
            if not row_pass:
                result["errors"].append(
                    f"row oracle failed for {entry['operation_key']}"
                )
        matched_ops = {tuple(row["operation_key"]) for row in matched}
        result["matched_round_trip_count"] = len(matched)
        result["matched_unique_operation_count"] = len(matched_ops)
        result["captured_rids"] = sorted({entry["sdk_rid"] for entry in matched})
        result["pass"] = bool(
            len(matched) >= args.min_grouped_rows
            and len(result["captured_rids"]) >= 2
            and all(row["pass"] for row in result["rows"])
            and not result["errors"]
        )
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(json.dumps({
            "pass": result["pass"],
            "transaction_capture_forward_count": result["transaction_capture_forward_count"],
            "matched_round_trip_count": result["matched_round_trip_count"],
            "matched_unique_operation_count": result["matched_unique_operation_count"],
            "captured_rids": result["captured_rids"],
            "max_row_delta": max(
                (row["max_absolute_delta"] or 0.0 for row in result["rows"]),
                default=None,
            ),
            "max_score_delta": max(
                (max(row["score_absolute_deltas"], default=0.0)
                 for row in result["rows"]),
                default=None,
            ),
            "errors": result["errors"],
        }, indent=2))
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
