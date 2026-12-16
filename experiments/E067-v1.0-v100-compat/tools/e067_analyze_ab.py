#!/usr/bin/env python3
"""Derive the only accepted E067 A/B/C summary from raw responses and ledger."""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def _read_json(path):
    return json.loads(path.read_text())


def _read_ledger(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, int((len(values) - 1) * p + 0.5))]


def _validate_round(report, rows, condition, repeat):
    request_rows = report["results"]
    if len(request_rows) != 32:
        raise RuntimeError(f"{condition}/r{repeat}: expected 32 client rows, got {len(request_rows)}")
    expected = {
        (request["rid"], operation["operation_id"])
        for request in request_rows
        for operation in request["planned_operations"]
    }
    observed_responses = {
        (request["rid"], operation["operation_id"])
        for request in request_rows
        for operation in request["observed_operations"]
    }
    if condition == "A":
        if expected or observed_responses:
            raise RuntimeError(f"A/r{repeat}: pure Decode carried cognitive plans/results")
        return {"planned_operations": 0, "forwards": [], "latencies_ms": [], "events": []}
    if observed_responses != expected:
        raise RuntimeError(
            f"{condition}/r{repeat}: client operation coverage mismatch "
            f"expected={len(expected)} observed={len(observed_responses)}"
        )

    measured_rids = {request["rid"] for request in request_rows}
    ledger = [row for row in rows if row.get("rid") in measured_rids]
    pending = [
        row for row in ledger
        if row.get("decision") == "pending" and row.get("event") == "micro_extend"
    ]
    ledger_ids = [(row["rid"], row["operation_id"]) for row in pending]
    if len(ledger_ids) != len(set(ledger_ids)):
        raise RuntimeError(f"{condition}/r{repeat}: duplicate pending operation records")
    if set(ledger_ids) != expected:
        raise RuntimeError(
            f"{condition}/r{repeat}: server Forward coverage mismatch "
            f"expected={len(expected)} ledger={len(ledger_ids)}"
        )

    cleanup = [
        row for row in ledger
        if row.get("snapshot_stage") == "after_cleanup" and row.get("event") == "micro_extend"
    ]
    cleanup_ids = [(row["rid"], row["operation_id"]) for row in cleanup]
    if len(cleanup_ids) != len(set(cleanup_ids)) or set(cleanup_ids) != expected:
        raise RuntimeError(f"{condition}/r{repeat}: operation cleanup coverage mismatch")
    if any(row.get("transaction_owned") for row in cleanup):
        raise RuntimeError(f"{condition}/r{repeat}: transaction remains owned after cleanup")
    if any(row.get("decision") != "discard" for row in cleanup):
        raise RuntimeError(f"{condition}/r{repeat}: randomized Probe did not Discard")

    batches = collections.defaultdict(list)
    for row in pending:
        batch_id = row.get("forward_batch_id")
        if not batch_id:
            raise RuntimeError(f"{condition}/r{repeat}: missing unique Forward batch ID")
        batches[batch_id].append(row)
    forwards = []
    for batch_id, members in batches.items():
        first = members[0]
        actual_members = sorted((row["rid"], row["operation_id"]) for row in members)
        declared = sorted(
            (item["rid"], item["operation_id"])
            for item in first.get("forward_batch_members", [])
        )
        size = int(first.get("execution_batch_size", -1))
        if size != len(members) or actual_members != declared:
            raise RuntimeError(
                f"{condition}/r{repeat}: Forward {batch_id} member mismatch "
                f"size={size}, actual={len(members)}"
            )
        if any(
            row.get("forward_start_monotonic") != first.get("forward_start_monotonic")
            or row.get("forward_complete_monotonic") != first.get("forward_complete_monotonic")
            for row in members
        ):
            raise RuntimeError(f"{condition}/r{repeat}: inconsistent shared Forward timing")
        ready_waits = [
            max(0.0, (row["dispatch_monotonic"] - row["ready_monotonic"]) * 1000)
            for row in members
        ]
        latencies = [
            max(0.0, (row["cleanup_complete_monotonic"] - row["ready_monotonic"]) * 1000)
            for row in cleanup
            if (row["rid"], row["operation_id"]) in set(actual_members)
        ]
        forwards.append({
            "forward_batch_id": batch_id,
            "batch_size": size,
            "members": actual_members,
            "dispatch_reason": first.get("ready_dispatch_reason"),
            "decode_boundary": first.get("decode_boundary"),
            "wait_decode_steps": max(int(row.get("ready_wait_decode_steps", 0)) for row in members),
            "ready_to_dispatch_ms_mean": statistics.fmean(ready_waits),
            "forward_elapsed_ms": max(
                0.0,
                (first["forward_complete_monotonic"] - first["forward_start_monotonic"]) * 1000,
            ),
            "probe_ready_to_cleanup_ms": latencies,
        })

    reasons = collections.Counter(row["dispatch_reason"] for row in forwards)
    by_forward = collections.Counter(row["batch_size"] for row in forwards)
    by_operation = collections.Counter(
        row["batch_size"] for row in forwards for _ in range(row["batch_size"])
    )
    operation_latency = [
        latency
        for forward in forwards
        for latency in forward["probe_ready_to_cleanup_ms"]
    ]
    wait_steps = [row["wait_decode_steps"] for row in forwards for _ in range(row["batch_size"])]
    all_cleanup_decisions = collections.Counter(row["decision"] for row in cleanup)
    if len(pending) != sum(by_operation.values()):
        raise RuntimeError(f"{condition}/r{repeat}: operation count does not reconcile to forwards")

    return {
        "planned_operations": len(expected),
        "observed_successful_operations": len(pending),
        "forward_count": len(forwards),
        "batch_size_distribution_by_forward": dict(sorted(by_forward.items())),
        "batch_size_distribution_by_operation": dict(sorted(by_operation.items())),
        "operations_per_forward_mean": len(pending) / len(forwards) if forwards else 0,
        "full8_forward_rate": sum(n for size, n in by_forward.items() if size == 8) / len(forwards) if forwards else 0,
        "forced_16_step_forward_rate": sum(row["wait_decode_steps"] >= 16 for row in forwards) / len(forwards) if forwards else 0,
        "no_executable_decode_early_forward_rate": reasons.get("idle", 0) / len(forwards) if forwards else 0,
        "dispatch_reason_by_forward": dict(reasons),
        "wait_decode_steps": {
            "mean": statistics.fmean(wait_steps) if wait_steps else 0,
            "p50": _percentile(wait_steps, 0.5),
            "p95": _percentile(wait_steps, 0.95),
            "max": max(wait_steps, default=0),
        },
        "ready_to_cleanup_probe_ms": {
            "p50": _percentile(operation_latency, 0.5),
            "p95": _percentile(operation_latency, 0.95),
            "max": max(operation_latency, default=0),
        },
        "shared_forward_time_ms_once_per_forward": sum(row["forward_elapsed_ms"] for row in forwards),
        "cleanup_decisions": dict(all_cleanup_decisions),
        "forwards": forwards,
        "resource_snapshots": [
            row for row in rows
            if row.get("event") == "resource_peak"
            and report["client_start_monotonic"] <= row.get("sampled_monotonic", -1)
            <= report["client_end_monotonic"]
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("A", "B", "C", "C0", "C1"),
        default=("A", "B", "C"),
    )
    args = parser.parse_args()
    root = Path(args.run_dir)
    experiment = _read_json(root / "experiment-summary.json")
    if not experiment.get("valid") or not experiment.get("plan_digest_identity_verified"):
        raise RuntimeError("experiment driver did not validate the fixed plans")
    final = {"experiment_id": experiment["experiment_id"], "config": experiment["config"], "conditions": {}}
    for condition in args.conditions:
        if condition not in experiment["conditions"]:
            raise RuntimeError(f"missing {condition} condition from experiment summary")
        directory = root / f"service-{condition}"
        ledger_path = directory / "transactions.jsonl"
        ledger = _read_ledger(ledger_path) if ledger_path.exists() else []
        repeats = []
        for repeat in range(3):
            path = directory / f"{condition}-r{repeat}.json"
            report = _read_json(path)
            derived = _validate_round(report, ledger, condition, repeat)
            summary_row = experiment["conditions"][condition][repeat]
            derived.update({
                key: summary_row[key]
                for key in (
                    "seed", "effective_output_tps", "client_window_seconds",
                    "output_tokens", "operation_count", "request_elapsed_p50_seconds",
                    "request_elapsed_p95_seconds", "native_decode_telemetry",
                    "server_step_time_delta",
                )
            })
            repeats.append(derived)
        final["conditions"][condition] = {
            "median_effective_output_tps": statistics.median(
                row["effective_output_tps"] for row in repeats
            ),
            "median_request_elapsed_p50_seconds": statistics.median(
                row["request_elapsed_p50_seconds"] for row in repeats
            ),
            "repeats": repeats,
        }
    output = Path(args.output)
    output.write_text(json.dumps(final, indent=2))
    print(json.dumps({"output": str(output), "valid": True}, indent=2))


if __name__ == "__main__":
    main()
