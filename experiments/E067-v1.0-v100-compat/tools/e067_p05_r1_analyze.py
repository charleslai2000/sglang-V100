#!/usr/bin/env python3
"""Offline reconciliation for the fixed E067-P05-R1 sustained run."""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path


def _read_json(path: Path):
    return json.loads(path.read_text())


def _percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, math.floor((len(values) - 1) * q + 0.5))]


def _metric_series(path: Path, name: str):
    values = {}
    for line in path.read_text().splitlines():
        if not line.startswith(name + "{"):
            continue
        labels, value = line.rsplit("}", 1)
        values[labels + "}"] = float(value.strip())
    return values


def _metric_delta(service: Path, name: str):
    before = _metric_series(service / "metrics-before.prom", name)
    after = _metric_series(service / "metrics-after.prom", name)
    keys = before.keys() | after.keys()
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in keys}


def _label_value(series: str, label: str):
    match = re.search(rf'(?:\{{|,){re.escape(label)}="([^"]*)"', series)
    return match.group(1) if match else None


def _summary(values):
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def _union_seconds(intervals):
    intervals = sorted((a, b) for a, b in intervals if b >= a)
    if not intervals:
        return 0.0
    total = 0.0
    start, end = intervals[0]
    for left, right in intervals[1:]:
        if left <= end:
            end = max(end, right)
        else:
            total += end - start
            start, end = left, right
    return total + end - start


def _transaction_summary(service: Path, request_rows):
    rids = {row["rid"] for row in request_rows}
    path = service / "transaction-measured.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_op = collections.defaultdict(list)
    for event in events:
        by_op[event["operation_id"]].append(event)

    if len(by_op) != 795:
        raise RuntimeError(f"expected 795 measured operations, found {len(by_op)}")
    cleanup_rows = []
    ready_to_cleanup = []
    waits = []
    decisions = collections.Counter()
    for operation_id, rows in by_op.items():
        stages = {row["snapshot_stage"]: row for row in rows}
        if set(stages) != {"decision", "before_cleanup", "after_cleanup"}:
            raise RuntimeError(f"incomplete transaction snapshots for {operation_id}")
        final = stages["after_cleanup"]
        if final.get("cleanup_complete_monotonic") is None or final.get("transaction_owned"):
            raise RuntimeError(f"reservation not released for {operation_id}")
        cleanup_rows.append(final)
        ready_to_cleanup.append(
            final["cleanup_complete_monotonic"] - final["ready_monotonic"]
        )
        waits.append(final["dispatch_monotonic"] - final["ready_monotonic"])
        decisions[stages["decision"]["ready_dispatch_reason"]] += 1

    per_forward = {}
    for event in events:
        batch_id = event.get("forward_batch_id")
        if not batch_id:
            continue
        row = per_forward.setdefault(batch_id, {
            "members": event["forward_batch_members"],
            "dispatch": event["dispatch_monotonic"],
            "forward_start": event["forward_start_monotonic"],
            "forward_complete": event["forward_complete_monotonic"],
            "decision_last": event["decision_monotonic"],
            "cleanup_last": event.get("cleanup_complete_monotonic"),
        })
        row["dispatch"] = min(row["dispatch"], event["dispatch_monotonic"])
        row["forward_start"] = min(row["forward_start"], event["forward_start_monotonic"])
        row["forward_complete"] = max(row["forward_complete"], event["forward_complete_monotonic"])
        if event.get("snapshot_stage") == "decision":
            row["decision_last"] = max(row["decision_last"], event["decision_monotonic"])
        if event.get("cleanup_complete_monotonic") is not None:
            row["cleanup_last"] = max(row["cleanup_last"] or 0, event["cleanup_complete_monotonic"])

    stage_rows = [json.loads(line) for line in (service / "micro-extend-stages.jsonl").read_text().splitlines()]
    measured_stage_rows = [
        row for row in stage_rows if any(member.get("rid") in rids for member in row.get("members", []))
    ]
    stage_ids = [row["forward_batch_id"] for row in measured_stage_rows]
    if len(stage_ids) != len(set(stage_ids)):
        raise RuntimeError("duplicate stage timing for a transaction Forward")
    if set(stage_ids) != set(per_forward):
        raise RuntimeError("transaction Forward ledger and stage timing IDs do not match")

    batch_sizes = collections.Counter(row["batch_size"] for row in measured_stage_rows)
    stage_totals_ms = collections.defaultdict(float)
    for row in measured_stage_rows:
        for name, value in row["stages_ms"].items():
            if isinstance(value, (int, float)):
                stage_totals_ms[name] += value

    phase_intervals = collections.defaultdict(list)
    for row in per_forward.values():
        start, complete = row["forward_start"], row["forward_complete"]
        phase_intervals["dispatch_to_forward_start"].append((row["dispatch"], start))
        phase_intervals["forward_start_to_complete"].append((start, complete))
        phase_intervals["forward_complete_to_last_decision"].append((complete, row["decision_last"]))
        if row["cleanup_last"] is not None:
            phase_intervals["last_decision_to_reservation_release_marker"].append(
                (row["decision_last"], row["cleanup_last"])
            )

    return {
        "operation_count": len(by_op),
        "transaction_forward_count": len(per_forward),
        "forward_batch_size_distribution": dict(sorted(batch_sizes.items())),
        "dispatch_reason_per_operation": dict(decisions),
        "ready_to_dispatch_seconds_per_operation": _summary(waits),
        "ready_to_reservation_release_marker_seconds_per_operation": _summary(ready_to_cleanup),
        "unique_forward_stage_wall_seconds": {
            name: value / 1000 for name, value in sorted(stage_totals_ms.items())
        },
        "unique_forward_phase_interval_union_seconds": {
            name: _union_seconds(intervals)
            for name, intervals in sorted(phase_intervals.items())
        },
        "reservation_release_marker_semantics": (
            "after_cleanup is recorded after TemporaryKVReservation.release; it precedes "
            "sampling-state release, MicroExtendTransaction.discard, pending-map removal, "
            "and _resume/merge_batch, which have no independent timestamps"
        ),
    }


def analyze(root: Path):
    manifest = _read_json(root / "experiment.json")
    conditions = {}
    reference_plan = None
    for group in (1, 2):
        for label in ("A32", "B0", "B1"):
            service = root / f"group-{group}" / f"service-{label}"
            report = _read_json(service / f"{label}-sustained.json")
            requests = report["results"]
            rids = {row["rid"] for row in requests}
            if len(requests) != 96 or len(rids) != 96:
                raise RuntimeError(f"{group}/{label}: expected 96 unique requests")
            if report["output_tokens"] != 24576 or any(row["completion_tokens"] != 256 for row in requests):
                raise RuntimeError(f"{group}/{label}: output token contract mismatch")
            plan_key = sorted(
                (row["logical_request_id"], row["seed"], row["plan_digest"])
                for row in report["plans"]
            )
            if reference_plan is None:
                reference_plan = plan_key
            elif plan_key != reference_plan:
                raise RuntimeError(f"{group}/{label}: fixed workload differs from other conditions")
            op_count = sum(len(row["observed_operations"]) for row in requests)
            if op_count != (0 if label == "A32" else 795):
                raise RuntimeError(f"{group}/{label}: observed operation count mismatch {op_count}")

            graph_stats = _read_json(service / "decode-graph-aggregate.json")
            graph_delta = _metric_delta(service, "sglang:cuda_graph_passes_total")
            decode = collections.Counter()
            prefill = collections.Counter()
            for series, value in graph_delta.items():
                if value <= 0:
                    continue
                mode = _label_value(series, "mode")
                if mode in {"decode_cuda_graph", "decode_none"}:
                    decode[mode] += int(round(value))
                elif mode in {"prefill_cuda_graph", "prefill_none"}:
                    prefill[mode] += int(round(value))
            arm_prefill_mode = None
            if not report.get("metrics_baseline_after_graph_arm", False):
                # Older manifests took the counter snapshot before the explicit
                # two-token graph-arm request: remove its one prefill and decode.
                arm_prefill_mode = next((mode for mode in prefill if prefill[mode]), None)
                if not decode.get("decode_cuda_graph") or not arm_prefill_mode:
                    raise RuntimeError(f"{group}/{label}: graph-arm counters are missing")
                decode["decode_cuda_graph"] -= 1
                prefill[arm_prefill_mode] -= 1
                if decode["decode_cuda_graph"] < 0 or prefill[arm_prefill_mode] < 0:
                    raise RuntimeError(f"{group}/{label}: cannot remove graph-arm pass")
            total_decode = sum(decode.values())
            expected_decode_rows = 96 * (256 - 1)
            if total_decode <= 0:
                raise RuntimeError(f"{group}/{label}: missing ordinary Decode metrics")
            if graph_stats["fallbacks"].get("above_capture_max", 0) > decode.get("decode_none", 0):
                raise RuntimeError(f"{group}/{label}: captured fallback count exceeds native metric")
            captured = graph_stats["forwards"]
            if captured > total_decode:
                raise RuntimeError(f"{group}/{label}: aggregate exceeds reconciled Decode count")

            metric_stages = _metric_delta(service, "sglang:scheduler_stage_seconds_total")
            scheduler_stage_delta = collections.Counter()
            for series, value in metric_stages.items():
                category = _label_value(series, "category")
                if category and value > 0:
                    scheduler_stage_delta[category] += value
            graph_replays = decode.get("decode_cuda_graph", 0)
            eager_fallbacks = decode.get("decode_none", 0)
            conditions[f"group-{group}-{label}"] = {
                "requests": 96,
                "output_tokens": 24576,
                "ordinary_decode_rows_contract": expected_decode_rows,
                "client_workers": report["client_workers"],
                "client_queue_initial": report["client_queue_jobs_initial"],
                "wall_seconds": report["client_window_seconds"],
                "effective_output_tps": report["effective_output_tps"],
                "request_latency_seconds": {
                    "p50": report["job_elapsed_p50_seconds"],
                    "p95": report["job_elapsed_p95_seconds"],
                    "max": max(row["elapsed_seconds"] for row in requests),
                },
                "operations": op_count,
                "graph_capture_max": report["decode_graph_max_bs"],
                "capture_buckets": report["decode_graph_capture_buckets"],
                "graph_replay_forwards": graph_replays,
                "eager_decode_forwards": eager_fallbacks,
                "ordinary_decode_forwards": total_decode,
                "graph_replay_rate": graph_replays / total_decode,
                "ordinary_decode_average_live_batch": expected_decode_rows / total_decode,
                "aggregate_prefix": {
                    "forwards": captured,
                    "rows": graph_stats["rows"],
                    "batch_sizes": graph_stats["batch_sizes"],
                    "replay_buckets": graph_stats["replay_buckets"],
                    "fallbacks": graph_stats["fallbacks"],
                    "missing_forwards_vs_metrics": total_decode - captured,
                    "missing_live_rows_vs_contract": expected_decode_rows - graph_stats["rows"],
                    "note": "periodic ModelRunner snapshots omit the final interval; Prometheus counters reconcile pass totals, but the omitted per-size histogram is unknown",
                },
                "captured_prefix_graph_row_efficiency": (
                    graph_stats["replay_rows"] / graph_stats["padded_rows"]
                    if graph_stats["padded_rows"] else None
                ),
                "captured_prefix_extra_graph_slots": graph_stats["padded_rows"] - graph_stats["replay_rows"],
                "prefill_cuda_graph_counters_after_arm_tick_removal": dict(prefill),
                "scheduler_stage_seconds_delta": dict(scheduler_stage_delta),
                "gpu_memory_mib": {
                    "after_capture": report["gpu_memory_after_capture"],
                    "after_warmup": report["gpu_memory_after_warmup"],
                    "after_measurement": report["gpu_memory_after_measurement"],
                },
                "server_process_environment": report["server_process_environment"],
                "server_config": report["server_config"],
            }
            if label != "A32":
                conditions[f"group-{group}-{label}"]["transactions"] = _transaction_summary(
                    service, requests
                )
    return {
        "experiment_id": manifest["experiment_id"],
        "source_commit": manifest["source_commit"],
        "baseline_commit": manifest["baseline_commit"],
        "fixed_plan_pairs_verified": True,
        "conditions": conditions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.experiment_dir)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
