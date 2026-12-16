#!/usr/bin/env python3
"""Reconcile and summarize one E067-P02 sustained A/C1 run."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import re
import statistics
from pathlib import Path

C = 32


def read_json(path):
    return json.loads(path.read_text())


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[min(len(ordered) - 1, math.floor((len(ordered) - 1) * fraction + 0.5))]


def summarize_condition(root, condition):
    service = root / f"service-{condition}"
    report = read_json(service / f"{condition}-sustained.json")
    started_mono = min(row["started_monotonic"] for row in report["results"])
    ended_mono = max(row["completed_monotonic"] for row in report["results"])
    started_epoch = min(row["started_epoch"] for row in report["results"])
    ended_epoch = max(row["completed_epoch"] for row in report["results"])
    requests = report["results"]
    rids = [row["rid"] for row in requests]
    if len(rids) != 96 or len(set(rids)) != 96:
        raise RuntimeError(f"{condition}: expected 96 unique request identities")
    if any(row["completion_tokens"] != 256 for row in requests):
        raise RuntimeError(f"{condition}: request output length mismatch")
    if report["output_tokens"] != 96 * 256:
        raise RuntimeError(f"{condition}: output token count mismatch")

    plan_digests = [row["plan_digest"] for row in report["plans"]]
    if len(plan_digests) != 96:
        raise RuntimeError(f"{condition}: plan identity manifest incomplete")

    result = {
        "condition": condition,
        "client_workers": report["client_workers"],
        "client_queue_jobs_initial": report["client_queue_jobs_initial"],
        "job_count": len(requests),
        "output_tokens": report["output_tokens"],
        "client_window_seconds": report["client_window_seconds"],
        "effective_output_tps": report["effective_output_tps"],
        "request_latency_seconds": {
            "p50": report["job_elapsed_p50_seconds"],
            "p95": report["job_elapsed_p95_seconds"],
            "max": max(row["elapsed_seconds"] for row in requests),
        },
        "native_decode": {},
        "plan_digest_count": len(set(plan_digests)),
    }

    log_pattern = re.compile(
        r"Decode batch, #running-req: (?P<running>\d+).*?"
        r"cuda graph: (?P<graph>True|False), gen throughput \(token/s\): (?P<tps>[\d.]+), #queue-req: (?P<queue>\d+)"
    )
    decode_rows = []
    for line in (service / "server.log").read_text(errors="replace").splitlines():
        match = log_pattern.search(line)
        if not match:
            continue
        time_match = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
        if not time_match:
            continue
        epoch = dt.datetime.strptime(time_match.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
        if started_epoch <= epoch <= ended_epoch:
            decode_rows.append({
                "epoch": epoch,
                "running": int(match["running"]),
                "queue": int(match["queue"]),
                "graph": match["graph"] == "True",
                "gen_tps": float(match["tps"]),
            })
    stable = [row for row in decode_rows if started_epoch + 10 <= row["epoch"] <= ended_epoch - 5]
    result["native_decode"] = {
        "sampled_rows": len(decode_rows),
        "stable_sampled_rows": len(stable),
        "max_logged_server_queue": max((row["queue"] for row in decode_rows), default=None),
        "stable_running_requests_mean": statistics.fmean(row["running"] for row in stable) if stable else None,
        "stable_server_gen_tps_median": statistics.median(row["gen_tps"] for row in stable) if stable else None,
        "stable_server_queue_mean": statistics.fmean(row["queue"] for row in stable) if stable else None,
        "stable_cuda_graph_hit_rate": statistics.fmean(float(row["graph"]) for row in stable) if stable else None,
        "sampling_limit": "native Decode log interval is sampled; these rows are not a complete per-Forward trace",
    }

    batch_path = service / "scheduler-batches.jsonl"
    if not batch_path.is_file():
        result["scheduler_forwards"] = {
            "availability": "UNKNOWN",
            "reason": f"scheduler batch trace missing: {batch_path}",
        }
    else:
        batches = [
            json.loads(line) for line in batch_path.read_text().splitlines() if line.strip()
        ]
        batches = [
            row for row in batches
            if started_mono * 1e9 <= row["started_monotonic_ns"]
            and row["ended_monotonic_ns"] <= ended_mono * 1e9
        ]
        by_mode = collections.defaultdict(list)
        for row in batches:
            by_mode[row["forward_mode"].upper()].append(row)
        ordinary_decode = [
            row for mode, rows in by_mode.items()
            if "DECODE" in mode and "VERIFY" not in mode
            for row in rows
        ]
        prefill = [
            row for mode, rows in by_mode.items()
            if any(name in mode for name in ("EXTEND", "PREFILL"))
            for row in rows
        ]
        decode_sizes = collections.Counter(row["batch_size"] for row in ordinary_decode)
        batch_seconds = [row["run_batch_wall_ms"] / 1000 for row in ordinary_decode]
        mode_summary = {}
        for mode, rows in sorted(by_mode.items()):
            mode_summary[mode] = {
                "forward_count": len(rows),
                "batch_size_distribution": dict(sorted(collections.Counter(
                    row["batch_size"] for row in rows
                ).items())),
                "run_batch_wall_seconds": sum(row["run_batch_wall_ms"] for row in rows) / 1000,
            }
        client_started = [row["started_monotonic"] for row in requests]
        client_completed = [row["completed_monotonic"] for row in requests]
        client_at_decode = []
        for row in ordinary_decode:
            now = row["started_monotonic_ns"] / 1e9
            started_count = sum(start <= now for start in client_started)
            inflight_count = sum(
                start <= now < end
                for start, end in zip(client_started, client_completed)
            )
            client_at_decode.append({
                "pending_client_jobs": report["job_count"] - started_count,
                "inflight_client_requests": inflight_count,
            })
        client_queue_steps = sum(
            row["pending_client_jobs"] > 0 for row in client_at_decode
        )
        client_tail_steps = sum(
            row["pending_client_jobs"] == 0 and row["inflight_client_requests"] < C
            for row in client_at_decode
        )
        decode_idle_slots = sum(max(0, C - row["batch_size"]) for row in ordinary_decode)
        paused_slots = sum(row["micro_paused_count"] for row in ordinary_decode)
        result["scheduler_forwards"] = {
            "prefill_forward_count": len(prefill),
            "prefill_batch_size_distribution": dict(sorted(collections.Counter(
                row["batch_size"] for row in prefill
            ).items())),
            "ordinary_decode_forward_count": len(ordinary_decode),
            "ordinary_decode_batch_size_distribution": dict(sorted(decode_sizes.items())),
            "ordinary_decode_average_batch_size": (
                statistics.fmean(row["batch_size"] for row in ordinary_decode)
                if ordinary_decode else None
            ),
            "ordinary_decode_run_batch_wall_seconds": sum(batch_seconds),
            "ordinary_decode_run_batch_wall_ms_mean": (
                statistics.fmean(row["run_batch_wall_ms"] for row in ordinary_decode)
                if ordinary_decode else None
            ),
            "run_batch_by_forward_mode": mode_summary,
            "all_scheduled_forwards": len(batches),
            "occupancy_by_recorded_decode_forward": {
                key: {
                    "mean": statistics.fmean(row[key] for row in ordinary_decode)
                    if ordinary_decode else None,
                    "min": min((row[key] for row in ordinary_decode), default=None),
                    "max": max((row[key] for row in ordinary_decode), default=None),
                }
                for key in (
                    "running_batch_size", "waiting_queue_size", "micro_ready_count",
                    "micro_paused_count", "micro_pending_count",
                )
            },
            "decode_underfill_and_client_supply": {
                "decode_capacity": C,
                "decode_forward_count_below_capacity": sum(
                    row["batch_size"] < C for row in ordinary_decode
                ),
                "decode_idle_slots_sum": decode_idle_slots,
                "decode_idle_slots_mean_per_forward": (
                    decode_idle_slots / len(ordinary_decode) if ordinary_decode else None
                ),
                "paused_requests_sum_at_decode_boundaries": paused_slots,
                "vacancy_not_matched_by_paused_count": decode_idle_slots - paused_slots,
                "decode_steps_while_client_jobs_pending": client_queue_steps,
                "decode_steps_after_client_queue_drained_and_client_inflight_below_C": client_tail_steps,
                "client_queue_initial": report["client_queue_jobs_initial"],
                "server_waiting_queue_max": max(
                    (row["waiting_queue_size"] for row in ordinary_decode), default=0
                ),
                "interpretation": "client jobs pending are separate from the Scheduler waiting queue; paused requests occupy client workers; unmatched slots may include request turnover and tails and are not assigned without per-token occupancy proof",
            },
            "window": "filtered by first SDK start to final SDK completion; excludes warmup and tail drain",
        }
    if condition == "C1":
        stage_path = service / "micro-extend-stages.jsonl"
        stage_rows = [
            json.loads(line) for line in stage_path.read_text().splitlines()
            if line.strip()
        ]
        stage_rows = [
            row for row in stage_rows
            if row.get("status") == "ok" and row.get("batch_size")
            and started_mono * 1e9 <= row.get("started_monotonic_ns", -1)
            and row.get("recorded_monotonic_ns", float("inf")) <= ended_mono * 1e9
        ]
        non_duration_stage_fields = {
            "sampling_history_tokens_replayed",
            "sampling_history_penalizer_updates",
            "sampling_prepared_penalizers",
        }
        duration_keys = sorted({
            key for row in stage_rows for key, value in row["stages_ms"].items()
            if key not in non_duration_stage_fields
            and isinstance(value, (int, float))
        })
        component_elapsed_seconds = {
            key: sum(row["stages_ms"].get(key, 0.0) for row in stage_rows) / 1000
            for key in duration_keys
        }
        forward_intervals = sorted(
            (row["started_monotonic_ns"], row["recorded_monotonic_ns"])
            for row in stage_rows
        )
        interval_union_ns = 0
        interval_start = interval_end = None
        for start_ns, end_ns in forward_intervals:
            if interval_start is None:
                interval_start, interval_end = start_ns, end_ns
            elif start_ns <= interval_end:
                interval_end = max(interval_end, end_ns)
            else:
                interval_union_ns += interval_end - interval_start
                interval_start, interval_end = start_ns, end_ns
        if interval_start is not None:
            interval_union_ns += interval_end - interval_start
        result["transaction_stage_timing"] = {
            "forward_count": len(stage_rows),
            "batch_size_distribution": dict(sorted(collections.Counter(
                row["batch_size"] for row in stage_rows
            ).items())),
            "forward_wall_seconds_summed_once": sum(
                row["recorded_monotonic_ns"] - row["started_monotonic_ns"]
                for row in stage_rows
            ) / 1e9,
            "forward_interval_union_seconds": interval_union_ns / 1e9,
            "component_elapsed_seconds_non_additive": component_elapsed_seconds,
            "timing_boundary_note": "Forward wall uses one monotonic start-to-record interval per unique Forward. Component timer sums are individually useful but not additive because nested timer boundaries overlap; forward_host_enqueue includes worker-call effects and is not pure CPU time; synchronization wait is not assumed removable.",
            "profile_capture_note": "CUDA profiler start/stop control overhead is reported separately and profile-only runs are excluded from the A/C1 diagnostic throughput pair",
        }

    if condition == "A":
        if any(row["planned_operations"] or row["observed_operations"] for row in requests):
            raise RuntimeError("A: cognitive operations present in pure Decode responses")
        result.update({"planned_operations": 0, "transaction_forwards": 0})
        return result

    expected = {
        (request["rid"], operation["operation_id"])
        for request in requests for operation in request["planned_operations"]
    }
    observed = {
        (request["rid"], operation["operation_id"])
        for request in requests for operation in request["observed_operations"]
    }
    if expected != observed:
        raise RuntimeError(f"{condition}: SDK plan/result identity mismatch")

    ledger = [json.loads(line) for line in (service / "transactions.jsonl").read_text().splitlines() if line.strip()]
    measured = [row for row in ledger if row.get("rid") in set(rids)]
    decision_rows = [row for row in measured if row.get("event") == "micro_extend" and row.get("snapshot_stage") == "decision"]
    cleanup_rows = [row for row in measured if row.get("event") == "micro_extend" and row.get("snapshot_stage") == "after_cleanup"]
    decision_ids = {(row["rid"], row["operation_id"]) for row in decision_rows}
    cleanup_ids = {(row["rid"], row["operation_id"]) for row in cleanup_rows}
    if decision_ids != expected or cleanup_ids != expected:
        raise RuntimeError(f"{condition}: scheduler decision/cleanup coverage mismatch")
    if any(row.get("transaction_owned") for row in cleanup_rows):
        raise RuntimeError(f"{condition}: a cleaned transaction still owns resources")
    by_id = {(row["rid"], row["operation_id"]): row for row in decision_rows}
    cleanup_by_id = {(row["rid"], row["operation_id"]): row for row in cleanup_rows}
    batches = collections.defaultdict(list)
    for row in decision_rows:
        batches[row["forward_batch_id"]].append(row)
    batch_sizes = collections.Counter()
    reasons = collections.Counter()
    ready_wait_steps = []
    ready_wait_ms = []
    dispatch_to_start = []
    forward_elapsed = []
    complete_to_cleanup = []
    for batch_id, members in batches.items():
        sizes = {int(row["execution_batch_size"]) for row in members}
        declared = {
            (item["rid"], item["operation_id"])
            for item in members[0]["forward_batch_members"]
        }
        actual = {(row["rid"], row["operation_id"]) for row in members}
        if sizes != {len(members)} or declared != actual:
            raise RuntimeError(f"{condition}: Forward membership mismatch at {batch_id}")
        batch_sizes[len(members)] += 1
        reasons[members[0]["ready_dispatch_reason"]] += 1
        for row in members:
            ready_wait_steps.append(int(row["ready_wait_decode_steps"]))
            ready_wait_ms.append(max(0, (row["dispatch_monotonic"] - row["ready_monotonic"]) * 1000))
        dispatch_to_start.append(members[0]["forward_start_monotonic"] - members[0]["dispatch_monotonic"])
        forward_start = min(row["forward_start_monotonic"] for row in members)
        forward_end = max(row["forward_complete_monotonic"] for row in members)
        forward_elapsed.append(forward_end - forward_start)
        cleanup_end = max(cleanup_by_id[(row["rid"], row["operation_id"])]["cleanup_complete_monotonic"] for row in members)
        complete_to_cleanup.append(cleanup_end - forward_end)

    op_latency_ms = [
        (cleanup_by_id[key]["cleanup_complete_monotonic"] - row["ready_monotonic"]) * 1000
        for key, row in by_id.items()
    ]
    result.update({
        "planned_operations": len(expected),
        "observed_operations": len(observed),
        "transaction_forwards": len(batches),
        "actual_batch_size_distribution_by_forward": dict(sorted(batch_sizes.items())),
        "dispatch_reason_by_forward": dict(sorted(reasons.items())),
        "ready_wait_decode_steps_sum_by_operation": sum(ready_wait_steps),
        "ready_wait_decode_steps_mean": statistics.fmean(ready_wait_steps),
        "ready_wait_decode_steps_max": max(ready_wait_steps),
        "ready_to_dispatch_ms_per_operation": {
            "sum_is_latency_across_operations_not_scheduler_wall": sum(ready_wait_ms),
            "mean": statistics.fmean(ready_wait_ms),
            "p50": percentile(ready_wait_ms, 0.5),
            "p95": percentile(ready_wait_ms, 0.95),
        },
        "operation_ready_to_cleanup_ms": {
            "p50": percentile(op_latency_ms, 0.5),
            "p95": percentile(op_latency_ms, 0.95),
            "max": max(op_latency_ms),
        },
        "unique_forward_phase_wall_seconds_summed_once": {
            "dispatch_to_forward_start": sum(dispatch_to_start),
            "forward_start_to_complete": sum(forward_elapsed),
            "forward_complete_to_last_cleanup": sum(complete_to_cleanup),
        },
    })

    peaks = [
        row for row in ledger
        if row.get("event") == "resource_peak"
        and started_mono <= row.get("sampled_monotonic", -1) <= ended_mono
    ]
    if not peaks:
        raise RuntimeError(f"{condition}: no resource snapshots in the measured window")
    if any(row["formal_requests"] != row["running_requests"] + row["paused_requests"] for row in peaks):
        raise RuntimeError(f"{condition}: formal request occupancy does not reconcile")
    result["same_time_resource_snapshots"] = {
        "count": len(peaks),
        "formal_requests_min_max": [min(row["formal_requests"] for row in peaks), max(row["formal_requests"] for row in peaks)],
        "running_decode_min_max": [min(row["running_requests"] for row in peaks), max(row["running_requests"] for row in peaks)],
        "paused_min_max": [min(row["paused_requests"] for row in peaks), max(row["paused_requests"] for row in peaks)],
        "transaction_slots_in_use_min_max": [min(row["transaction_capacity_in_use"] for row in peaks), max(row["transaction_capacity_in_use"] for row in peaks)],
        "temporary_req_rows_in_use_min_max": [min(row["transaction_req_rows_in_use"] for row in peaks), max(row["transaction_req_rows_in_use"] for row in peaks)],
        "req_pool_available_rows_min_max": [min(row["req_pool_available_rows"] for row in peaks), max(row["req_pool_available_rows"] for row in peaks)],
        "req_pool_logical_and_allocator_rows": [peaks[0]["req_pool_size"], peaks[0]["req_pool_alloc_size"]],
        "mamba_active_and_capacity_min_max": [min(row["mamba_active_slots"] for row in peaks), max(row["mamba_active_slots"] for row in peaks), peaks[0]["mamba_capacity"]],
        "swa_kv_available_tokens_min_max": [min(row["swa_kv_available_tokens"] for row in peaks), max(row["swa_kv_available_tokens"] for row in peaks)],
        "full_kv_available_tokens_min_max": [min(row["full_kv_available_tokens"] for row in peaks), max(row["full_kv_available_tokens"] for row in peaks)],
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_dir
    manifest = read_json(root / "experiment.json")
    if manifest["C"] != 32 or manifest["T"] != 8 or manifest["client_jobs_per_condition"] != 96:
        raise RuntimeError("run manifest does not match this P02 diagnostic")
    conditions = {
        condition: summarize_condition(root, condition)
        for condition in manifest["conditions"]
    }
    paired_identity_match = None
    if "A" in manifest["conditions"] and "C1" in manifest["conditions"]:
        a = read_json(root / "service-A/A-sustained.json")
        c1 = read_json(root / "service-C1/C1-sustained.json")
        identity = lambda row: (
            row["logical_request_id"], row["sampling_seed"],
        )
        paired_identity_match = (
            [identity(row) for row in a["results"]]
            == [identity(row) for row in c1["results"]]
            and [row["plan_digest"] for row in a["plans"]]
            == [row["plan_digest"] for row in c1["plans"]]
        )
        if not paired_identity_match:
            raise RuntimeError("A/C1 sustained logical IDs, seeds, or frozen plan digests differ")
    output = {
        "experiment_id": manifest["experiment_id"],
        "source_commit": manifest["source_commit"],
        "conditions": conditions,
        "paired_request_plan_identity_match": paired_identity_match,
        "ordinary_decode_forward_count_by_condition": {
            condition: (
                value["scheduler_forwards"]["ordinary_decode_forward_count"]
                if value.get("scheduler_forwards", {}).get("availability") != "UNKNOWN"
                else "UNKNOWN: no complete per-Forward Scheduler trace in this run"
            )
            for condition, value in conditions.items()
        },
        "admission": {
            "client_workers": 32,
            "client_jobs_queued_initially": 64,
            "server_waiting_queue_observed_max": max(
                (row["native_decode"]["max_logged_server_queue"] or 0)
                for row in conditions.values()
            ),
            "interpretation": "32 in-flight SDK calls occupy the client workers, including paused requests; the other 64 jobs remain client-side. ReqPool snapshots show no row available for any new formal admission while C32 is resident.",
        },
    }
    path = args.output or root / "analysis.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({
        "analysis": str(path),
        "conditions": {
            key: {
                "effective_output_tps": row["effective_output_tps"],
                "stable_server_gen_tps_median": row["native_decode"]["stable_server_gen_tps_median"],
                "transaction_forwards": row.get("transaction_forwards", 0),
            }
            for key, row in output["conditions"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
