#!/usr/bin/env python3
"""Summarize per-operation dispatch, wait and latency telemetry from E067 runs."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * q + 0.5)))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--load-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    load = json.loads(Path(args.load_report).read_text())
    allowed = {r["rid"] for r in load["results"]}
    by_operation = {}
    for line in Path(args.transactions).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("rid") not in allowed or row.get("decision") != "pending":
            continue
        by_operation.setdefault((row["rid"], row["operation_id"]), row)
    rows = list(by_operation.values())
    sizes = Counter(int(r.get("execution_batch_size", 1)) for r in rows)
    reasons = Counter(r.get("ready_dispatch_reason", "immediate") for r in rows)
    waits = [int(r.get("ready_wait_decode_steps", 0)) for r in rows]
    e2e = [float(r["probe_end_to_end_ms"]) for r in rows if r.get("probe_end_to_end_ms") is not None]
    required = sum(r["planned_probes"] for r in load["results"])
    report = {
        "load": load,
        "observed_operations": len(rows),
        "planned_operations": required,
        "operation_coverage_complete": len(rows) == required,
        "transaction_batch_size_distribution": dict(sorted(sizes.items())),
        "dispatch_reason_distribution": dict(sorted(reasons.items())),
        "wait_decode_steps": {"mean": statistics.fmean(waits) if waits else None,
                               "p50": percentile(waits, .50), "p95": percentile(waits, .95),
                               "max": max(waits, default=None)},
        "probe_end_to_end_latency_ms": {"p50": percentile(e2e, .50),
                                          "p95": percentile(e2e, .95),
                                          "max": max(e2e, default=None)},
        "full_batch_rate": sum(1 for r in rows if int(r.get("execution_batch_size", 1)) >= 8) / len(rows) if rows else None,
        "timeout_rate": sum(1 for r in rows if r.get("ready_dispatch_reason") == "timeout") / len(rows) if rows else None,
        "early_or_idle_rate": sum(1 for r in rows if r.get("ready_dispatch_reason") in {"idle", "same_step"}) / len(rows) if rows else None,
    }
    if len(rows) != required:
        raise RuntimeError(f"transaction telemetry coverage {len(rows)}/{required}")
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
