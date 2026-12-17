#!/usr/bin/env python3
"""P07 fixed-plan Probe Resume diagnosis and paired comparison."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import subprocess
import uuid
from pathlib import Path

import e067_p06_breakable_prefill as p06
from e067_p05_r1_sustained import OUT as P06_OUT


OUT = P06_OUT.parent / "p07-batch-resume"
RESUME_AGGREGATE_ENV = "SGLANG_E067_RESUME_AGGREGATE_FILE"


def _run(
    root: Path,
    experiment_id: str,
    group: int,
    resume_label: str,
    *,
    diagnostic=False,
):
    env_path = root / f"group-{group}/service-{resume_label}/resume-aggregate.json"
    if diagnostic:
        os.environ[RESUME_AGGREGATE_ENV] = str(env_path)
    else:
        # Both formal sides get identical in-memory aggregate timing. The
        # executor writes one aggregate at process exit, never one file/event.
        os.environ[RESUME_AGGREGATE_ENV] = str(env_path)
    return p06._run_condition(
        root,
        experiment_id,
        group,
        "P1",  # P06 Graph32 + TileLang + BCG is held fixed on both sides.
        service_label=resume_label,
        batch_resume_enabled=(resume_label == "P1"),
    )


def _analyze_pair(root: Path, group: int):
    sides = {}
    for label in ("P0", "P1"):
        service = root / f"group-{group}/service-{label}"
        sustained = json.loads((service / f"{label}-sustained.json").read_text())
        plans = json.loads((service / "plans.json").read_text())
        aggregate = json.loads((service / "resume-aggregate.json").read_text())
        ledgers = [
            json.loads(line)
            for line in (service / "transaction-measured.jsonl").read_text().splitlines()
            if line.strip()
        ]
        measured_ids = {job["rid"] for job in plans}
        forwards = {}
        for row in ledgers:
            if row.get("rid") not in measured_ids:
                continue
            forward_id = row.get("forward_batch_id")
            if forward_id:
                forwards.setdefault(forward_id, row)
        resume_rows = [
            member
            for forward in aggregate["forwards"].values()
            for member in forward["members"]
            if member["rid"] in measured_ids
        ]
        resume_size_hist = collections.Counter(
            str(member.get("resume_batch_size", "UNKNOWN"))
            for member in resume_rows
        )
        resume_route_counts = collections.Counter(
            member.get("resume_route", "UNKNOWN") for member in resume_rows
        )
        stage_totals = collections.defaultdict(float)
        for member in resume_rows:
            for name, value in member.get("stages_ms", {}).items():
                stage_totals[name] += value
        operations_by_logical = {
            result["logical_request_id"]: result["observed_operations"]
            for result in sustained["results"]
        }
        results_by_logical = {
            result["logical_request_id"]: result
            for result in sustained["results"]
        }
        sides[label] = {
            "service": service,
            "sustained": sustained,
            "plans": plans,
            "aggregate": aggregate,
            "forwards": forwards,
            "resume_rows": resume_rows,
            "resume_size_hist": dict(resume_size_hist),
            "resume_route_counts": dict(resume_route_counts),
            "resume_stage_totals_ms": dict(stage_totals),
            "results_by_logical": results_by_logical,
            "operations_by_logical": operations_by_logical,
        }

    left, right = sides["P0"], sides["P1"]
    left_plans = {row["logical_request_id"]: row for row in left["plans"]}
    right_plans = {row["logical_request_id"]: row for row in right["plans"]}
    if set(left_plans) != set(right_plans):
        raise RuntimeError(f"group {group}: logical plan IDs do not match")
    plan_match = all(
        (left_plans[key].get("plan_digest"), left_plans[key].get("seed"), left_plans[key].get("repeat"))
        == (right_plans[key].get("plan_digest"), right_plans[key].get("seed"), right_plans[key].get("repeat"))
        for key in left_plans
    )
    if not plan_match:
        raise RuntimeError(f"group {group}: paired workload plans differ")

    common_logical = sorted(left["results_by_logical"])
    output_equal = 0
    first_output_divergence = []
    operation_score_elements = 0
    score_differences = []
    score_incomparable_rows = 0
    paired_operation_rows = 0
    for logical_id in common_logical:
        a = left["results_by_logical"][logical_id]
        b = right["results_by_logical"][logical_id]
        if a["prompt_token_ids"] != b["prompt_token_ids"]:
            raise RuntimeError(f"group {group}: prompt differs for {logical_id}")
        ta, tb = a["response_token_ids"], b["response_token_ids"]
        if ta == tb:
            output_equal += 1
        else:
            first = next(
                (index for index, (x, y) in enumerate(zip(ta, tb)) if x != y),
                min(len(ta), len(tb)),
            )
            first_output_divergence.append(
                {"logical_id": logical_id, "output_index": first}
            )
        ops_a = left["operations_by_logical"][logical_id]
        ops_b = right["operations_by_logical"][logical_id]
        if len(ops_a) != len(ops_b):
            raise RuntimeError(f"group {group}: operation count differs for {logical_id}")
        planned_a = a["planned_operations"]
        planned_b = b["planned_operations"]
        for index, (op_a, op_b) in enumerate(zip(ops_a, ops_b)):
            plan_a = planned_a[index]
            plan_b = planned_b[index]
            if (
                op_a["mode"],
                op_a.get("score_positions"),
                plan_a.get("after_output_tokens"),
                plan_a.get("token_ids"),
                plan_a.get("candidate_token_ids"),
            ) != (
                op_b["mode"],
                op_b.get("score_positions"),
                plan_b.get("after_output_tokens"),
                plan_b.get("token_ids"),
                plan_b.get("candidate_token_ids"),
            ):
                raise RuntimeError(f"group {group}: operation plan differs for {logical_id}")
            scores_a = op_a.get("result")
            scores_b = op_b.get("result")
            if isinstance(scores_a, list) and isinstance(scores_b, list):
                if len(scores_a) != len(scores_b):
                    raise RuntimeError(f"group {group}: score vector length differs")
                boundary = int(plan_a["after_output_tokens"])
                common_history = (
                    a["prompt_token_ids"] == b["prompt_token_ids"]
                    and a["response_token_ids"][:boundary]
                    == b["response_token_ids"][:boundary]
                )
                if common_history:
                    operation_score_elements += len(scores_a)
                    score_differences.extend(
                        abs(float(x) - float(y))
                        for x, y in zip(scores_a, scores_b)
                    )
                else:
                    score_incomparable_rows += 1
            paired_operation_rows += 1

    def side_summary(side):
        sustained = side["sustained"]
        stats = sustained.get("decode_graph_stats_delta") or {}
        tx_sizes = collections.Counter(
            int(row.get("execution_batch_size", 0))
            for row in side["forwards"].values()
        )
        totals = side["resume_stage_totals_ms"]
        return {
            "client_wall_s": sustained["client_window_seconds"],
            "output_tps": sustained["effective_output_tps"],
            "request_p50_s": sustained["job_elapsed_p50_seconds"],
            "request_p95_s": sustained["job_elapsed_p95_seconds"],
            "output_tokens": sustained["output_tokens"],
            "operations": sum(len(v) for v in side["operations_by_logical"].values()),
            "decode_graph_stats_delta": stats,
            "p06_prefill_bcg_stats_delta": sustained["p06_prefill_bcg_stats_delta"],
            "unique_transaction_forwards": len(side["forwards"]),
            "transaction_batch_size_hist": dict(sorted(tx_sizes.items())),
            "resume_members": len(side["resume_rows"]),
            "resume_route_counts": side["resume_route_counts"],
            "resume_batch_size_member_hist": side["resume_size_hist"],
            "resume_merge_batch_calls": int(totals.get("resume_merge_batch_calls_count", 0)),
            "resume_restored_members": int(totals.get("resume_restored_members_count", 0)),
            "resume_fallbacks": int(totals.get("resume_batch_fallback_count", 0)),
            "resume_stage_totals_ms": {
                name: round(value, 3)
                for name, value in sorted(totals.items())
                if name.startswith("resume_") and not name.endswith("_count")
            },
        }

    left_summary, right_summary = side_summary(left), side_summary(right)
    score_max = max(score_differences, default=0.0)
    return {
        "group": group,
        "paired_plan_identity_match": plan_match,
        "P0": left_summary,
        "P1": right_summary,
        "paired_delta_P1_minus_P0": {
            "client_wall_s": right_summary["client_wall_s"] - left_summary["client_wall_s"],
            "output_tps": right_summary["output_tps"] - left_summary["output_tps"],
            "resume_merge_batch_calls": right_summary["resume_merge_batch_calls"]
            - left_summary["resume_merge_batch_calls"],
        },
        "output_exact_match_requests": output_equal,
        "output_request_count": len(common_logical),
        "first_output_divergence": first_output_divergence,
        "paired_operation_rows": paired_operation_rows,
        "operation_score_elements": operation_score_elements,
        "operation_score_incomparable_rows_due_to_prior_history_divergence": score_incomparable_rows,
        "operation_score_max_abs_difference": score_max,
        "operation_score_elements_over_0_02": sum(
            delta > 0.02 for delta in score_differences
        ),
        "score_comparison_note": "Cross-run comparison only; not an independent oracle or a P01 numerical ruling.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("diagnostic", "smoke", "formal"), required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--order", choices=("P0-P1", "P1-P0"), default="P0-P1")
    args = parser.parse_args()

    experiment_id = args.run_id or (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-p07-"
        + uuid.uuid4().hex[:8]
    )
    root = args.root or OUT / experiment_id
    root.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment_id": experiment_id,
        "mode": args.mode,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "fixed_p06_route": "Graph32 + transaction TileLang + P1 Breakable Prefill Graph",
        "workload": "P06 _jobs/_run_jobs; 96 queued requests, 32 workers, 24,576 output tokens, 795 operations",
        "resume_order": args.order,
        "conditions": {},
    }
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.mode == "diagnostic":
        manifest["conditions"]["baseline-resume-P0"] = _run(
            root, experiment_id, 1, "P0", diagnostic=True
        )
    elif args.mode == "smoke":
        for resume_label in ("P0", "P1"):
            env_path = root / f"group-0/service-{resume_label}/resume-aggregate.json"
            os.environ[RESUME_AGGREGATE_ENV] = str(env_path)
            result = p06._run_condition(
                root,
                experiment_id,
                0,
                "P1",
                service_label=resume_label,
                batch_resume_enabled=(resume_label == "P1"),
            )
            manifest["conditions"][f"smoke-{resume_label}"] = result
            (root / "experiment.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
    else:
        labels = args.order.split("-")
        for label in labels:
            group = 1 if args.order == "P0-P1" else 2
            manifest["conditions"][f"group-{group}-{label}"] = _run(
                root, experiment_id, group, label
            )
            (root / "experiment.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
        pair = _analyze_pair(root, group)
        pair_path = root / f"group-{group}/pair-analysis.json"
        pair_path.write_text(json.dumps(pair, indent=2) + "\n")
        manifest["pair_analysis"] = pair
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(root)


if __name__ == "__main__":
    main()
