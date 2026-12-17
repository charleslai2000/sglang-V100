#!/usr/bin/env python3
"""P07 fixed-plan Probe Resume diagnosis and paired comparison."""
from __future__ import annotations

import argparse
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
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(root)


if __name__ == "__main__":
    main()
