#!/usr/bin/env python3
"""Run independently randomized cognitive Probe plans against an E067 server."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
RUN_ISOLATED = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"


def make_plan(rid: str, tokens: int, probability: float, rng: random.Random):
    # A trigger at exactly the generation limit cannot reach a subsequent
    # Decode boundary, so sample only boundaries with an executable next step.
    due = [index for index in range(1, tokens) if rng.random() < probability]
    if not due:
        due.append(rng.randint(1, max(1, tokens - 1)))
    return [
        {
            "after_output_tokens": boundary,
            "mode": "transient_probe",
            "token_ids": [101 + i % 100],
            "candidate_token_ids": [1001 + 2 * i, 1002 + 2 * i],
            "operation_id": f"{rid}-probe-{i}",
        }
        for i, boundary in enumerate(due)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--probe-probability", type=float, default=1 / 32)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--client-start-gap-ms", type=float, default=0.0)
    parser.add_argument("--plans-file", help="Replay exact per-request randomized plans from a prior run")
    args = parser.parse_args()
    if args.requests < 1 or args.tokens < 1 or not 0 < args.probe_probability <= 1:
        parser.error("requests/tokens must be positive and probability in (0, 1]")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    processes = []
    plans = {}
    if args.plans_file:
        source_plans = json.loads(Path(args.plans_file).read_text())
        if len(source_plans) != args.requests:
            parser.error(f"plans file contains {len(source_plans)} requests, expected {args.requests}")
        for index, source_plan in enumerate(source_plans.values()):
            rid = f"e067-rand-{args.seed}-{index:03d}"
            plans[rid] = [dict(step, operation_id=f"{rid}-probe-{i}") for i, step in enumerate(source_plan)]
    start = time.monotonic()
    for i in range(args.requests):
        rid = f"e067-rand-{args.seed}-{i:03d}"
        plan = plans.get(rid)
        if plan is None:
            plan = make_plan(rid, args.tokens, args.probe_probability, rng)
            plans[rid] = plan
        cmd = [
            str(RUN_ISOLATED), str(SDK), "--base-url", args.base_url,
            "--timeout", str(args.timeout), "--output", str(out / f"{rid}.json"),
            "--scenario", "success", "--plan-json", json.dumps(plan),
            "--max-tokens", str(args.tokens), "--final-after-output-tokens", str(args.tokens),
            "--minimal-prompt", "--user-text", f"independent randomized request {i}",
            "--rid", rid,
        ]
        log = (out / f"{rid}.log").open("w")
        launched_at = time.time()
        processes.append((rid, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log, launched_at))
        if args.client_start_gap_ms > 0:
            time.sleep(args.client_start_gap_ms / 1000.0)

    results = []
    for rid, proc, log, launched_at in processes:
        code = proc.wait(timeout=args.timeout + 60)
        log.close()
        path = out / f"{rid}.json"
        elapsed_seconds = max(0.0, path.stat().st_mtime - launched_at) if path.exists() else None
        if code != 0 or not path.exists():
            raise RuntimeError(f"request {rid} failed with exit={code}; inspect {out / f'{rid}.log'}")
        result = json.loads(path.read_text())
        ops = result.get("cognitive_operation_results") or []
        expected = [step["operation_id"] for step in plans[rid]]
        observed = [op.get("operation_id") for op in ops]
        matching = len(observed) == len(expected) and set(observed) == set(expected)
        results.append({"rid": rid, "output_tokens": result.get("usage", {}).get("completion_tokens"),
                        "elapsed_seconds": elapsed_seconds,
                        "planned_probes": len(expected), "observed_probes": len(ops),
                        "finish_reason": result.get("finish_reason"), "operation_ids_match": matching,
                        "observed_operation_ids": observed, "expected_operation_ids": expected,
                        "error": result.get("error")})

    report = {"seed": args.seed, "requests": args.requests, "tokens_per_request": args.tokens,
              "probe_probability_per_output_token": args.probe_probability,
              "planned_average_gap_tokens": 1 / args.probe_probability,
              "duration_seconds": time.monotonic() - start,
              "planned_probe_count": sum(map(len, plans.values())), "results": results,
              "effective_output_tokens_per_second": (
                  sum(r.get("output_tokens") or 0 for r in results)
                  / max(time.monotonic() - start, 1e-9)
              ),
              "request_latency_seconds": {
                  "p50": sorted(r["elapsed_seconds"] for r in results if r["elapsed_seconds"] is not None)[len(results) // 2]
                  if results else None,
                  "p95": sorted(r["elapsed_seconds"] for r in results if r["elapsed_seconds"] is not None)[min(len(results) - 1, int((len(results) - 1) * 0.95 + 0.5))]
                  if results else None,
              },
              "operation_identity_complete": all(r["operation_ids_match"] for r in results),
              "plan_file": str(out / "plans.json")}
    (out / "plans.json").write_text(json.dumps(plans, indent=2))
    (out / "load-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["operation_identity_complete"]:
        raise SystemExit("one or more output results did not contain every planned operation identity")


if __name__ == "__main__":
    main()
