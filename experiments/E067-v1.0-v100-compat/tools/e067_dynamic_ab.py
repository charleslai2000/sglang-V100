#!/usr/bin/env python3
"""Paired randomized A/B/C throughput run for E067 dynamic Micro-Extend."""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/E067-v1.0-v100-compat/tools"))
RUN_ISOLATED = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
RANDOM_LOAD = ROOT / "experiments/E067-v1.0-v100-compat/tools/e067_random_probe_load.py"
PLAIN_CLIENT = ROOT / "experiments/E067-v1.0-v100-compat/tools/e067_plain_decode_client.py"


def _run(command, *, env, log_path):
    started = time.monotonic()
    with log_path.open("w") as log:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - started
    if proc.returncode:
        raise RuntimeError(f"command failed ({proc.returncode}); inspect {log_path}")
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--probe-probability", type=float, default=1 / 32)
    parser.add_argument("--seed", type=int, default=6732201)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--conditions", nargs="+", choices=("A", "B", "C"), default=("A", "B", "C"))
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--client-start-gap-ms", type=float, default=0.0)
    args = parser.parse_args()
    import atexit
    atexit.register(lambda: print("E067_AB_DONE", flush=True))
    if args.concurrency != 32 or args.requests != 32:
        parser.error("this acceptance run is fixed at C=32 with 32 offered requests")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    modes = {"A": "pure_decode", "B": "same_step_batch", "C": "dynamic_batch"}
    order = [(condition, modes[condition]) for condition in args.conditions]
    rows = []
    for repeat in range(args.repeats):
        seed = args.seed + repeat
        plans_path = out / f"plans-r{repeat}.json"
        from e067_random_probe_load import make_plan
        rng = random.Random(seed)
        plans = {}
        for i in range(args.requests):
            rid = f"e067-rand-{seed}-{i:03d}"
            plans[rid] = make_plan(rid, args.tokens, args.probe_probability, rng)
        if not plans_path.exists():
            plans_path.write_text(json.dumps(plans, indent=2))
        else:
            plans = json.loads(plans_path.read_text())
        for condition, mode in order:
            run_dir = out / f"{condition}-r{repeat}"
            run_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env["E067_AB_RUN_MODE"] = mode
            env["E067_AB_REPEAT"] = str(repeat)
            env.pop("SGLANG_E066_HOLD_PENDING_MS", None)
            if mode == "same_step_batch":
                env["SGLANG_TEST_MICRO_EXTEND_SAME_STEP"] = "1"
            else:
                env.pop("SGLANG_TEST_MICRO_EXTEND_SAME_STEP", None)
            env["SGLANG_E066_TX_EVIDENCE_FILE"] = str(run_dir / "transactions.jsonl")
            env["E067_MAX_RUNNING_REQUESTS"] = "32"
            env["E067_MAX_MAMBA_CACHE_SIZE"] = "64"
            env.pop("SGLANG_TEST_MICRO_EXTEND_MAX_BATCH_SIZE", None)
            env.pop("SGLANG_TEST_MICRO_EXTEND_SAME_STEP", None)
            env.pop("SGLANG_TEST_MICRO_EXTEND_MAX_WAIT_STEPS", None)
            started = time.monotonic()
            if mode == "pure_decode":
                results = []
                proc_rows = []
                for i in range(args.requests):
                    result = run_dir / f"rid-{i:03d}.json"
                    command = [str(RUN_ISOLATED), str(PLAIN_CLIENT), "--base-url", args.base_url,
                               "--tokens", str(args.tokens), "--timeout", str(args.timeout),
                               "--output", str(result), "--rid", f"e067-rand-{seed}-{i:03d}",
                               "--user-text", f"independent randomized request {i}"]
                    log_handle = (run_dir / f"rid-{i:03d}.log").open("w")
                    proc_rows.append((i, result, log_handle, subprocess.Popen(command, cwd=ROOT, env=env,
                                     stdout=log_handle, stderr=subprocess.STDOUT)))
                for i, result, log_handle, proc in proc_rows:
                    code = proc.wait(timeout=args.timeout + 60)
                    log_handle.close()
                    if code or not result.exists():
                        raise RuntimeError(f"A request {i} failed; inspect {run_dir}")
                    results.append(json.loads(result.read_text()))
                report = {"seed": seed, "requests": args.requests, "tokens_per_request": args.tokens,
                          "results": results, "planned_probe_count": 0}
                (run_dir / "transactions.jsonl").write_text("")
                (run_dir / "load-report.json").write_text(json.dumps(report, indent=2))
                duration = time.monotonic() - started
            else:
                command = [str(RUN_ISOLATED), str(RANDOM_LOAD), "--base-url", args.base_url,
                           "--output-dir", str(run_dir), "--requests", str(args.requests),
                           "--tokens", str(args.tokens), "--probe-probability", str(args.probe_probability),
                           "--seed", str(seed), "--timeout", str(args.timeout)]
                command += ["--plans-file", str(plans_path), "--client-start-gap-ms", str(args.client_start_gap_ms)]
                duration = _run(command, env=env, log_path=run_dir / "load.log")
                report = json.loads((run_dir / "load-report.json").read_text())
            completed = [r for r in report["results"] if (r.get("output_tokens") or r.get("usage", {}).get("completion_tokens"))]
            output_tokens = sum(r.get("output_tokens") or r.get("usage", {}).get("completion_tokens", 0) for r in completed)
            request_ms = [1000 * r["elapsed_seconds"] for r in completed if r.get("elapsed_seconds") is not None]
            if not request_ms:
                request_ms = [1000 * r["elapsed_s"] for r in completed if r.get("elapsed_s") is not None]
            row = {"condition": condition, "mode": mode, "repeat": repeat, "seed": seed,
                   "duration_seconds": duration, "effective_output_tps": output_tokens / duration,
                   "request_tpot_ms_mean": statistics.fmean(request_ms) / max(args.tokens - 1, 1),
                   "request_latency_ms_p50": statistics.median(request_ms) if request_ms else None,
                   "request_latency_ms_p95": sorted(request_ms)[min(len(request_ms)-1, int(.95*(len(request_ms)-1)+.5))] if request_ms else None,
                   "output_tokens": output_tokens, "planned_probes": report.get("planned_probe_count", 0),
                   "observed_probes": sum(r.get("observed_probes", 0) for r in report["results"]),
                   "identity_complete": all(r.get("operation_ids_match", True) for r in report["results"]),
                   "report": str(run_dir / "load-report.json"), "ledger": str(run_dir / "transactions.jsonl")}
            if not row["identity_complete"] or output_tokens != args.requests * args.tokens:
                raise RuntimeError(f"incomplete {condition} run: {row}")
            rows.append(row)
            (run_dir / "condition-summary.json").write_text(json.dumps(row, indent=2))
            print(json.dumps(row), flush=True)
    summary = {}
    for condition in args.conditions:
        selected = [r for r in rows if r["condition"] == condition]
        summary[condition] = {"median_effective_output_tps": statistics.median(r["effective_output_tps"] for r in selected),
                              "median_request_tpot_ms": statistics.median(r["request_tpot_ms_mean"] for r in selected),
                              "median_request_latency_p50_ms": statistics.median(r["request_latency_ms_p50"] for r in selected if r["request_latency_ms_p50"] is not None)}
    final = {"config": vars(args), "no_artificial_pending_hold": True, "condition_order": order,
             "rows": rows, "summary": summary}
    (out / "ab-summary.json").write_text(json.dumps(final, indent=2))
    print(json.dumps({"summary": summary}, indent=2))


if __name__ == "__main__":
    main()
