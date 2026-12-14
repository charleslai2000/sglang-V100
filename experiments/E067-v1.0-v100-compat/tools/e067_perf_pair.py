#!/usr/bin/env python3
"""Paired same-host serial-vs-concurrent service timing for Decode and Micro-Extend."""
import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
PLAIN_CLIENT = ROOT / "experiments/E067-v1.0-v100-compat/tools/e067_plain_decode_client.py"
ISOLATED = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
def make_plan(tokens, operation="append"):
    templates = {
        "append": {"mode": "append", "token_ids": [101, 102]},
        "probe": {"mode": "transient_probe", "token_ids": [103], "candidate_token_ids": [104, 105]},
        "candidate": {"mode": "sequence_score", "score_kind": "candidate", "token_ids": [108, 109], "candidate_token_ids": [104, 105]},
        "sequence": {"mode": "sequence_score", "token_ids": [106, 107], "score_positions": [0, 1]},
    }
    if operation not in templates:
        raise ValueError(operation)
    return [{"after_output_tokens": 2, **templates[operation], "operation_id": f"perf-{operation}-single"}]


def run_one(port, directory, name, *, cognitive, tokens, operation="append"):
    plan = make_plan(tokens, operation)
    result = directory / f"{name}.json"
    if cognitive:
        command = [str(ISOLATED), str(SDK), "--base-url", f"http://127.0.0.1:{port}/v1",
                   "--timeout", "300", "--output", str(result), "--scenario", "success",
                   "--max-tokens", str(tokens), "--final-after-output-tokens", str(tokens),
                   "--minimal-prompt", "--plan-json", json.dumps(plan)]
    else:
        command = [str(ISOLATED), str(PLAIN_CLIENT), "--base-url", f"http://127.0.0.1:{port}/v1",
                   "--tokens", str(tokens), "--output", str(result)]
    start = time.perf_counter()
    proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, check=False)
    elapsed = time.perf_counter() - start
    if proc.returncode:
        raise RuntimeError(f"{name} failed ({proc.returncode}): {proc.stdout[-4000:]}")
    payload = json.loads(result.read_text())
    ids = payload.get("response_token_ids") or []
    if payload.get("finish_reason") != "length" or len(ids) != tokens:
        raise RuntimeError(f"{name}: incomplete response {payload}")
    if cognitive:
        ops = payload.get("cognitive_operation_results") or []
        expected = [step["operation_id"] for step in plan]
        if [op.get("operation_id") for op in ops] != expected:
            raise RuntimeError(f"{name}: incomplete Micro-Extend operation mapping {ops}")
    return {"name": name, "elapsed_s": elapsed, "completion_tokens": len(ids),
            "effective_output_tps": len(ids) / elapsed,
            "tpot_ms": elapsed * 1000 / max(1, len(ids) - 1),
            "rid": payload.get("rid"), "output_ids": ids}


def run_group(port, directory, prefix, *, cognitive, tokens, concurrent, operation="append"):
    if not concurrent:
        return [run_one(port, directory, f"{prefix}-rid{i}", cognitive=cognitive, tokens=tokens,
                        operation=operation)
                for i in (1, 2)]
    # Drive two SDK subprocesses at once, each timing its complete request.
    started = time.perf_counter()
    cmds = []
    for i in (1, 2):
        result = directory / f"{prefix}-rid{i}.json"
        plan = make_plan(tokens, operation)
        cmd = [str(ISOLATED), str(SDK), "--base-url", f"http://127.0.0.1:{port}/v1",
               "--timeout", "300", "--output", str(result), "--scenario", "success",
               "--max-tokens", str(tokens), "--final-after-output-tokens", str(tokens), "--minimal-prompt"]
        if not cognitive:
            raise RuntimeError("concurrent pure-Decode rows are not used in this timing design")
        cmd += ["--plan-json", json.dumps(plan)]
        cmds.append((i, result, time.perf_counter(), subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    answers = []
    for i, result, t0, proc in cmds:
        output, _ = proc.communicate(timeout=360)
        if proc.returncode:
            raise RuntimeError(f"{prefix}-rid{i} failed ({proc.returncode}): {output[-4000:]}")
        payload = json.loads(result.read_text())
        ids = payload.get("response_token_ids") or []
        elapsed = time.perf_counter() - t0
        if payload.get("finish_reason") != "length" or len(ids) != tokens:
            raise RuntimeError(f"{prefix}-rid{i}: incomplete response {payload}")
        ops = payload.get("cognitive_operation_results") or []
        if [op.get("operation_id") for op in ops] != [step["operation_id"] for step in plan]:
            raise RuntimeError(f"{prefix}-rid{i}: incomplete Micro-Extend operation mapping {ops}")
        answers.append({"name": f"{prefix}-rid{i}", "elapsed_s": elapsed,
                        "completion_tokens": len(ids), "effective_output_tps": len(ids)/elapsed,
                        "tpot_ms": elapsed*1000/max(1,len(ids)-1), "rid": payload.get("rid"),
                        "output_ids": ids})
    return answers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=31777)
    p.add_argument("--output", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--operation-latencies", help="transaction JSONL with operation_latency_ms evidence")
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    rows = []
    # Round-robin modes reduce simple thermal/cache order bias; all conditions share this one V100 server.
    modes = [("pure_decode", False), ("serial_micro_extend", True), ("batched_micro_extend", True)]
    operations = ["append", "probe", "candidate", "sequence"]
    for repeat in range(a.repeats):
        for mode, cognitive in modes:
            mode_started = time.perf_counter()
            operation_rows = []
            for operation in (operations if cognitive else ["append"]):
                result = run_group(a.port, out, f"{mode}-{operation}-r{repeat}", cognitive=cognitive,
                                   tokens=a.tokens, concurrent=(mode == "batched_micro_extend"),
                                   operation=operation)
                if mode == "batched_micro_extend" and len({tuple(x["output_ids"]) for x in result}) != 1:
                    raise RuntimeError("concurrent pair output IDs differ")
                operation_rows.extend(result)
            rows.append({"repeat": repeat, "mode": mode, "operation": operation if cognitive else "decode",
                         "requests": operation_rows,
                         "pair_wall_s": time.perf_counter() - mode_started})
    summary = {}
    for mode, _ in modes:
        selected = [x for x in rows if x["mode"] == mode]
        request_latencies = [r["elapsed_s"] for x in selected for r in x["requests"]]
        pair_tps = [sum(r["completion_tokens"] for r in x["requests"])/x["pair_wall_s"] for x in selected]
        tpot = [r["tpot_ms"] for x in selected for r in x["requests"]]
        summary[mode] = {"n_requests": len(request_latencies), "request_latency_p50_s": statistics.median(request_latencies),
                         "request_latency_p95_s": sorted(request_latencies)[max(0, int(.95*len(request_latencies)+.999)-1)],
                         "effective_output_tps_pair_median": statistics.median(pair_tps),
                         "tpot_ms_median": statistics.median(tpot),
                         "probe_p95_ms": None if not mode.endswith("micro_extend") else "requires per-operation scheduler timing instrumentation"}
    report = {"host": "v100-svr1", "port": a.port, "repeats": a.repeats, "tokens_each": a.tokens,
              "timing_method": "per-mode wall elapsed across all four operation groups; includes prompt prefill and serialization",
              "rows": rows, "summary": summary,
              "natural_trigger_distribution": "not measured by this forced-plan harness"}
    if a.operation_latencies:
        events = [json.loads(line) for line in Path(a.operation_latencies).read_text().splitlines() if line.strip()]
        completed = [x for x in events if x.get("decision") in {"commit", "discard"} and x.get("snapshot_stage") in {"after_transfer", "after_cleanup"} and x.get("operation_latency_ms") is not None]
        values = [x["operation_latency_ms"] for x in completed]
        if values:
            report["operation_latency_ms"] = {
                "completed_transactions": len(values),
                "p50": statistics.median(values),
                "p95": sorted(values)[max(0, int(.95 * len(values) + .999) - 1)],
                "by_mode_p95": {
                    op: sorted(x["operation_latency_ms"] for x in completed if x.get("mode") == mode)[max(0, int(.95 * sum(x.get("mode") == mode for x in completed) + .999) - 1)]
                    for op, mode in (("append", "append"), ("probe", "transient_probe"), ("sequence_score", "sequence_score"))
                    if any(x.get("mode") == mode for x in completed)
                },
                "definition": "from pending decision snapshot to terminal Commit/Discard cleanup snapshot; includes orchestration/readout and decision hold"
            }
    (out/"perf-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
