#!/usr/bin/env python3
"""Capacity-scaled synthetic A/B/C Micro-Extend performance runs.

A: ordinary Decode. B/C: identical concurrently submitted requests and Probe
plans; B forces Micro-Extend group size 1 and C allows opportunistic grouping.
This is a controlled synthetic workload, not production traffic.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
PLAIN = ROOT / "experiments/E067-v1.0-v100-compat/tools/e067_plain_decode_client.py"


def operation_plan(rid: int, trigger: int, tokens: int) -> list[dict]:
    return [
        {
            "after_output_tokens": at,
            "mode": "transient_probe",
            "token_ids": [103],
            "candidate_token_ids": [104, 105],
            "operation_id": f"cap{rid}-probe-{at}",
        }
        for at in range(trigger, tokens, 32)
    ]


def request_command(args, mode, repeat, rid, phase, output):
    rid_name = f"e067-cap{args.capacity}-{mode}-r{repeat}-rid{rid}"
    common = ["--base-url", f"http://127.0.0.1:{args.port}/v1", "--timeout", "600", "--output", str(output)]
    if mode == "A_decode":
        return [str(RUNNER), str(PLAIN), *common, "--tokens", str(args.tokens)]
    plan = operation_plan(rid, phase, args.tokens)
    return [
        str(RUNNER), str(SDK), *common, "--scenario", "success", "--plan-json", json.dumps(plan),
        "--max-tokens", str(args.tokens), "--final-after-output-tokens", str(args.tokens),
        "--minimal-prompt", "--rid", rid_name,
    ]


def run_case(args, root, mode, repeat, phases):
    root.mkdir(parents=True, exist_ok=True)
    targets_path = Path(args.targets)
    arm_path = Path(args.arm)
    capture_path = Path(args.capture)
    capture_path.unlink(missing_ok=True)

    procs = []
    start = time.perf_counter()
    launch_gate = root / "launch.gate"
    ready_dir = root / "ready"
    ready_dir.mkdir(exist_ok=True)
    launch_gate.unlink(missing_ok=True)
    for rid in range(1, args.capacity + 1):
        phase = phases[rid - 1]
        output = root / f"rid{rid}.json"
        cmd = request_command(args, mode, repeat, rid, phase, output)
        if mode != "A_decode":
            cmd += ["--barrier-file", str(launch_gate), "--ready-file", str(ready_dir / f"rid{rid}.ready")]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append((rid, phase, output, proc, time.perf_counter()))
    if mode != "A_decode":
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and len(list(ready_dir.glob("*.ready"))) < args.capacity:
            if any(proc.poll() is not None for _, _, _, proc, _ in procs):
                break
            time.sleep(0.05)
        if len(list(ready_dir.glob("*.ready"))) != args.capacity:
            raise RuntimeError(f"not all {args.capacity} {mode} clients reached the launch barrier")
        target_rids = [str((ready_dir / f"rid{i}.ready").read_text()).strip() for i in range(1, args.capacity + 1)]
        targets_path.write_text("\n".join(target_rids) + "\n")
        arm_path.touch()
        time.sleep(0.25)
        launch_gate.touch()
    else:
        target_rids = []
        targets_path.write_text("\n")
        arm_path.unlink(missing_ok=True)
    requests = []
    for rid, phase, output, proc, request_start in procs:
        if proc is not None:
            stdout, _ = proc.communicate(timeout=900)
            if proc.returncode:
                raise RuntimeError(f"{mode} RID {rid} failed: {stdout[-3000:]}")
        data = json.loads(output.read_text())
        tokens = data.get("response_token_ids") or []
        if data.get("finish_reason") != "length" or len(tokens) != args.tokens:
            raise RuntimeError(f"incomplete response {mode} RID {rid}: {data.get('finish_reason')} {len(tokens)}")
        expected = [x["operation_id"] for x in operation_plan(rid, phase, args.tokens)]
        actual = [x.get("operation_id") for x in (data.get("cognitive_operation_results") or [])]
        if mode != "A_decode" and actual != expected:
            raise RuntimeError(f"operation mapping mismatch RID {rid}: expected {expected}, got {actual}")
        requests.append({
            "rid_index": rid,
            "rid": f"e067-cap{args.capacity}-{args.mode}-r{repeat}-rid{rid}" if mode != "A_decode" else None,
            "elapsed_s": time.perf_counter() - request_start,
            "output_tokens": len(tokens),
            "finish_reason": data.get("finish_reason"),
            "operation_ids": actual,
            "operation_count": len(actual),
            "usage_consistent": data.get("usage_consistent_with_response_token_ids"),
        })
    forwards = []
    if capture_path.exists():
        forwards = [json.loads(line) for line in capture_path.read_text().splitlines() if line.strip()]
    expected_targets = set(target_rids)
    if any(not set(row.get("rids", [])).issubset(expected_targets) for row in forwards):
        raise RuntimeError("ForwardObserver captured unrelated RIDs")
    wall = time.perf_counter() - start
    return {
        "repeat": repeat,
        "mode": mode,
        "phase_by_rid": phases if mode != "A_decode" else None,
        "requests": requests,
        "completed_operation_count": sum(x["operation_count"] for x in requests),
        "completed_output_tokens": sum(x["output_tokens"] for x in requests),
        "wall_s": wall,
        "paired_output_tps": sum(x["output_tokens"] for x in requests) / wall,
        "observer_forward_count": len(forwards),
        "forward_kind_counts": {
            kind: sum(x.get("forward_kind") == kind for x in forwards)
            for kind in sorted({x.get("forward_kind", "unknown") for x in forwards})
        },
        "forward_batch_sizes": {
            kind: {
                str(n): sum(x.get("forward_kind") == kind and int(x["batch_size"]) == n for x in forwards)
                for n in sorted({int(x["batch_size"]) for x in forwards if x.get("forward_kind") == kind})
            }
            for kind in sorted({x.get("forward_kind", "unknown") for x in forwards})
        },
        "forwards": forwards,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capacity", type=int, choices=(2, 8, 32), required=True)
    p.add_argument("--pattern", choices=("sync", "stagger"), required=True)
    p.add_argument("--mode", choices=("A_decode", "B_batch1", "C_batch"), required=True)
    p.add_argument("--port", type=int, default=31777)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup-repeats", type=int, default=1)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--max-mamba-cache-size", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tx", required=True)
    p.add_argument("--capture", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--arm", required=True)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in range(-args.warmup_repeats, args.repeats):
        if args.pattern == "sync":
            phases = [8] * args.capacity
        else:
            # Spread arrivals across the decode window; intentionally synthetic.
            phases = [4 + ((i * 7 + max(repeat, 0) * 3) % 28) for i in range(args.capacity)]
        row = run_case(
            args,
            root / (f"warmup{repeat + args.warmup_repeats}-{args.mode}" if repeat < 0 else f"repeat{repeat}-{args.mode}"),
            args.mode,
            repeat,
            phases,
        )
        if repeat >= 0:
            rows.append(row)
    tx_path = Path(args.tx)
    tx_rows = [json.loads(line) for line in tx_path.read_text().splitlines() if line.strip()] if tx_path.exists() else []
    expected_operations = {
        (request.get("rid"), operation_id)
        for row in rows
        for request in row["requests"]
        if request.get("rid")
        for operation_id in request.get("operation_ids", ())
    }
    terminal = {}
    for event in tx_rows:
        key = (event.get("rid"), event.get("operation_id"))
        if (
            event.get("decision") == "discard"
            and event.get("snapshot_stage") == "after_cleanup"
            and key in expected_operations
        ):
            terminal[key] = event
    probes = [x for x in terminal.values() if x.get("mode") == "transient_probe"]
    probe_latency_by_mode = {}
    for event in probes:
        rid = str(event.get("rid", ""))
        mode = "A_decode" if "A_decode" in rid else "B_batch1" if "B_batch1" in rid else "C_batch" if "C_batch" in rid else "unclassified"
        bucket = probe_latency_by_mode.setdefault(mode, {"per_rid": {}, "operation_latency_ms": [], "forward_latency_ms": []})
        rid_bucket = bucket["per_rid"].setdefault(rid, {"operation_latency_ms": [], "forward_latency_ms": []})
        for key in ("operation_latency_ms", "forward_latency_ms"):
            value = event.get(key)
            if value is not None:
                bucket[key].append(float(value))
                rid_bucket[key].append(float(value))
    for bucket in probe_latency_by_mode.values():
        for values in bucket["per_rid"].values():
            values["operation_latency_ms_median"] = statistics.median(values["operation_latency_ms"]) if values["operation_latency_ms"] else None
            values["forward_latency_ms_median"] = statistics.median(values["forward_latency_ms"]) if values["forward_latency_ms"] else None
    summary = {}
    for mode in (args.mode,):
        group = [x for x in rows if x["mode"] == mode]
        reqs = [r for row in group for r in row["requests"]]
        summary[mode] = {
            "median_paired_output_tps": statistics.median(x["paired_output_tps"] for x in group),
            "median_request_tpot_ms": statistics.median(r["elapsed_s"] * 1000 / max(r["output_tokens"] - 1, 1) for r in reqs),
            "completed_operation_count": sum(x["completed_operation_count"] for x in group),
            "completed_output_tokens": sum(x["completed_output_tokens"] for x in group),
            "observer_forwards": sum(x["observer_forward_count"] for x in group),
            "batch_size_histogram": {
                kind: {
                    str(n): sum(v for row in group for k, v in row["forward_batch_sizes"].get(kind, {}).items() if int(k) == n)
                    for n in sorted({int(k) for row in group for k in row["forward_batch_sizes"].get(kind, {})})
                }
                for kind in sorted({kind for row in group for kind in row["forward_batch_sizes"]})
            },
        }
    report = {
        "workload": "synthetic controlled workload; not production traffic",
        "host": "v100-svr1", "capacity": args.capacity, "pattern": args.pattern,
        "tokens_per_request": args.tokens, "repeats": args.repeats,
        "configuration": {"page_size": 256, "dtype": "float16", "non_overlap": True, "radix_disabled": True, "pp_size": 1, "strict_busy": True, "max_running_requests": args.capacity, "max_mamba_cache_size": args.max_mamba_cache_size},
        "configured_micro_extend_max_batch_size": 0 if args.mode == "A_decode" else (1 if args.mode == "B_batch1" else args.max_batch_size),
        "rid_identity_prefix": f"e067-cap{args.capacity}-{args.mode}-",
        "batch_size_control": "All requests launch concurrently. B and C require separate identical server runs with SGLANG_TEST_MICRO_EXTEND_MAX_BATCH_SIZE=1 and the chosen max batch size, respectively; pass --mode B_batch1/C_batch and preserve the same capacity/pattern/repeats.",
        "warmup_repeats": args.warmup_repeats,
        "client_wall_definition": "subprocess start to all client response JSON completion; includes prompt prefill, HTTP/submit wait, decode, transaction waits and response serialization",
        "paired_tps_definition": "total output tokens across C requests / paired wall from first launch until all C responses complete",
        "tpot_definition": "per-request elapsed_s*1000/(output_tokens-1), where elapsed_s is subprocess wall latency",
        "forward_latency_definition": "transaction forward start immediately before worker.forward_batch_generation to after result.copy_done.synchronize() and torch.cuda.synchronize(); includes host dispatch and host sync, not pure GPU kernel time",
        "operation_latency_definition": "transaction forward start to the after_cleanup evidence snapshot taken after reservation.release(); includes forward, readout, decision and reservation release, excludes final sampling-state release and tx.discard()",
        "probe_count": len(probes),
        "probe_forward_ms_median": statistics.median([x["forward_latency_ms"] for x in probes]) if probes else None,
        "probe_operation_ms_p95": sorted([x["operation_latency_ms"] for x in probes])[max(0, math.ceil(.95 * len(probes)) - 1)] if probes else None,
        "probe_latency_by_mode_and_rid": probe_latency_by_mode,
        "summary": summary, "rows": rows,
        "raw_transaction_log": str(tx_path), "raw_forward_capture": args.capture,
    }
    (root / "capacity-perf-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in {"rows"}}, indent=2))

if __name__ == "__main__":
    main()
