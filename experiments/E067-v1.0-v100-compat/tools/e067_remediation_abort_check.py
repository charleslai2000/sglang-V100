#!/usr/bin/env python3
"""Verify post-transaction Decode capture and Abort/peer isolation on V100.

The server must be started with a positive SGLANG_E066_HOLD_PENDING_MS so the
grouped transactions remain pending long enough for the targeted AbortReq.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"


def _get_metrics(port: int) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
        return r.read().decode()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=31777)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--tx", required=True)
    p.add_argument("--capture", required=True)
    p.add_argument("--decode-dir", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--tokens", type=int, default=24)
    p.add_argument("--timeout", type=int, default=300)
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = out.name
    decode_dir = Path(args.decode_dir)
    decode_dir.mkdir(parents=True, exist_ok=True)
    target = Path(args.targets)
    arm = Path(args.arm)
    rids = [f"{run_id}-abort-rid{i}" for i in (1, 2)]
    operations = [f"{rid}-probe" for rid in rids]
    for name in ("barrier",):
        (out / name).unlink(missing_ok=True)
    barrier = out / "submit.barrier"
    env = os.environ.copy()
    env["SGLANG_E066_TX_EVIDENCE_FILE"] = str(args.tx)
    procs = []
    for index, (rid, op_id) in enumerate(zip(rids, operations), start=1):
        ready = out / f"rid{index}.ready"
        ready.unlink(missing_ok=True)
        (decode_dir / f"{rid}.json").unlink(missing_ok=True)
        plan = [{
            "after_output_tokens": 2,
            "mode": "transient_probe",
            "token_ids": [103],
            "candidate_token_ids": [104, 105],
            "operation_id": op_id,
        }]
        cmd = [
            str(RUNNER), str(SDK),
            "--base-url", f"http://127.0.0.1:{args.port}/v1",
            "--timeout", str(args.timeout),
            "--output", str(out / f"rid{index}.json"),
            "--scenario", "success",
            "--plan-json", json.dumps(plan),
            "--max-tokens", str(args.tokens),
            "--final-after-output-tokens", str(args.tokens),
            "--minimal-prompt", "--rid", rid,
            "--barrier-file", str(barrier),
            "--ready-file", str(ready),
        ]
        if index == 1:
            cmd += ["--abort-after-pending"]
        procs.append((index, rid, subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )))
    deadline = time.monotonic() + args.timeout
    ready_files = [out / f"rid{i}.ready" for i in (1, 2)]
    while time.monotonic() < deadline and not all(f.exists() for f in ready_files):
        if any(proc.poll() is not None for _, _, proc in procs):
            break
        time.sleep(0.05)
    if not all(f.exists() for f in ready_files):
        raise RuntimeError("clients did not reach the submission barrier")
    target.write_text("\n".join(rids) + "\n")
    arm.touch()
    time.sleep(0.25)
    barrier.write_text("release")
    stdout_by_index = {}
    for index, rid, proc in procs:
        output, _ = proc.communicate(timeout=args.timeout + 60)
        stdout_by_index[index] = output
        if proc.returncode:
            raise RuntimeError(f"{rid} client failed: {output[-3000:]}")
    results = {
        index: json.loads((out / f"rid{index}.json").read_text())
        for index in (1, 2)
    }
    tx_events = [
        json.loads(line)
        for line in Path(args.tx).read_text().splitlines()
        if line.strip()
    ]
    our_tx = [
        row for row in tx_events
        if row.get("rid") in rids and row.get("operation_id") in operations
    ]
    forwards = [
        json.loads(line)
        for line in Path(args.capture).read_text().splitlines()
        if line.strip()
    ]
    our_forwards = [
        row for row in forwards
        if set(row.get("rids", ())).intersection(rids)
    ]
    grouped = [
        row for row in our_forwards
        if row.get("forward_kind") == "transaction"
        and row.get("batch_size") == 2
        and set(row.get("rids", ())) == set(rids)
    ]
    decode_files = sorted(p.name for p in decode_dir.glob("*.json"))
    peer_capture_path = decode_dir / f"{rids[1]}.json"
    peer_capture = json.loads(peer_capture_path.read_text()) if peer_capture_path.exists() else None
    aborted_capture_exists = (decode_dir / f"{rids[0]}.json").exists()

    aborted_events = [
        row for row in our_tx
        if row.get("rid") == rids[0] and row.get("decision") == "aborted"
    ]
    peer_discard_after_cleanup = [
        row for row in our_tx
        if row.get("rid") == rids[1]
        and row.get("decision") == "discard"
        and row.get("snapshot_stage") == "after_cleanup"
    ]
    metrics = _get_metrics(args.port)
    metric_names = (
        "sglang:token_usage{", "sglang:full_token_usage{",
        "sglang:window_token_usage{", "sglang:swa_token_usage{",
        "sglang:mamba_usage{",
    )
    zero_idle = {}
    for line in metrics.splitlines():
        if line.startswith(metric_names):
            name = line.split("{", 1)[0] + "{"
            zero_idle[name] = float(line.rsplit(" ", 1)[-1]) == 0.0
    checks = {
        "grouped_transaction_forward_size_2": bool(grouped),
        "aborted_finish_reason": results[1].get("finish_reason"),
        "aborted_response_token_ids_empty": not results[1].get("response_token_ids"),
        "aborted_operation_results_empty": not results[1].get("cognitive_operation_results"),
        "aborted_cleanup_order": (
            aborted_events[-1].get("abort_cleanup_order") if aborted_events else None
        ),
        "aborted_cleanup_before_retire": bool(
            aborted_events
            and any(
                row.get("snapshot_stage") == "after_cleanup"
                and row.get("abort_cleanup_order") == "reservation_cleanup_before_native_retire"
                for row in aborted_events
            )
        ),
        "peer_finish_reason": results[2].get("finish_reason"),
        "peer_output_token_count": len(results[2].get("response_token_ids") or []),
        "peer_operation_results": results[2].get("cognitive_operation_results"),
        "peer_discard_after_cleanup": bool(peer_discard_after_cleanup),
        "observer_decode_files": decode_files,
        "aborted_rid_absent_from_decode_capture": not aborted_capture_exists,
        "peer_decode_capture_present": peer_capture is not None,
        "peer_decode_runtime_phase": peer_capture.get("runtime_phase_at_observer") if peer_capture else None,
        "peer_decode_operation_seq": peer_capture.get("operation_seq_at_observer") if peer_capture else None,
        "peer_decode_is_resumed_after_transaction": bool(
            peer_capture
            and peer_capture.get("is_decode")
            and int(peer_capture.get("operation_seq_at_observer", 0)) >= 1
            and peer_capture.get("forward_input_ids") == [peer_capture.get("pending_token_id")]
            and peer_capture.get("pending_token_id")
            == int(peer_capture.get("output_ids", [])[-1])
            and list(peer_capture.get("output_ids", []))
            == [int(x) for x in results[2]["response_token_ids"][: len(peer_capture.get("output_ids", []))]]
        ),
        "strict_idle_metrics_zero": zero_idle,
    }
    passed = (
        checks["grouped_transaction_forward_size_2"]
        and checks["aborted_finish_reason"] == "abort"
        and checks["aborted_response_token_ids_empty"]
        and checks["aborted_operation_results_empty"]
        and checks["aborted_cleanup_before_retire"]
        and checks["peer_finish_reason"] == "length"
        and checks["peer_output_token_count"] == args.tokens
        and len(results[2].get("cognitive_operation_results") or []) == 1
        and checks["peer_discard_after_cleanup"]
        and checks["aborted_rid_absent_from_decode_capture"]
        and checks["peer_decode_capture_present"]
        and checks["peer_decode_runtime_phase"] == "DECODE"
        and checks["peer_decode_is_resumed_after_transaction"]
        and len(zero_idle) >= 5
        and all(zero_idle.values())
    )
    report = {
        "passed": bool(passed),
        "rids": rids,
        "tokens_requested": args.tokens,
        "pending_hold_ms_configuration_note": "server must be configured with positive SGLANG_E066_HOLD_PENDING_MS",
        "checks": checks,
        "raw_artifacts": {
            "sdk_results": [str(out / f"rid{i}.json") for i in (1, 2)],
            "transactions": str(args.tx),
            "forwards": str(args.capture),
            "decode_dir": str(decode_dir),
        },
        "idle_metrics": zero_idle,
    }
    (out / "abort-remediation-check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
