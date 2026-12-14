#!/usr/bin/env python3
"""Run two paused main Req holders with two simultaneous transaction holders."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
OUTPUT = Path(os.environ.get("E067_OUTPUT_DIR", "/data/tmp/e067-capacity-pair"))
OUTPUT.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("E067_PORT", "31777"))
CAPTURE_FILE = Path(os.environ.get("E067_BATCH_FORWARD_CAPTURE_FILE", "/var/tmp/e067-batch-forward.jsonl"))
ARM_FILE = Path(os.environ.get("E067_BATCH_FORWARD_ARM_FILE", "/var/tmp/e067-arm"))
TX_FILE = Path(os.environ.get("SGLANG_E066_TX_EVIDENCE_FILE", "/var/tmp/e067-capacity2-tx.jsonl"))


def start(index: int, barrier: Path, operation_id: str):
    name = f"rid{index}"
    plan = [{
        "after_output_tokens": 2,
        "mode": "append",
        "token_ids": [101, 102],
        "operation_id": operation_id,
    }]
    command = [
        str(ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"),
        str(SDK), "--base-url", f"http://127.0.0.1:{PORT}/v1",
        "--timeout", "300", "--output", str(OUTPUT / f"{name}-{OUTPUT.name}.json"),
        "--scenario", "success", "--plan-json", json.dumps(plan),
        "--max-tokens", "8", "--final-after-output-tokens", "8",
        *( ["--hold-pending-ms", "30000"] if index <= 2 else []),
        "--minimal-prompt", "--barrier-file", str(barrier),
        "--ready-file", str(OUTPUT / f"{name}-{OUTPUT.name}.ready"),
    ]
    return subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def wait_ready(indices, barrier, operation_id, timeout=120, capture_forward=False):
    for index in indices:
        (OUTPUT / f"rid{index}-{OUTPUT.name}.ready").unlink(missing_ok=True)
    procs = [start(i, barrier, operation_id) for i in indices]
    deadline = time.monotonic() + timeout
    ready_files = [OUTPUT / f"rid{i}-{OUTPUT.name}.ready" for i in indices]
    while time.monotonic() < deadline and not all(p.exists() for p in ready_files):
        if any(p.poll() is not None for p in procs):
            break
        time.sleep(.05)
    ready = all(p.exists() for p in ready_files)
    if ready and capture_forward:
        observer_targets = Path(os.environ.get(
            "E067_BATCH_FORWARD_TARGET_RIDS_FILE", "/var/tmp/e067-batch-target-rids.txt"
        ))
        observer_targets.write_text("\n".join(p.read_text().strip() for p in ready_files) + "\n")
        ARM_FILE.touch()
    barrier.write_text("release")
    return procs, ready


def wait_decisions(operation_id, count, timeout=180, hold_pending=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = []
        if TX_FILE.exists():
            for line in TX_FILE.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("operation_id") == operation_id and row.get("decision") in {"commit", "pending"}:
                    rows.append(row)
        if len({row.get("rid") for row in rows}) >= count:
            if hold_pending:
                pending = {
                    row.get("rid") for row in rows
                    if row.get("decision") == "pending" and row.get("snapshot_stage") == "decision"
                }
                if len(pending) >= count:
                    return rows
            else:
                return rows
        time.sleep(.05)
    raise TimeoutError(f"timed out waiting for {count} {operation_id} decisions")


barrier_live = OUTPUT / "live.barrier"
barrier_tx = OUTPUT / "tx.barrier"
run_id = OUTPUT.name
live_operation = f"live-warmup-{run_id}"
tx_operation = f"append-capacity-pair-{run_id}"
procs_live, ready_live = wait_ready([1, 2], barrier_live, live_operation)
if not ready_live:
    raise RuntimeError("main Req RIDs did not reach the submission barrier")
live_pending = wait_decisions(live_operation, 2, hold_pending=True)
if len({row.get("rid") for row in live_pending if row.get("decision") == "pending" and row.get("snapshot_stage") == "decision"}) != 2:
    raise RuntimeError("main Req holders did not both reach paused pending ownership")
# Main RIDs remain paused, preserving their row and Mamba ownership. Admit the
# two transaction RIDs only after both main rows are observably pending.
procs_tx, ready_tx = wait_ready([3, 4], barrier_tx, tx_operation, capture_forward=True)
if not ready_tx:
    raise RuntimeError("transaction RIDs did not reach the submission barrier")
decision_rows = wait_decisions(tx_operation, 2)
pending_rids = {
    row.get("rid") for row in decision_rows
    if row.get("decision") == "pending" and row.get("snapshot_stage") == "decision"
}
if len(pending_rids) != 2:
    raise RuntimeError(f"expected two independent pending transaction RIDs, got {pending_rids}")
if not CAPTURE_FILE.exists() or not CAPTURE_FILE.stat().st_size:
    raise RuntimeError("ForwardObserver did not capture the requested transaction batch")
procs = procs_live + procs_tx
for p in procs:
    out, _ = p.communicate(timeout=360)
    print(out, flush=True)
if any(p.returncode for p in procs):
    raise SystemExit(1)
ready = ready_live and ready_tx

results = [json.loads((OUTPUT / f"rid{i}-{OUTPUT.name}.json").read_text()) for i in range(1, 5)]
for item in results:
    if item.get("finish_reason") != "length" or not item.get("usage_consistent_with_response_token_ids"):
        raise RuntimeError(f"invalid SDK result: {item}")

health = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status
with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10) as response:
    metrics = response.read().decode()
metric_names = (
    "sglang:token_usage{", "sglang:full_token_usage{",
    "sglang:window_token_usage{", "sglang:swa_token_usage{",
    "sglang:mamba_usage{",
)
idle_metrics = [
    line for line in metrics.splitlines()
    if line.startswith(metric_names) and line.rsplit(" ", 1)[-1] == "0.0"
]
if len(idle_metrics) < len(metric_names):
    raise RuntimeError(f"post-pair idle pool usage did not return to zero: {idle_metrics}")
(OUTPUT / "idle-metrics.prom").write_text(metrics)
print(json.dumps({"ready": ready, "health_status": health,
                  "forward_capture": str(CAPTURE_FILE),
                  "idle_pool_usage_zero": True,
                  "idle_metrics": idle_metrics,
                  "rids": [x.get("rid") for x in results],
                  "finish_reasons": [x.get("finish_reason") for x in results]}, indent=2))
