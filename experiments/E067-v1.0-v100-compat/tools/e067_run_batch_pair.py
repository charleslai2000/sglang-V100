#!/usr/bin/env python3
"""Drive a same-boundary two-RID Micro-Extend batch on the local E067 server."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
OUTPUT = Path(os.environ.get("E067_OUTPUT_DIR", "/data/tmp/e067-batch-pair"))
OUTPUT.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("E067_PORT", "31767"))
BARRIER = OUTPUT / "submit.barrier"
BARRIER.unlink(missing_ok=True)
PLAN = json.dumps([
    {"after_output_tokens": 2, "mode": "append", "token_ids": [101, 102], "operation_id": "append-batch-pair"},
    {"after_output_tokens": 4, "mode": "transient_probe", "token_ids": [103], "candidate_token_ids": [104, 105], "operation_id": "probe-batch-pair"},
])


def start(index: int):
    name = f"rid{index}"
    command = [
        str(SDK), "--base-url", f"http://127.0.0.1:{PORT}/v1",
        "--timeout", "300", "--output", str(OUTPUT / f"{name}.json"),
        "--scenario", "success", "--plan-json", PLAN, "--max-tokens", "12",
        "--final-after-output-tokens", "12", "--minimal-prompt",
        "--barrier-file", str(BARRIER), "--ready-file", str(OUTPUT / f"{name}.ready"),
    ]
    runner = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
    command.insert(0, str(runner))
    return subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


procs = [start(1), start(2)]
deadline = time.monotonic() + 120
while time.monotonic() < deadline and not all((OUTPUT / f"rid{i}.ready").exists() for i in (1, 2)):
    if any(proc.poll() is not None for proc in procs):
        break
    time.sleep(0.05)
ready = all((OUTPUT / f"rid{i}.ready").exists() for i in (1, 2))
if ready:
    time.sleep(0.25)
BARRIER.write_text("release")
for proc in procs:
    out, _ = proc.communicate(timeout=360)
    print(out, flush=True)
if not ready or any(proc.returncode for proc in procs):
    raise SystemExit(1)

results = [json.loads((OUTPUT / f"rid{i}.json").read_text()) for i in (1, 2)]
for item in results:
    if item.get("finish_reason") != "length" or not item.get("usage_consistent_with_response_token_ids"):
        raise RuntimeError(f"malformed response for RID {item.get('rid')}: {item}")
    if item.get("response_token_ids", [])[:4] != [597, 4695, 101, 102]:
        raise RuntimeError(f"Append tokens absent from formal generation for {item['rid']}")
    operations = item.get("cognitive_operation_results") or []
    if [op.get("operation_id") for op in operations] != ["append-batch-pair", "probe-batch-pair"]:
        raise RuntimeError(f"missing or duplicated operation results for {item['rid']}: {operations}")
print(json.dumps({"ready": ready, "rids": [item["rid"] for item in results], "finish_reasons": [item["finish_reason"] for item in results], "outputs": [item["response_token_ids"] for item in results]}, indent=2))
