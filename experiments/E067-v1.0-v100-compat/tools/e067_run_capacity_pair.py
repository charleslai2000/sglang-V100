#!/usr/bin/env python3
"""Run a synchronized batch with two ordinary Live RIDs and two transaction RIDs."""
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
BARRIER = OUTPUT / "submit.barrier"
BARRIER.unlink(missing_ok=True)


def start(index: int):
    name = f"rid{index}"
    plan = [{
        "after_output_tokens": 2,
        "mode": "append",
        "token_ids": [101, 102],
        "operation_id": "append-capacity-pair",
    }]
    command = [
        str(ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"),
        str(SDK), "--base-url", f"http://127.0.0.1:{PORT}/v1",
        "--timeout", "300", "--output", str(OUTPUT / f"{name}.json"),
        "--scenario", "success", "--plan-json", json.dumps(plan),
        "--max-tokens", "128", "--final-after-output-tokens", "128",
        "--minimal-prompt", "--barrier-file", str(BARRIER),
        "--ready-file", str(OUTPUT / f"{name}.ready"),
    ]
    return subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


procs = [start(i) for i in range(1, 5)]
deadline = time.monotonic() + 120
while time.monotonic() < deadline and not all((OUTPUT / f"rid{i}.ready").exists() for i in range(1, 5)):
    if any(p.poll() is not None for p in procs):
        break
    time.sleep(.05)
ready = all((OUTPUT / f"rid{i}.ready").exists() for i in range(1, 5))
if ready:
    time.sleep(.5)
BARRIER.write_text("release")
for p in procs:
    out, _ = p.communicate(timeout=360)
    print(out, flush=True)
if not ready or any(p.returncode for p in procs):
    raise SystemExit(1)

results = [json.loads((OUTPUT / f"rid{i}.json").read_text()) for i in range(1, 5)]
for item in results:
    if item.get("finish_reason") != "length" or not item.get("usage_consistent_with_response_token_ids"):
        raise RuntimeError(f"invalid SDK result: {item}")

health = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status
print(json.dumps({"ready": ready, "health_status": health,
                  "rids": [x.get("rid") for x in results],
                  "finish_reasons": [x.get("finish_reason") for x in results]}, indent=2))
