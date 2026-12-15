#!/usr/bin/env python3
"""Run current-candidate Pending Abort and peer recovery on one controlled V100 service."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
RUNNER = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SERVER = TOOLS / "run_paged_server.sh"
sys.path.insert(0, str(TOOLS))
from e067_dynamic_ab import _gpu_is_idle, _stop_server, _wait_ready  # noqa: E402


def main() -> int:
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-abort-" + uuid.uuid4().hex[:8]
    out = ROOT / "experiments/E067-v1.0-v100-compat/evidence/candidate-correctness" / run_id
    out.mkdir(parents=True, exist_ok=False)
    port = 31769
    tx, forwards = out / "transactions.jsonl", out / "forwards.jsonl"
    targets, arm, decode_dir = out / "targets.txt", out / "armed", out / "decodes"
    log_path = out / "server.log"
    env = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update({
        "E067_PORT": str(port), "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64", "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8", "E067_MAX_WAIT_STEPS": "16",
        "SGLANG_E066_HOLD_PENDING_MS": "5000",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(tx),
        "SGLANG_E068_SCORE_INPUTS_FILE": "/dev/null",
        "E067_BATCH_FORWARD_ARM_FILE": str(arm),
        "E067_BATCH_FORWARD_CAPTURE_FILE": str(forwards),
        "E067_BATCH_FORWARD_TARGET_RIDS_FILE": str(targets),
        "E067_BATCH_DECODE_CAPTURE_DIR": str(decode_dir),
    })
    arm.touch()
    proc = None
    try:
        _gpu_is_idle()
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                [str(SERVER)], cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            _wait_ready(proc, port, log_path, 600)
            run = subprocess.run([
                str(RUNNER), str(TOOLS / "e067_remediation_abort_check.py"),
                "--port", str(port), "--output-dir", str(out),
                "--tx", str(tx), "--capture", str(forwards),
                "--decode-dir", str(decode_dir), "--targets", str(targets),
                "--arm", str(arm), "--tokens", "24", "--timeout", "300",
            ], cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
               stderr=subprocess.STDOUT, timeout=600)
            (out / "abort-check.log").write_text(run.stdout)
            if run.returncode:
                raise RuntimeError(f"Pending Abort/peer check failed: {run.stdout[-4000:]}")
    except BaseException as exc:
        (out / "invalid.json").write_text(json.dumps({"run_id": run_id, "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        raise
    finally:
        if proc is not None:
            _stop_server(proc)
        _gpu_is_idle()
    report = json.loads((out / "abort-remediation-check.json").read_text())
    report["run_id"] = run_id
    print(json.dumps(report, indent=2))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
