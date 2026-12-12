#!/usr/bin/env python3
"""Run one real page-boundary Commit, then observe the same Req's normal Decode."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
PORT = int(os.environ.get("E067_PORT", "31767"))
OUT = Path(os.environ.get("E067_COMMIT_DECODE_DIR", "/data/tmp/e067-commit-resumed-decode"))
OUT.mkdir(parents=True, exist_ok=True)
RID_FILE = OUT / "rid.txt"
TX_FILE = Path(os.environ.get("SGLANG_E066_TX_EVIDENCE_FILE", OUT / "transactions.jsonl"))
CAPTURE_FILE = OUT / "decode-capture.json"
ARM_FILE = OUT / "capture-armed"
SDK_FILE = OUT / "sdk-result.json"
PROMPT = "x " * 190
PLAN = [{
    "after_output_tokens": 255,
    "mode": "append",
    "token_ids": [101, 102, 103, 104, 105],
    "operation_id": "e067-final-page-boundary-append",
}]


def wait_health():
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise TimeoutError("strict BUSY E067 candidate service failed to become healthy")


def main():
    wait_health()
    env = os.environ.copy()
    env.update({
        "SGLANG_E066_TX_EVIDENCE_FILE": str(TX_FILE),
        "M01_SESSION_BOUNDARY_PROBE_DIR": str(
            ROOT / "experiments/E067-v1.0-v100-compat/tools/forward_observer_capture"
        ),
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "E067_FORWARD_CAPTURE_RID_FILE": str(RID_FILE),
        "E067_FORWARD_CAPTURE_OUTPUT": str(CAPTURE_FILE),
        "E067_FORWARD_CAPTURE_ARM_FILE": str(ARM_FILE),
        "E067_FORWARD_CAPTURE_ARM_FILE": str(ARM_FILE),
    })
    cmd = [
        str(RUN), str(SDK), "--base-url", f"http://127.0.0.1:{PORT}/v1",
        "--timeout", "1200", "--output", str(SDK_FILE), "--scenario", "success",
        "--rid-file", str(RID_FILE), "--plan-json", json.dumps(PLAN),
        "--max-tokens", "256", "--final-after-output-tokens", "256",
        "--user-text", PROMPT,
    ]
    RID_FILE.unlink(missing_ok=True)
    CAPTURE_FILE.unlink(missing_ok=True)
    ARM_FILE.unlink(missing_ok=True)
    with (OUT / "sdk-run.log").open("w") as log:
        process = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if RID_FILE.exists() and RID_FILE.stat().st_size:
                ARM_FILE.touch()
                break
            if process.poll() is not None:
                raise RuntimeError(f"SDK process exited early with status {process.returncode}")
            time.sleep(0.02)
        else:
            process.terminate()
            raise TimeoutError("SDK did not publish its target RID")
        return_code = process.wait(timeout=1200)
        if return_code:
            raise subprocess.CalledProcessError(return_code, cmd)
    sdk = json.loads(SDK_FILE.read_text())
    if sdk.get("error") or sdk.get("finish_reason") != "length":
        raise RuntimeError(f"transaction SDK did not finish normally: {sdk}")
    if not CAPTURE_FILE.exists():
        raise RuntimeError("ForwardObserver did not capture the resumed Decode")
    capture = json.loads(CAPTURE_FILE.read_text())
    txs = [json.loads(line) for line in TX_FILE.read_text().splitlines() if line.strip()]
    matching = [row for row in txs if row.get("rid") == sdk["rid"]]
    append_rows = [row for row in matching if row.get("operation_id") == PLAN[0]["operation_id"]]
    pending = next((row for row in append_rows if row.get("decision") == "pending"), None)
    committed = next((row for row in append_rows if row.get("decision") == "commit" and row.get("snapshot_stage") == "after_transfer"), None)
    if pending is None or committed is None:
        raise RuntimeError("same RID transaction evidence lacks pending or post-transfer Commit record")
    if pending.get("forward_span") != [4349, 4355] or committed.get("req_kv_committed_len") != 4355:
        raise RuntimeError(f"unexpected Commit span/length: {pending.get('forward_span')}, {committed.get('req_kv_committed_len')}")
    if sdk["rid"] != capture["rid"]:
        raise RuntimeError("observer capture and SDK response RID differ")
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10) as response:
        metrics_text = response.read().decode()
    metric_names = (
        "sglang:token_usage{",
        "sglang:full_token_usage{",
        "sglang:window_token_usage{",
        "sglang:swa_token_usage{",
        "sglang:mamba_usage{",
    )
    idle_metrics = [
        line for line in metrics_text.splitlines()
        if line.startswith(metric_names) and line.rsplit(" ", 1)[-1] == "0.0"
    ]
    if len(idle_metrics) < len(metric_names):
        raise RuntimeError(f"post-request idle metrics did not all return to zero: {idle_metrics}")
    (OUT / "idle-metrics.prom").write_text(metrics_text)
    print(json.dumps({
        "rid": sdk["rid"],
        "operation_id": PLAN[0]["operation_id"],
        "forward_span": pending["forward_span"],
        "committed_len": committed["req_kv_committed_len"],
        "decode_capture": str(CAPTURE_FILE),
        "capture_mode": capture["forward_mode"],
        "capture_position": capture["positions"],
        "capture_pending_token": capture["pending_token_id"],
        "sdk_result": str(SDK_FILE),
        "transaction_log": str(TX_FILE),
        "idle_metrics_file": str(OUT / "idle-metrics.prom"),
        "idle_pool_usage_zero": True,
        "output_directory": str(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
