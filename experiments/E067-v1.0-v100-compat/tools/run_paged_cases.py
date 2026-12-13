#!/usr/bin/env python3
"""Run E067 paging cases through the accepted E068 SDK harness."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
OUT = Path(__import__("os").environ.get("E067_OUTPUT_DIR", "/data/tmp/e067-latest"))
OUT.mkdir(parents=True, exist_ok=True)
PORT = int(__import__("os").environ.get("E067_PORT", "31767"))
# Abort drivers must poll the same append-only evidence file used by the already
# running scheduler. A child-process environment override cannot retarget the
# server's file descriptor and otherwise leaves pending-abort polling blind.
TX_EVIDENCE = Path(
    __import__("os").environ.get(
        "E067_SERVER_TX_EVIDENCE_FILE",
        __import__("os").environ.get(
            "SGLANG_E066_TX_EVIDENCE_FILE", "/var/tmp/e067-paged-tx-evidence.jsonl"
        ),
    )
)


def wait_health():
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise RuntimeError("paged service failed to become healthy")


def run(name, plan, *, minimal=False, user_text=None, hold_ms=0, abort=False):
    tx = TX_EVIDENCE
    result = OUT / f"{name}-sdk.json"
    cmd = [
        str(ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"),
        str(SDK), "--base-url", f"http://127.0.0.1:{PORT}/v1",
        "--timeout", "900", "--output", str(result), "--scenario", "success",
        "--plan-json", json.dumps(plan), "--max-tokens", "24",
        "--final-after-output-tokens", "24",
    ]
    if minimal:
        cmd.append("--minimal-prompt")
    if user_text is not None:
        cmd += ["--user-text", user_text]
    if abort:
        cmd += ["--pending-double-abort", "--hold-pending-ms", str(hold_ms)]
    env = __import__("os").environ.copy()
    env["SGLANG_E066_TX_EVIDENCE_FILE"] = str(tx)
    print("RUN", name, flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    payload = json.loads(result.read_text())
    if payload.get("error"):
        raise RuntimeError(f"{name} SDK error: {payload['error']}")
    return payload


wait_health()
# Token boundary cases: prefix length before initial pending token is exactly
# prefix_len; both page-tail borrowing and allocation of the next page are tested.
standard = [
    {"after_output_tokens": 2, "mode": "append", "token_ids": [101, 102], "operation_id": "append-cross-page"},
    {"after_output_tokens": 4, "mode": "transient_probe", "token_ids": [103], "candidate_token_ids": [104, 105], "operation_id": "probe-page"},
    {"after_output_tokens": 6, "mode": "sequence_score", "score_kind": "candidate", "token_ids": [108, 109], "candidate_token_ids": [104, 105], "operation_id": "candidate-page"},
    {"after_output_tokens": 8, "mode": "sequence_score", "token_ids": [106, 107], "score_positions": [0, 1], "operation_id": "sequence-page"},
    {"after_output_tokens": 10, "mode": "append", "token_ids": [110, 111], "operation_id": "append-repeat-page"},
]
page_boundary = [{
    "after_output_tokens": 2,
    "mode": "append",
    "token_ids": [101, 102],
    "operation_id": "append-cross-page",
}]
run("e067-short", standard, minimal=True)

# The actual system+user chat template yields 4,095 prompt IDs for this
# payload; the first pending decode token brings the committed prefix to 4,096,
# so the 3-token transaction allocates the next FULL page.
run("e067-page-boundary", page_boundary, user_text="x " * 190)

# Long prompt reaches a later SWA frontier; successive Probe discard and Append
# commit verify mapping restoration/ownership through page-boundary crossings.
run("e067-window", standard, minimal=True, user_text="x " * 500)

# Force live pending state long enough for the real authenticated Abort path.
run("e067-pending-abort", standard, minimal=True, hold_ms=5000, abort=True)
# Cross the first FULL page while borrowing the old partial tail. Abort only
# after native Micro-Extend has installed a live reservation.
abort_prefix = [
    {"after_output_tokens": 2, "mode": "append", "token_ids": [101, 102], "operation_id": "abort-prefix"},
    {"after_output_tokens": 4, "mode": "append", "token_ids": [103, 104], "operation_id": "abort-align"},
]
# Use a prefix aligned so the append borrows the live tail page and allocates a new one.
run("e067-abort-borrowed-tail", abort_prefix, minimal=True, hold_ms=5000, abort=True)
print("ALL_SDK_CASES_COMPLETED", flush=True)
