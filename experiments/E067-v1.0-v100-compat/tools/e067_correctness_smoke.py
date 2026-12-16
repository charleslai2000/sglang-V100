#!/usr/bin/env python3
"""Run a bounded native grouped Probe/Append correctness pass on the V100."""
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
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-correct-" + uuid.uuid4().hex[:8]
    out_root = Path(os.environ.get(
        "E067_CORRECTNESS_OUTPUT_ROOT",
        ROOT / "experiments/E067-v1.0-v100-compat/evidence/candidate-correctness",
    ))
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    port = 31768
    seed = int(time.time()) % 1000000000
    rids = [f"e067-rand-{seed}-{i:03d}" for i in range(8)]
    plans = {}
    for i, rid in enumerate(rids):
        plans[rid] = [
            {
                "after_output_tokens": 2 + i // 2,
                "mode": "transient_probe",
                "token_ids": [101 + i, 201 + i] if i % 2 else [101 + i],
                "candidate_token_ids": [1001 + i, 1101 + i],
            },
            {
                "after_output_tokens": 12,
                "mode": "append",
                "token_ids": [301 + i, 401 + i],
            },
        ]
    plans_path = out / "plans.json"
    plans_path.write_text(json.dumps(plans, indent=2))
    targets = out / "targets.txt"
    targets.write_text("\n".join(rids) + "\n")
    arm = out / "armed"
    arm.touch()
    tx = out / "transactions.jsonl"
    forwards = out / "forwards.jsonl"
    decode_dir = out / "decodes"
    pool_snapshot = out / "pool-snapshot.json"
    log_path = out / "server.log"
    env = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update({
        "E067_PORT": str(port),
        "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64",
        "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8",
        "E067_MAX_WAIT_STEPS": "16",
        "SGLANG_E066_HOLD_PENDING_MS": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(tx),
        "SGLANG_E068_SCORE_INPUTS_FILE": "/dev/null",
        "E067_BATCH_FORWARD_ARM_FILE": str(arm),
        "E067_BATCH_FORWARD_CAPTURE_FILE": str(forwards),
        "E067_BATCH_FORWARD_TARGET_RIDS_FILE": str(targets),
        "E067_BATCH_DECODE_CAPTURE_DIR": str(decode_dir),
        "E067_POOL_SNAPSHOT_FILE": str(pool_snapshot),
        "SGLANG_RECORD_STEP_TIME": "1",
    })
    proc = None
    try:
        _gpu_is_idle()
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                [str(SERVER)], cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            _wait_ready(proc, port, log_path, 600)
            info = json.loads(subprocess.check_output([
                str(RUNNER), "-c",
                "import json,requests; s=requests.Session();s.trust_env=False;print(json.dumps(s.get('http://127.0.0.1:%d/server_info').json()))" % port,
            ], cwd=ROOT, env=env, text=True))
            cfg = info.get("server_args", info)
            expected = {
                "max_running_requests": 32,
                "micro_extend_transaction_capacity": 8,
                "max_micro_extend_batch_size": 8,
                "micro_extend_max_wait_steps": 16,
                "page_size": 256,
                "disable_overlap_schedule": True,
                "disable_radix_cache": True,
            }
            mismatches = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
            if mismatches:
                raise RuntimeError(f"server config mismatch: {mismatches}")
            result = subprocess.run([
                str(RUNNER), str(TOOLS / "e067_random_probe_load.py"),
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--output-dir", str(out / "clients"), "--requests", "8",
                "--tokens", "32", "--seed", str(seed),
                "--plans-file", str(plans_path), "--timeout", "300",
            ], cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
            (out / "client-run.log").write_text(result.stdout)
            if result.returncode:
                raise RuntimeError(f"correctness clients failed: {result.stdout[-4000:]}")
    except BaseException as exc:
        (out / "invalid.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2))
        raise
    finally:
        if proc is not None:
            _stop_server(proc)
        _gpu_is_idle()

    sdk_results = sorted((out / "clients").glob("e067-rand-*.json"))
    if len(sdk_results) != 8 or not tx.exists() or not forwards.exists():
        raise RuntimeError("missing current-run SDK, transaction, or native Forward evidence")
    oracle_path = out / "batch-row-oracle.json"
    oracle = subprocess.run([
        str(RUNNER), str(TOOLS / "e067_batch_row_oracle.py"),
        "--capture", str(forwards), "--tx", str(tx),
        "--sdk-results", *map(str, sdk_results),
        "--runner-port", "29874", "--tolerance", "0.02",
        "--min-grouped-rows", "2", "--output", str(oracle_path),
    ], cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1800)
    (out / "batch-row-oracle.log").write_text(oracle.stdout)
    if oracle.returncode:
        oracle_data = json.loads(oracle_path.read_text()) if oracle_path.exists() else None
        result = {"run_id": run_id, "output_dir": str(out), "sdk_results": len(sdk_results),
                  "transaction_lines": sum(1 for _ in tx.open()),
                  "forward_lines": sum(1 for _ in forwards.open()),
                  "pool_snapshot": json.loads(pool_snapshot.read_text()) if pool_snapshot.exists() else None,
                  "batch_row_oracle": str(oracle_path), "oracle_pass": False,
                  "oracle_errors": oracle_data.get("errors") if oracle_data else oracle.stdout[-4000:],
                  "passed": False}
        (out / "correctness-summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 1
    result = {"run_id": run_id, "output_dir": str(out), "sdk_results": len(sdk_results),
              "transaction_lines": sum(1 for _ in tx.open()),
              "forward_lines": sum(1 for _ in forwards.open()),
              "pool_snapshot": json.loads(pool_snapshot.read_text()) if pool_snapshot.exists() else None,
              "batch_row_oracle": str(oracle_path), "oracle_pass": True, "passed": True}
    (out / "correctness-summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
