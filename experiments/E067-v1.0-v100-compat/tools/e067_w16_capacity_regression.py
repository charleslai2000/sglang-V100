#!/usr/bin/env python3
"""Reproduce the T=8, three-operation-group W16 boundary on a live server."""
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
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-w16-" + uuid.uuid4().hex[:8]
    out = ROOT / "experiments/E067-v1.0-v100-compat/evidence/w16-capacity" / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "w16-before.json").write_text(json.dumps({
        "source": "architect review reproduction supplied with the REWORK instruction",
        "scenario": {
            "ready_groups": {"transient_probe": 7, "append": 7, "sequence_score": 7},
            "ordinary_decode_requests": 11,
            "transaction_capacity": 8,
            "pending_hold_ms": 0,
        },
        "observed_dispatches": [
            {"waited_decode_steps": 16, "members": {"transient_probe": 7, "append": 1}},
            {"waited_decode_steps": 16, "members": {"append": 6, "sequence_score": 2}},
            {"waited_decode_steps": 17, "members": {"sequence_score": 5}},
        ],
        "failure": "ordinary Decode advanced after a capacity-filling dispatch at the W16 boundary",
        "classification": "architect reproduction; prior execution artifact not present in this run directory",
    }, indent=2) + "\n")
    seed = int(time.time()) % 900_000_000 + 100_000_000
    rids = [f"e067-rand-{seed}-{i:03d}" for i in range(32)]
    plans = {}
    groups = (("transient_probe", 7), ("append", 7), ("sequence_score", 7))
    for index, rid in enumerate(rids):
        if index < 21:
            mode = next(
                name for name, stop in ((groups[0][0], 7), (groups[1][0], 14), (groups[2][0], 21))
                if index < stop
            )
            step = {
                "after_output_tokens": 1,
                "mode": mode,
                "token_ids": [310 + index, 410 + index],
            }
            if mode == "transient_probe":
                step["candidate_token_ids"] = [1004 + index, 1104 + index]
            elif mode == "sequence_score":
                step["score_positions"] = [0]
            plans[rid] = [step]
        else:
            plans[rid] = []
    plans_path = out / "plans.json"
    plans_path.write_text(json.dumps(plans, indent=2) + "\n")
    targets = out / "target-rids.txt"
    targets.write_text("\n".join(rids[:21]) + "\n")
    ledger = out / "transactions.jsonl"
    forward_capture = out / "forwards.jsonl"
    arm = out / "observer-armed"
    arm.touch()
    log_path = out / "server.log"
    port = 31770
    env = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update({
        "E067_RUN_ID": run_id,
        "E067_PORT": str(port),
        "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64",
        "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8",
        "E067_MAX_WAIT_STEPS": "16",
        "SGLANG_E066_HOLD_PENDING_MS": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "1",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(ledger),
        "E067_BATCH_FORWARD_ARM_FILE": str(arm),
        "E067_BATCH_FORWARD_CAPTURE_FILE": str(forward_capture),
        "E067_BATCH_FORWARD_TARGET_RIDS_FILE": str(targets),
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
            mismatches = {key: (cfg.get(key), value) for key, value in expected.items() if cfg.get(key) != value}
            if mismatches:
                raise RuntimeError(f"server configuration mismatch: {mismatches}")
            client = subprocess.run([
                str(RUNNER), str(TOOLS / "e067_random_probe_load.py"),
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--output-dir", str(out / "clients"), "--requests", "32",
                "--tokens", "32", "--seed", str(seed), "--plans-file", str(plans_path),
                "--timeout", "300",
            ], cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=600)
            (out / "client-run.log").write_text(client.stdout)
            if client.returncode:
                raise RuntimeError(f"W16 clients failed: {client.stdout[-4000:]}")
    except BaseException as exc:
        (out / "invalid.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2) + "\n")
        raise
    finally:
        if proc is not None:
            _stop_server(proc)
        _gpu_is_idle()

    pending = [
        json.loads(line) for line in ledger.read_text().splitlines() if line.strip()
        and (row := json.loads(line)).get("decision") == "pending"
    ]
    raw_events = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    resource_peaks = [row for row in raw_events if row.get("event") == "resource_peak"]
    expected_ops = {f"{rid}-probe-0" for rid in rids[:21]}
    observed_ops = [row["operation_id"] for row in pending]
    if len(observed_ops) != 21 or set(observed_ops) != expected_ops:
        raise RuntimeError(f"operation ledger mismatch: {len(observed_ops)} rows")
    wait_steps = [int(row.get("ready_wait_decode_steps", -1)) for row in pending]
    batches = {}
    for row in pending:
        key = row.get("forward_batch_id")
        group = batches.setdefault(key, {
            "declared_size": int(row.get("execution_batch_size", 0)),
            "members": [],
            "waited_decode_steps": [],
            "dispatch_reasons": [],
        })
        group["members"].append({"rid": row["rid"], "operation_id": row["operation_id"], "mode": row["mode"]})
        group["waited_decode_steps"].append(int(row.get("ready_wait_decode_steps", -1)))
        group["dispatch_reasons"].append(row.get("ready_dispatch_reason"))
    batch_sizes = {key: len(value["members"]) for key, value in batches.items()}
    batches_valid = all(
        value["declared_size"] == len(value["members"])
        and len(value["members"]) <= 8
        and len(set(value["waited_decode_steps"])) == 1
        for value in batches.values()
    )
    result = {
        "run_id": run_id,
        "seed": seed,
        "config": expected,
        "requests": 32,
        "operation_groups": {mode: count for mode, count in groups},
        "ordinary_decode_requests": 11,
        "pending_operation_count": len(pending),
        "unique_forward_batches": len(batch_sizes),
        "forward_batch_sizes": batch_sizes,
        "forward_batches": batches,
        "max_ready_wait_decode_steps": max(wait_steps, default=None),
        "wait_step_values": sorted(wait_steps),
        "wait_bound_pass": bool(wait_steps) and min(wait_steps) >= 0 and max(wait_steps) <= 16,
        "all_operations_accounted_once": len(observed_ops) == len(set(observed_ops)) == 21,
        "forward_member_accounting_pass": batches_valid,
        "resource_peak_snapshots": resource_peaks,
        "evidence": {
            "plans": str(plans_path), "native_forward_ledger": str(ledger),
            "server_log": str(log_path),
            "clients": str(out / "clients"),
            "forward_identity_source": "each post-Forward transaction ledger event includes unique Forward batch ID, actual members, size, wait boundary, and Forward timestamps",
        },
    }
    (out / "w16-after.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["wait_bound_pass"] and result["all_operations_accounted_once"] and batches_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
