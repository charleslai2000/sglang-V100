#!/usr/bin/env python3
"""P05-R1 A32/B0/B1 sustained C32 client-queue comparison."""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

import e067_p02_sustained as p02
from e067_p02_sustained import LOCAL_HTTP
from e067_dynamic_ab import (
    ROOT,
    SERVER,
    _gpu_is_idle,
    _server_info,
    _step_time_delta,
    _stop_server,
    _wait_ready,
)

OUT = ROOT / "experiments/E067-v1.0-v100-compat/evidence/p05-r1-sustained"
PLAN_DIR = p02.ROOT / "experiments/E067-v1.0-v100-compat/evidence/dynamic-ab-c32-t8-2026-12-15"
TL_ENV = {
    "SGLANG_TL_PREFILL": "1",
    "SGLANG_TL_SWA_EXTEND": "1",
    "SGLANG_TL_PREFILL_MICRO_EXTEND_ONLY": "1",
    "SGLANG_TL_DECODE": "0",
    "SGLANG_TL_SHARED_DECODE": "0",
}
ORDERS = (("A32", "B0", "B1"), ("B1", "B0", "A32"))


def _children(root_pid: int):
    output = subprocess.check_output(["ps", "-eo", "pid=,ppid=,args="], text=True)
    rows = {}
    for line in output.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) == 3:
            rows[int(fields[0])] = (int(fields[1]), fields[2])
    found, todo = [], [root_pid]
    while todo:
        parent = todo.pop()
        for pid, (ppid, command) in rows.items():
            if ppid == parent:
                found.append((pid, command))
                todo.append(pid)
    return found


def _process_env(pid: int):
    data = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    env = {}
    for item in data:
        if b"=" in item:
            key, value = item.split(b"=", 1)
            env[key.decode(errors="replace")] = value.decode(errors="replace")
    return env


def _parse_capture_buckets(log_text: str):
    matches = re.findall(
        r"Capture target decode CUDA graph end\. bs=(\[[^\]]+\])", log_text
    )
    buckets = [ast.literal_eval(value) for value in matches]
    if not buckets:
        raise RuntimeError("server log has no completed target Decode graph capture")
    if any(value != buckets[0] for value in buckets):
        raise RuntimeError(f"inconsistent Decode graph capture lists: {buckets}")
    return buckets[0]


def _server_args(log_text: str):
    for line in log_text.splitlines():
        marker = "server_args="
        if marker in line:
            return ast.literal_eval(line.split(marker, 1)[1])
    raise RuntimeError("server log has no parsed server_args record")


def _gpu_memory():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader"],
        text=True,
    ).strip()
    return out


def _wait_graph_armed(log_path: Path, proc, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited before graph stats arm; rc={proc.returncode}")
        if "E067 Decode CUDA graph aggregate armed after warmup" in log_path.read_text(
            errors="replace"
        ):
            return time.monotonic()
        time.sleep(0.25)
    raise TimeoutError("timed out waiting for post-warmup Decode graph stats arm")


def _trigger_graph_arm(client):
    response = client.chat.completions.create(
        model="lfm3",
        messages=[{"role": "user", "content": "warmup boundary"}],
        max_tokens=2,
        temperature=0,
        stream=False,
    )
    if response.usage is None or response.usage.completion_tokens != 2:
        raise RuntimeError("Decode graph arm tick did not complete two tokens")


def _graph_aggregate(log_text: str):
    armed = False
    records = []
    marker = "E067 Decode CUDA graph aggregate: "
    for line in log_text.splitlines():
        if "E067 Decode CUDA graph aggregate armed after warmup" in line:
            armed = True
            continue
        if marker in line and armed:
            records.append(json.loads(line.split(marker, 1)[1]))
    if not records:
        raise RuntimeError("no post-arm Decode graph aggregate records were flushed")
    if records[-1].get("cumulative"):
        return records[-1]
    totals = {"forwards": 0, "replays": 0, "rows": 0, "replay_rows": 0,
              "padded_rows": 0, "batch_sizes": {}, "replay_buckets": {},
              "fallbacks": {}}
    for record in records:
        for key in ("forwards", "replays", "rows", "replay_rows", "padded_rows"):
            totals[key] += record.get(key, 0)
        for key in ("batch_sizes", "replay_buckets", "fallbacks"):
            for name, count in record.get(key, {}).items():
                totals[key][name] = totals[key].get(name, 0) + count
    totals["row_coverage"] = totals["replay_rows"] / max(1, totals["rows"])
    totals["records"] = len(records)
    return totals


def _warmup_jobs(experiment_id: str, label: str):
    from e067_random_probe_load import make_plan
    import random

    rng = random.Random(6732400)
    jobs = []
    for index in range(p02.C):
        rid = f"{experiment_id}-{label}-warmup-{index:03d}"
        jobs.append({
            "logical_request_id": f"warmup-{index:03d}",
            "rid": rid,
            "plan": [
                {**step, "operation_id": f"{rid}-probe-{op_index}"}
                for op_index, step in enumerate(
                    make_plan(f"warm-{index}", p02.TOKENS, 1 / 32, rng)
                )
            ],
            "seed": 673240000 + index,
        })
    return jobs


def _run_condition(root: Path, experiment_id: str, group: int, label: str):
    mode = "A" if label == "A32" else "C1"
    run_id = f"{experiment_id}-g{group}-{label}"
    service_dir = root / f"group-{group}/service-{label}"
    service_dir.mkdir(parents=True)
    log_path = service_dir / "server.log"
    tx_path = service_dir / "transactions.jsonl"
    stage_path = service_dir / "micro-extend-stages.jsonl"
    graph_arm_path = service_dir / "graph-stats.arm"
    env = dict(os.environ)
    env.update(TL_ENV)
    env.update({
        "E067_PYTHON": "/data/t011/venv/e067-py312/bin/python",
        "E067_PORT": str(p02.PORT),
        "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64",
        "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8",
        "E067_MAX_WAIT_STEPS": "16",
        "E067_CUDA_GRAPH_MAX_BS_DECODE": "32" if label in ("A32", "B1") else "",
        "SGLANG_E066_HOLD_PENDING_MS": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "1",
        "SGLANG_E067_DISABLE_SCHEDULER_BATCH_TRACE": "1",
        "SGLANG_E067_DECODE_GRAPH_STATS": "1",
        "SGLANG_E067_DECODE_GRAPH_STATS_ARM_FILE": str(graph_arm_path),
        "SGLANG_RECORD_STEP_TIME": "1",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(tx_path),
        "SGLANG_E068_SCORE_INPUTS_FILE": "/dev/null",
        "SGLANG_E067_STAGE_TIMING_FILE": str(stage_path),
        "E067_RUN_ID": run_id,
    })
    env.pop("SGLANG_E067_SCHEDULER_BATCH_FILE", None)
    for key in (
        "SGLANG_TEST_MICRO_EXTEND_SAME_STEP", "E067_D2_RID_FILE",
        "E067_D2_TRACE_FILE", "E067_BATCH_FORWARD_ARM_FILE",
        "E067_BATCH_FORWARD_CAPTURE_FILE", "E067_BATCH_FORWARD_TARGET_RIDS_FILE",
        "SGLANG_E067_CUDA_PROFILE_MIN_HISTORY", "SGLANG_E067_TORCH_PROFILE_FILE",
        "SGLANG_E067_TORCH_PROFILE_MIN_HISTORY",
    ):
        env.pop(key, None)

    expected_buckets = [1, 2, 4, 8] if label == "B0" else [1, 2, 4, 8, 12, 16, 24, 32]
    expected_max = 8 if label == "B0" else 32
    _gpu_is_idle()
    gpu_memory_before_start = _gpu_memory()
    client = None
    proc = None
    with log_path.open("w") as log:
        try:
            proc = p02._start_server(profile_forward=False, nsys_path=p02.NSYS,
                                     log=log, env=env)
            if list(proc.args) != [str(SERVER)]:
                raise RuntimeError(f"formal service must start directly, got argv={proc.args!r}")
            print(f"[{run_id}] server pid={proc.pid}", flush=True)
            _wait_ready(proc, p02.PORT, log_path, 600)
            log_text = log_path.read_text(errors="replace")
            gpu_memory_after_capture = _gpu_memory()
            args = _server_args(log_text)
            buckets = _parse_capture_buckets(log_text)
            if (
                args.get("dtype") != "float16"
                or args.get("pp_size") != 1
                or args.get("model_path") != "/var/tmp/lfm3"
                or args.get("disable_overlap_schedule") is not True
                or args.get("disable_radix_cache") is not True
                or args.get("speculative_algorithm") is not None
            ):
                raise RuntimeError(
                    "server startup args differ from the fixed P05-R1 contract: "
                    f"model={args.get('model_path')}, dtype={args.get('dtype')}, "
                    f"pp_size={args.get('pp_size')}, overlap="
                    f"{args.get('disable_overlap_schedule')}, radix="
                    f"{args.get('disable_radix_cache')}, spec="
                    f"{args.get('speculative_algorithm')}"
                )
            if buckets != expected_buckets:
                raise RuntimeError(f"{label} captured {buckets}, expected {expected_buckets}")
            graph_config = args.get("cuda_graph_config", {}).get("decode", {})
            actual_max = graph_config.get("max_bs")
            if actual_max != expected_max or graph_config.get("bs") != expected_buckets:
                raise RuntimeError(
                    f"{label} parsed graph config max/buckets="
                    f"{actual_max}/{graph_config.get('bs')}"
                )
            parsed_graph_max = args.get("cuda_graph_max_bs_decode")
            expected_graph_arg = 32 if expected_max == 32 else None
            if parsed_graph_max != expected_graph_arg:
                raise RuntimeError(
                    f"{label} parsed --cuda-graph-max-bs-decode={parsed_graph_max}, "
                    f"expected {expected_graph_arg}; resolved max={actual_max}"
                )
            base_url = f"http://127.0.0.1:{p02.PORT}/v1"
            info = _server_info(base_url)
            server_args = info.get("server_args") or info
            config = {
                key: server_args.get(key) for key in (
                    "max_running_requests", "micro_extend_transaction_capacity",
                    "max_micro_extend_batch_size", "micro_extend_max_wait_steps",
                    "max_mamba_cache_size", "page_size", "disable_overlap_schedule",
                    "disable_radix_cache", "speculative_algorithm",
                )
            }
            config["cuda_graph_max_bs_decode"] = parsed_graph_max
            config["resolved_decode_graph_max_bs"] = actual_max
            expected = {
                "max_running_requests": 32,
                "micro_extend_transaction_capacity": 8,
                "max_micro_extend_batch_size": 8,
                "micro_extend_max_wait_steps": 16,
                "max_mamba_cache_size": 64,
                "page_size": 256,
                "disable_overlap_schedule": True,
                "disable_radix_cache": True,
            }
            mismatch = {k: (config.get(k), v) for k, v in expected.items()
                        if config.get(k) != v}
            if mismatch:
                raise RuntimeError(f"server /get_server_info mismatch: {mismatch}")
            root_cmd = Path(f"/proc/{proc.pid}/cmdline").read_bytes().replace(
                b"\0", b" "
            ).decode(errors="replace")
            server_processes = (
                [(proc.pid, root_cmd)]
                if "sglang.launch_server" in root_cmd
                else []
            ) + [
                (pid, cmd) for pid, cmd in _children(proc.pid)
                if "sglang.launch_server" in cmd
            ]
            if not server_processes:
                raise RuntimeError("could not identify actual sglang.launch_server process")
            process_env = _process_env(server_processes[-1][0])
            expected_process_env = {
                **TL_ENV,
                "SGLANG_E066_HOLD_PENDING_MS": "0",
                "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
                "SGLANG_E067_DECODE_GRAPH_STATS": "1",
                "SGLANG_E067_DECODE_GRAPH_STATS_ARM_FILE": str(graph_arm_path),
                "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "1",
                "E067_PYTHON": "/data/t011/venv/e067-py312/bin/python",
            }
            env_mismatch = {
                key: (process_env.get(key), value)
                for key, value in expected_process_env.items()
                if process_env.get(key) != value
            }
            if env_mismatch:
                raise RuntimeError(f"TL environment did not reach server process: {env_mismatch}")
            forbidden_runtime_env = (
                "SGLANG_E067_CUDA_PROFILE_MIN_HISTORY",
                "SGLANG_E067_TORCH_PROFILE_FILE",
                "SGLANG_E067_TORCH_PROFILE_MIN_HISTORY",
                "E067_D2_TRACE_FILE",
                "E067_BATCH_FORWARD_CAPTURE_FILE",
            )
            enabled_forbidden = {
                key: process_env[key] for key in forbidden_runtime_env if key in process_env
            }
            if enabled_forbidden:
                raise RuntimeError(f"formal service unexpectedly has heavy observers: {enabled_forbidden}")
            command = server_processes[-1][1]
            if expected_max == 32 and "--cuda-graph-max-bs-decode 32" not in command:
                raise RuntimeError(f"actual server argv missing graph max32: {command}")
            if expected_max == 8 and "--cuda-graph-max-bs-decode" in command:
                raise RuntimeError(f"B0 unexpectedly overrides native graph max: {command}")

            client = p02._client(base_url)
            warm_jobs = _warmup_jobs(experiment_id, f"g{group}-{label}")
            warm = p02._run_jobs(
                client, run_id=run_id, condition=mode, jobs=warm_jobs
            )
            (service_dir / "warmup.json").write_text(json.dumps(warm, indent=2))
            gpu_memory_after_warmup = _gpu_memory()
            metrics_url = base_url.rsplit("/v1", 1)[0] + "/metrics"
            graph_arm_path.touch()
            _trigger_graph_arm(client)
            arm_monotonic = _wait_graph_armed(log_path, proc)
            # Start counters after the explicit two-token graph-arm request so
            # warmup-boundary work is excluded from the measured window.
            before = _server_info(base_url)
            before_metrics = LOCAL_HTTP.get(metrics_url, timeout=30)
            before_metrics.raise_for_status()
            (service_dir / "metrics-before.prom").write_text(before_metrics.text)
            jobs = p02._jobs(PLAN_DIR, run_id, label, repeats=3)
            if len(jobs) != 96:
                raise RuntimeError(f"_jobs produced {len(jobs)} requests, expected 96")
            result = p02._run_jobs(
                client, run_id=run_id, condition=mode, jobs=jobs
            )
            measured_operations = sum(
                len(row["observed_operations"]) for row in result["results"]
            )
            if result["output_tokens"] != 24576 or len(result["results"]) != 96:
                raise RuntimeError(
                    f"measured request/token mismatch: requests={len(result['results'])}, "
                    f"tokens={result['output_tokens']}"
                )
            if result["client_workers"] != 32 or result["client_queue_jobs_initial"] != 64:
                raise RuntimeError(
                    "sustained client queue contract mismatch: "
                    f"workers={result['client_workers']}, "
                    f"queued={result['client_queue_jobs_initial']}"
                )
            if label != "A32" and measured_operations != 795:
                raise RuntimeError(f"{label} observed {measured_operations}/795 operations")
            if label == "A32" and measured_operations != 0:
                raise RuntimeError(f"A32 unexpectedly executed {measured_operations} operations")
            if result["client_queue_jobs_initial"] != len(result["results"]) - 32:
                raise RuntimeError("the sustained client queue did not start with 64 waiting jobs")
            finished_monotonic = time.monotonic()
            gpu_memory_after_measurement = _gpu_memory()
            after = _server_info(base_url)
            after_metrics = LOCAL_HTTP.get(metrics_url, timeout=30)
            after_metrics.raise_for_status()
            (service_dir / "metrics-after.prom").write_text(after_metrics.text)
            result.update({
                "condition": label,
                "run_id": run_id,
                "source_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "server_config": config,
                "decode_graph_capture_buckets": buckets,
                "decode_graph_max_bs": actual_max,
                "tilelang_environment": TL_ENV,
                "server_process_environment": {key: process_env.get(key) for key in TL_ENV},
                "server_pid": server_processes[-1][0],
                "server_argv": command,
                "gpu_memory_before_start": gpu_memory_before_start,
                "gpu_memory_after_capture": gpu_memory_after_capture,
                "gpu_memory_after_warmup": gpu_memory_after_warmup,
                "gpu_memory_after_measurement": gpu_memory_after_measurement,
                "graph_stats_armed_monotonic": arm_monotonic,
                "metrics_baseline_after_graph_arm": True,
                "run_finished_monotonic": finished_monotonic,
                "measured_operation_count": measured_operations,
                "server_internal_states_before": before.get("internal_states"),
                "server_internal_states_after": after.get("internal_states"),
                "server_step_time_delta": _step_time_delta(
                    before.get("internal_states"), after.get("internal_states")
                ),
                "plans": [
                    {k: job[k] for k in ("rid", "logical_request_id", "seed", "repeat", "plan_digest")}
                    for job in jobs
                ],
                "native_decode_telemetry": p02._decode_telemetry(
                    log_path,
                    min(row["started_epoch"] for row in result["results"]),
                    max(row["completed_epoch"] for row in result["results"]),
                ),
            })
            service_path = service_dir / f"{label}-sustained.json"
            service_path.write_text(json.dumps(result, indent=2) + "\n")
            (service_dir / "plans.json").write_text(json.dumps(jobs, indent=2) + "\n")
            print(json.dumps({
                "condition": label,
                "requests": result["job_count"],
                "tokens": result["output_tokens"],
                "wall": result["client_window_seconds"],
                "tps": result["effective_output_tps"],
                "p50": result["job_elapsed_p50_seconds"],
                "p95": result["job_elapsed_p95_seconds"],
            }), flush=True)
        finally:
            if client is not None:
                client.close()
            if proc is not None:
                _stop_server(proc)
            _gpu_is_idle()

    log_text = log_path.read_text(errors="replace")
    graph_stats = _graph_aggregate(log_text)
    (service_dir / "decode-graph-aggregate.json").write_text(
        json.dumps(graph_stats, indent=2) + "\n"
    )
    if graph_stats["forwards"] != graph_stats["replays"] + sum(graph_stats["fallbacks"].values()):
        raise RuntimeError(f"Graph aggregate does not reconcile: {graph_stats}")
    measured_rids = {job["rid"] for job in jobs}
    tx_lines = [
        json.loads(line) for line in tx_path.read_text().splitlines() if line.strip()
    ] if tx_path.exists() else []
    measured_tx = [row for row in tx_lines if row.get("rid") in measured_rids]
    (service_dir / "transaction-measured.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in measured_tx)
    )
    return {
        "condition": label,
        "run_id": run_id,
        "graph_stats": graph_stats,
        "transaction_events": len(measured_tx),
    }


def main():
    import argparse

    global PLAN_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=p02.PORT)
    parser.add_argument("--plans-dir", type=Path, default=PLAN_DIR)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    p02.PORT = args.port
    PLAN_DIR = args.plans_dir
    experiment_id = args.run_id or (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-" + uuid.uuid4().hex[:10]
    )
    root = OUT / experiment_id
    root.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment_id": experiment_id,
        "baseline_commit": "79caf18d04505a749a38bbac606579a9866e13f6",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "orders": [list(order) for order in ORDERS],
        "conditions": {},
        "fixed_workload": {
            "requests": 96, "workers": 32, "output_tokens_per_request": 256,
            "output_tokens": 24576, "operations": 795,
            "plans_dir": str(PLAN_DIR), "seeds": [6732401, 6732402, 6732403],
        },
        "tilelang_environment": TL_ENV,
        "measurement": "32 client workers drain 96 queued jobs; first measured SDK send through last response",
    }
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for group, order in enumerate(ORDERS, start=1):
        group_dir = root / f"group-{group}"
        group_dir.mkdir()
        for condition in order:
            print(f"Starting group {group}: {condition}", flush=True)
            manifest["conditions"][f"group-{group}-{condition}"] = _run_condition(
                root, experiment_id, group, condition
            )
            (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"experiment_id": experiment_id, "root": str(root)}, indent=2))


if __name__ == "__main__":
    main()
