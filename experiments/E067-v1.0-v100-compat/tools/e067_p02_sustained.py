#!/usr/bin/env python3
"""Paired sustained client-queue A/C1 run for E067-P02.

The server remains capped at C=32. Each condition has 32 active SDK workers
draining 96 finite jobs (three frozen 32-request plans), so client-side queued
work is separate from the server's resident and Decode-active request counts.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from e067_dynamic_ab import (
    DEFAULT_PLANS,
    LOCAL_HTTP,
    ROOT,
    SERVER,
    _decode_telemetry,
    _gpu_is_idle,
    _load_plans,
    _request_payload,
    _server_info,
    _stop_server,
    _wait_ready,
)

OUT = ROOT / "experiments/E067-v1.0-v100-compat/evidence/p02-sustained"
PORT = 31767
C = 32
TOKENS = 256
NSYS = Path(os.environ.get(
    "E067_NSYS_BIN",
    "/data/t011/toolkit/cuda-12.8.1/nsight-systems-2024.6.2/bin/nsys",
))


def _client(base_url):
    from openai import OpenAI
    import httpx

    return OpenAI(
        base_url=base_url,
        api_key="not-required",
        timeout=900,
        max_retries=0,
        http_client=httpx.Client(trust_env=False, timeout=900),
    )


def _jobs(plans_dir: Path, run_id: str, condition: str, repeats=3):
    jobs = []
    for repeat in range(repeats):
        plans = _load_plans(plans_dir, repeat, C)
        for index, (logical_id, template) in enumerate(plans.items()):
            stream_index = repeat * C + index
            rid = f"{run_id}-{condition}-job{stream_index:03d}"
            plan = [
                {**step, "operation_id": f"{rid}-probe-{op_index}"}
                for op_index, step in enumerate(template)
            ]
            jobs.append({
                "logical_request_id": f"repeat-{repeat}/{logical_id}",
                "rid": rid,
                "plan": plan,
                "seed": (6732401 + repeat) * 100 + index,
                "repeat": repeat,
                "plan_digest": _plan_digest(template),
            })
    return jobs


def _plan_digest(plan):
    import hashlib

    payload = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _descendant_commands(root_pid: int, ps_output: str):
    children = {}
    commands = {}
    for line in ps_output.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) != 3:
            continue
        pid, parent = int(fields[0]), int(fields[1])
        children.setdefault(parent, []).append(pid)
        commands[pid] = fields[2]
    descendants = []
    todo = list(children.get(root_pid, []))
    while todo:
        pid = todo.pop()
        descendants.append((pid, commands.get(pid, "")))
        todo.extend(children.get(pid, []))
    return descendants


def _check_profile_exit(returncode):
    if returncode != 0:
        raise RuntimeError(f"Nsight profiler exited with status {returncode}")


def _stop_profile_server(proc):
    """Stop the SGLang child first so Nsight can flush its report."""
    ps = subprocess.check_output(
        ["ps", "-eo", "pid=,ppid=,args="], text=True
    )
    descendants = _descendant_commands(proc.pid, ps)
    server_pids = [
        pid for pid, command in descendants
        if "sglang.launch_server" in command
    ]
    if not server_pids:
        _stop_server(proc)
        _check_profile_exit(proc.returncode)
        return
    for pid in server_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        _stop_server(proc)
        raise RuntimeError("Nsight did not finish after graceful server shutdown")
    _check_profile_exit(proc.returncode)
    # The Nsight parent has now flushed the capture. Reap any detached worker
    # still in this run's process group, then let GPU-idle validation confirm it.
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.25)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.25)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _server_command(*, profile_forward: bool, nsys_path: Path):
    if not profile_forward:
        return [str(SERVER)]
    return [
        str(NSYS),
        "profile",
        "--trace=cuda,nvtx,osrt",
        "--sample=none",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        f"--output={nsys_path.with_suffix('')}",
        str(SERVER),
    ]


def _start_server(*, profile_forward: bool, nsys_path: Path, log, env):
    """Select the command and pass that exact argv to Popen."""
    server_command = _server_command(
        profile_forward=profile_forward, nsys_path=nsys_path
    )
    return subprocess.Popen(
        server_command,
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _export_nsys_sqlite(report_path: Path, sqlite_path: Path, target_pids):
    if not report_path.is_file() or report_path.stat().st_size == 0:
        raise RuntimeError(f"Nsight report missing or empty: {report_path}")
    subprocess.run(
        [
            str(NSYS), "export", "--type=sqlite",
            f"--output={sqlite_path}", "--force-overwrite=true",
            str(report_path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    import sqlite3

    with sqlite3.connect(sqlite_path) as db:
        tables = {
            row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        required = {
            "PROCESSES", "CUPTI_ACTIVITY_KIND_RUNTIME",
            "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY",
            "NVTX_EVENTS",
        }
        if missing := required - tables:
            raise RuntimeError(f"Nsight SQLite missing tables: {sorted(missing)}")
        counts = {
            name: db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            for name in required
        }
        if not all(counts.values()):
            raise RuntimeError(f"Nsight SQLite has empty CUDA activity: {counts}")
        placeholders = ",".join("?" for _ in target_pids)
        target_processes = db.execute(
            f"SELECT globalPid,pid,name FROM PROCESSES WHERE pid IN ({placeholders})",
            list(target_pids),
        ).fetchall()
        if not target_processes:
            raise RuntimeError(
                f"Nsight report has no process records for target PIDs {target_pids}"
            )
        target_global_pids = [row[0] for row in target_processes]
        target_global_placeholders = ",".join("?" for _ in target_global_pids)
        target_kernel_rows = db.execute(
            "SELECT correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL "
            f"WHERE globalPid IN ({target_global_placeholders})",
            target_global_pids,
        ).fetchall()
        if not target_kernel_rows:
            raise RuntimeError(
                "Nsight target process tree has no GPU kernels; "
                f"processes={target_processes}"
            )
        correlations = sorted({row[0] for row in target_kernel_rows})
        correlation_placeholders = ",".join("?" for _ in correlations)
        runtime_correlations = db.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            f"WHERE correlationId IN ({correlation_placeholders})",
            correlations,
        ).fetchone()[0]
        runtime_correlations_by_target = set()
        target_runtime_count = 0
        for global_pid in target_global_pids:
            rows = db.execute(
                "SELECT correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                "WHERE globalTid >= ? AND globalTid < ?",
                (global_pid, global_pid + (1 << 24)),
            ).fetchall()
            target_runtime_count += len(rows)
            runtime_correlations_by_target.update(row[0] for row in rows)
        target_runtime_correlations = sorted(runtime_correlations_by_target)
        if not target_runtime_correlations:
            raise RuntimeError("target process tree has no CUDA runtime activity")
        target_runtime_placeholders = ",".join(
            "?" for _ in target_runtime_correlations
        )
        memcpy_correlations = db.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            f"WHERE correlationId IN ({target_runtime_placeholders})",
            target_runtime_correlations,
        ).fetchone()[0]
        if not runtime_correlations:
            raise RuntimeError("target CUDA kernels have no correlated CUDA runtime records")
        if not memcpy_correlations:
            raise RuntimeError("target process CUDA runtime has no correlated memcpy records")
        target_nvtx_count = sum(
            db.execute(
                "SELECT COUNT(*) FROM NVTX_EVENTS "
                "WHERE globalTid >= ? AND globalTid < ? "
                "AND text LIKE 'e067.micro_extend.%'",
                (global_pid, global_pid + (1 << 24)),
            ).fetchone()[0]
            for global_pid in target_global_pids
        )
        if not target_nvtx_count:
            raise RuntimeError("target process has no E067 Micro-Extend NVTX range")
        target_kernel_count = len(target_kernel_rows)
        return {
            "all_capture_counts": counts,
            "target_processes": [
                {"pid": row[1], "name": row[2]} for row in target_processes
            ],
            "target_kernel_count": target_kernel_count,
            "target_kernel_correlation_ids": len(correlations),
            "target_correlated_runtime_count": runtime_correlations,
            "target_cuda_runtime_api_count": target_runtime_count,
            "target_correlated_memcpy_count": memcpy_correlations,
            "target_micro_extend_nvtx_range_count": target_nvtx_count,
        }


def _run_jobs(client, *, run_id, condition, jobs):
    def one(job):
        return _request_payload(
            client,
            rid=job["rid"],
            logical_id=job["logical_request_id"],
            plan=job["plan"],
            tokens=TOKENS,
            mode=condition,
            sampling_seed=job["seed"],
        )

    started = time.monotonic()
    results = []
    # Futures beyond the first 32 wait in this client process. At most C=32
    # SDK requests are concurrently active; each completed worker takes the
    # next queued job, maintaining continuous offered work.
    with concurrent.futures.ThreadPoolExecutor(max_workers=C) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for done_count, future in enumerate(
            concurrent.futures.as_completed(futures, timeout=1200), start=1
        ):
            results.append(future.result())
            if done_count % 16 == 0:
                print(f"[{condition}] completed {done_count}/{len(jobs)}", flush=True)
    if len(results) != len(jobs):
        raise RuntimeError(f"{condition}: completed {len(results)}/{len(jobs)} jobs")
    starts = [row["started_monotonic"] for row in results]
    ends = [row["completed_monotonic"] for row in results]
    wall = max(ends) - min(starts)
    return {
        "condition": condition,
        "run_id": run_id,
        "client_workers": C,
        "client_queue_jobs_initial": len(jobs) - C,
        "job_count": len(jobs),
        "output_tokens": sum(row["completion_tokens"] for row in results),
        "client_window_seconds": wall,
        "effective_output_tps": sum(row["completion_tokens"] for row in results) / wall,
        "job_elapsed_p50_seconds": statistics.median(row["elapsed_seconds"] for row in results),
        "job_elapsed_p95_seconds": sorted(row["elapsed_seconds"] for row in results)[int((len(results) - 1) * .95 + .5)],
        "results": sorted(results, key=lambda row: row["rid"]),
    }


def _condition(root: Path, experiment_id: str, condition: str, plans_dir: Path, profile_forward=False):
    service_id = f"{experiment_id}-{condition}"
    service_dir = root / f"service-{condition}"
    service_dir.mkdir()
    log_path = service_dir / "server.log"
    evidence_path = service_dir / "transactions.jsonl"
    stage_path = service_dir / "micro-extend-stages.jsonl"
    scheduler_batch_path = service_dir / "scheduler-batches.jsonl"
    nsys_path = service_dir / "server-profile.nsys-rep"
    env = dict(os.environ)
    env.update({
        "E067_PORT": str(PORT),
        "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64",
        "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8",
        "E067_MAX_WAIT_STEPS": "16",
        "SGLANG_E066_HOLD_PENDING_MS": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "1",
        "SGLANG_RECORD_STEP_TIME": "1",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(evidence_path),
        "SGLANG_E068_SCORE_INPUTS_FILE": "/dev/null",
        "SGLANG_E067_STAGE_TIMING_FILE": str(stage_path),
        "E067_RUN_ID": service_id,
    })
    if os.environ.get("SGLANG_E067_DISABLE_SCHEDULER_BATCH_TRACE") == "1":
        env.pop("SGLANG_E067_SCHEDULER_BATCH_FILE", None)
    else:
        env["SGLANG_E067_SCHEDULER_BATCH_FILE"] = str(scheduler_batch_path)
    if profile_forward:
        env["SGLANG_E067_CUDA_PROFILE_MIN_HISTORY"] = os.environ.get(
            "SGLANG_E067_CUDA_PROFILE_MIN_HISTORY", "128"
        )
        env["SGLANG_E067_STAGE_TIMING_FILE"] = str(stage_path)
    for key in (
        "SGLANG_TEST_MICRO_EXTEND_SAME_STEP",
        "E067_D2_RID_FILE",
        "E067_D2_TRACE_FILE",
        "E067_BATCH_FORWARD_ARM_FILE",
        "E067_BATCH_FORWARD_CAPTURE_FILE",
        "E067_BATCH_FORWARD_TARGET_RIDS_FILE",
    ):
        env.pop(key, None)
    _gpu_is_idle()
    proc = None
    client = None
    with log_path.open("w") as log:
        try:
            proc = _start_server(
                profile_forward=profile_forward, nsys_path=nsys_path,
                log=log, env=env,
            )
            print(f"[{condition}] service pid={proc.pid}; log={log_path}", flush=True)
            _wait_ready(proc, PORT, log_path, 600)
            if profile_forward:
                expected_argv = _server_command(
                    profile_forward=True, nsys_path=nsys_path
                )
                if list(proc.args) != expected_argv:
                    raise RuntimeError(
                        f"Nsight Popen argv mismatch: {proc.args!r} != {expected_argv!r}"
                    )
                version = subprocess.run(
                    [str(NSYS), "--version"], check=True, capture_output=True,
                    text=True,
                ).stdout.strip()
                ps_output = subprocess.check_output(
                    ["ps", "-eo", "pid=,ppid=,args="], text=True
                )
                descendants = _descendant_commands(proc.pid, ps_output)
                server_commands = [
                    row for row in descendants if "sglang.launch_server" in row[1]
                ]
                if not server_commands:
                    raise RuntimeError(
                        "profile target process missing below Nsight: "
                        f"pid={proc.pid}, descendants={descendants}"
                    )
                (service_dir / "profile-preflight.json").write_text(json.dumps({
                    "popen_argv": list(proc.args),
                    "nsys_version": version,
                    "capture_range": "cudaProfilerApi",
                    "target_processes": server_commands,
                    "descendant_processes": descendants,
                }, indent=2) + "\n")
            base_url = f"http://127.0.0.1:{PORT}/v1"
            info = _server_info(base_url)
            args = info.get("server_args") or info
            actual = {
                key: args.get(key) for key in (
                    "max_running_requests", "micro_extend_transaction_capacity",
                    "max_micro_extend_batch_size", "micro_extend_max_wait_steps",
                    "max_mamba_cache_size", "page_size", "disable_overlap_schedule",
                    "disable_radix_cache", "speculative_algorithm",
                )
            }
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
            if any(actual.get(k) != v for k, v in expected.items()):
                raise RuntimeError(f"server config mismatch: {actual}")
            client = _client(base_url)

            from e067_random_probe_load import make_plan
            warm_rng = random.Random(6732400)
            warm_jobs = []
            for index in range(C):
                rid = f"{experiment_id}-{condition}-warmup-{index:03d}"
                warm_jobs.append({
                    "logical_request_id": f"warmup-{index:03d}",
                    "rid": rid,
                    "plan": [
                        {**step, "operation_id": f"{rid}-probe-{op_index}"}
                        for op_index, step in enumerate(
                            make_plan(f"warm-{index}", TOKENS, 1 / 32, warm_rng)
                        )
                    ],
                    "seed": 673240000 + index,
                })
            warm_mode = "A" if profile_forward else condition
            warm = _run_jobs(client, run_id=experiment_id, condition=warm_mode, jobs=warm_jobs)
            (service_dir / "warmup.json").write_text(json.dumps(warm, indent=2))
            before = _server_info(base_url)
            jobs = _jobs(plans_dir, experiment_id, condition, repeats=1 if profile_forward else 3)
            result = _run_jobs(client, run_id=experiment_id, condition=condition, jobs=jobs)
            result["server_internal_states_before"] = before.get("internal_states")
            result["server_internal_states_after"] = _server_info(base_url).get("internal_states")
            result["actual_server_config"] = actual
            result["profile_only_diagnostic"] = bool(profile_forward)
            result["plans"] = [
                {k: row[k] for k in ("rid", "logical_request_id", "seed", "repeat", "plan_digest")}
                for row in jobs
            ]
            result["native_decode_telemetry"] = _decode_telemetry(
                log_path,
                min(row["started_epoch"] for row in result["results"]),
                max(row["completed_epoch"] for row in result["results"]),
            )
            metrics = LOCAL_HTTP.get(
                base_url.rsplit("/v1", 1)[0] + "/metrics", timeout=30
            )
            metrics.raise_for_status()
            (service_dir / "metrics.prom").write_text(metrics.text)
            (service_dir / f"{condition}-sustained.json").write_text(
                json.dumps(result, indent=2)
            )
            if profile_forward:
                profiled = [
                    row for row in (json.loads(line) for line in stage_path.read_text().splitlines() if line.strip())
                    if row.get("cuda_profile_range")
                ]
                if len(profiled) != 1 or profiled[0].get("batch_size") != 8:
                    raise RuntimeError(f"expected one profiled batch-8 Forward; got {len(profiled)} records")
                (service_dir / "profiled-forward.json").write_text(json.dumps(profiled[0], indent=2))
                _stop_profile_server(proc)
                proc = None
                activity_counts = _export_nsys_sqlite(
                    nsys_path, service_dir / "server-profile.sqlite",
                    [row[0] for row in descendants],
                )
                (service_dir / "nsys-activity-counts.json").write_text(
                    json.dumps(activity_counts, indent=2) + "\n"
                )
            print(json.dumps({
                "condition": condition,
                "jobs": result["job_count"],
                "output_tokens": result["output_tokens"],
                "wall_seconds": result["client_window_seconds"],
                "effective_tps": result["effective_output_tps"],
                "decode_log_rows": len(result["native_decode_telemetry"]),
            }), flush=True)
            return {
                key: result[key]
                for key in (
                    "condition", "run_id", "client_workers",
                    "client_queue_jobs_initial", "job_count", "output_tokens",
                    "client_window_seconds", "effective_output_tps",
                    "job_elapsed_p50_seconds", "job_elapsed_p95_seconds",
                    "actual_server_config", "native_decode_telemetry",
                )
            }
        finally:
            if client is not None:
                client.close()
            if proc is not None:
                if profile_forward:
                    _stop_profile_server(proc)
                else:
                    _stop_server(proc)
            _gpu_is_idle()


def main():
    import argparse

    global PORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans-dir", type=Path, default=DEFAULT_PLANS)
    parser.add_argument("--conditions", nargs="+", choices=("A", "C1"), default=("A", "C1"))
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--profile-forward", action="store_true", help="profile one C1 batch-8 Forward; do not use this run for throughput")
    args = parser.parse_args()
    PORT = args.port
    if args.profile_forward and tuple(args.conditions) != ("C1",):
        parser.error("--profile-forward requires exactly --conditions C1")
    experiment_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10]
    root = OUT / experiment_id
    root.mkdir(parents=True, exist_ok=False)
    meta = {
        "experiment_id": experiment_id,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "model": "/var/tmp/lfm3", "dtype": "float16", "C": C, "T": 8,
        "max_transaction_batch": 8, "max_wait_decode_steps": 16,
        "page_size": 256, "non_overlap": True, "radix": False,
        "speculation": False, "hold_pending_ms": 0,
        "tokens_per_request": TOKENS, "plan_files": [str(args.plans_dir / f"plans-r{r}.json") for r in range(3)],
        "client_workers": C,
        "client_jobs_per_condition": C * (1 if args.profile_forward else 3),
        "client_queue_jobs_initial": C * (0 if args.profile_forward else 2),
        "measurement": "first SDK request start through final response; imports/startup/writes excluded",
        "interpretation": "sustained offered workload; not comparable as an optimization delta to P01's 32-request finite batch",
        "conditions": {},
        "profile_only_diagnostic": args.profile_forward,
        "profile_min_history_tokens_per_request": (
            int(os.environ.get("SGLANG_E067_CUDA_PROFILE_MIN_HISTORY", "128"))
            if args.profile_forward else None
        ),
    }
    (root / "experiment.json").write_text(json.dumps(meta, indent=2))
    for condition in args.conditions:
        meta["conditions"][condition] = _condition(
            root, experiment_id, condition, args.plans_dir,
            profile_forward=args.profile_forward,
        )
        if args.profile_forward:
            profile_file = root / f"service-{condition}/server-profile.nsys-rep"
            meta["nsys_report"] = {
                "path": str(profile_file),
                "status": "validated" if profile_file.is_file() else "missing",
                "stage_capture_api_confirmed": (
                    root / f"service-{condition}/profiled-forward.json"
                ).is_file(),
                "sqlite_activity_counts": json.loads(
                    (root / f"service-{condition}/nsys-activity-counts.json").read_text()
                ),
            }
        # Keep the compact manifest free of 96 full response histories.
        (root / "experiment.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"experiment_id": experiment_id, "root": str(root)}, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
