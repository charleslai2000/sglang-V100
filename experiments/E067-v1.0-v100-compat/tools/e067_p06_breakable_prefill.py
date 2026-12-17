#!/usr/bin/env python3
"""P06 paired sustained comparison for B8 x q_len=2 transient Probe BCG."""

from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import json
import os
import statistics
import subprocess
import time
import uuid
from pathlib import Path

import e067_p02_sustained as p02
import e067_p05_r1_sustained as p05

ROOT = p05.ROOT
SERVER = p05.SERVER
OUT = ROOT / "experiments/E067-v1.0-v100-compat/evidence/p06-breakable-prefill"
ORDERS = (("P0", "P1"), ("P1", "P0"))


def _internal_states(info):
    states = info.get("internal_states") or []
    return states if isinstance(states, list) else [states]


def _prefill_bcg_stats(info):
    rows = []
    for state in _internal_states(info):
        rows.extend(state.get("e067_prefill_bcg", []))
    totals = {
        "transaction_forwards": 0,
        "qualified_probe_forwards": 0,
        "eager_forwards": 0,
        "replays": 0,
        "replayed_graph_segments": 0,
        "fallbacks": {},
        "eager_reasons": {},
    }
    for row in rows:
        for key in tuple(totals):
            if key in ("fallbacks", "eager_reasons"):
                for reason, count in row.get(key, {}).items():
                    totals[key][reason] = totals[key].get(reason, 0) + count
            else:
                totals[key] += int(row.get(key, 0))
    if rows:
        totals["runner_snapshots"] = rows
    return totals


def _decode_graph_stats(info):
    rows = []
    for state in _internal_states(info):
        rows.extend(state.get("e067_decode_graph", []))
    totals = {
        "forwards": 0,
        "replays": 0,
        "rows": 0,
        "replay_rows": 0,
        "padded_rows": 0,
        "batch_sizes": {},
        "replay_buckets": {},
        "fallbacks": {},
    }
    for row in rows:
        for key in ("forwards", "replays", "rows", "replay_rows", "padded_rows"):
            totals[key] += int(row.get(key, 0))
        for key in ("batch_sizes", "replay_buckets", "fallbacks"):
            for name, count in row.get(key, {}).items():
                totals[key][name] = totals[key].get(name, 0) + int(count)
    totals["row_coverage"] = totals["replay_rows"] / max(1, totals["rows"])
    if rows:
        totals["runner_snapshots"] = rows
    return totals


def _stats_delta(before, after):
    left = _prefill_bcg_stats(before)
    right = _prefill_bcg_stats(after)
    result = {
        key: right[key] - left[key]
        for key in (
            "transaction_forwards",
            "qualified_probe_forwards",
            "eager_forwards",
            "replays",
            "replayed_graph_segments",
        )
    }
    reasons = set(left["fallbacks"]) | set(right["fallbacks"])
    result["fallbacks"] = {
        key: right["fallbacks"].get(key, 0) - left["fallbacks"].get(key, 0)
        for key in sorted(reasons)
    }
    eager_reasons = set(left["eager_reasons"]) | set(right["eager_reasons"])
    result["eager_reasons"] = {
        key: right["eager_reasons"].get(key, 0)
        - left["eager_reasons"].get(key, 0)
        for key in sorted(eager_reasons)
    }
    result["stats_observed"] = bool(right.get("runner_snapshots"))
    return result


def _decode_stats_delta(before, after):
    graph_left = _decode_graph_stats(before)
    graph_right = _decode_graph_stats(after)
    graph_delta = {
        key: graph_right[key] - graph_left[key]
        for key in ("forwards", "replays", "rows", "replay_rows", "padded_rows")
    }
    for key in ("batch_sizes", "replay_buckets", "fallbacks"):
        names = set(graph_left[key]) | set(graph_right[key])
        graph_delta[key] = {
            name: graph_right[key].get(name, 0) - graph_left[key].get(name, 0)
            for name in sorted(names)
        }
    graph_delta["row_coverage"] = graph_delta["replay_rows"] / max(
        1, graph_delta["rows"]
    )
    graph_delta["runner_snapshots_before"] = graph_left.get("runner_snapshots", [])
    graph_delta["runner_snapshots_after"] = graph_right.get("runner_snapshots", [])
    return graph_delta


def _run_smoke_jobs(client, *, run_id, condition, jobs):
    results = []
    for start in range(0, len(jobs), 8):
        wave_jobs = jobs[start : start + 8]
        if start:
            wave_jobs = list(reversed(wave_jobs))
        def one(index, job):
            time.sleep(index * 0.01)
            return p02._request_payload(
                client,
                rid=job["rid"],
                logical_id=job["logical_request_id"],
                plan=job["plan"],
                tokens=p02.TOKENS,
                mode=condition,
                sampling_seed=job["seed"],
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(one, index, job) for index, job in enumerate(wave_jobs)]
            results.extend(future.result(timeout=900) for future in futures)
    starts = [row["started_monotonic"] for row in results]
    ends = [row["completed_monotonic"] for row in results]
    wall = max(ends) - min(starts)
    latencies = [row["elapsed_seconds"] for row in results]
    return {
        "condition": condition,
        "run_id": run_id,
        "client_workers": 8,
        "client_queue_jobs_initial": 0,
        "job_count": len(results),
        "output_tokens": sum(row["completion_tokens"] for row in results),
        "client_window_seconds": wall,
        "effective_output_tps": sum(row["completion_tokens"] for row in results) / wall,
        "job_elapsed_p50_seconds": statistics.median(latencies),
        "job_elapsed_p95_seconds": sorted(latencies)[int((len(latencies) - 1) * .95 + .5)],
        "results": sorted(results, key=lambda row: row["rid"]),
    }


def _run_condition(
    root: Path,
    experiment_id: str,
    group: int,
    label: str,
    *,
    service_label: str | None = None,
    batch_resume_enabled: bool = False,
):
    service_label = service_label or label
    run_id = f"{experiment_id}-g{group}-{service_label}"
    service_dir = root / f"group-{group}/service-{service_label}"
    service_dir.mkdir(parents=True)
    log_path = service_dir / "server.log"
    tx_path = service_dir / "transactions.jsonl"
    stage_path = service_dir / "micro-extend-stages.jsonl"
    graph_arm_path = service_dir / "graph-stats.arm"
    resume_arm_path = service_dir / "resume-profile.arm"
    observer_arm_path = service_dir / "batch-forward.arm"
    observer_path = service_dir / "batch-forward.jsonl"
    observer_targets_path = service_dir / "batch-forward-targets.txt"
    raw_logits_path = service_dir / "raw-logits.pt"
    formal_state_dir = service_dir / "formal-state"
    formal_state_boundaries_path = service_dir / "formal-state-boundaries.json"
    tl_dispatch_path = service_dir / "tl-dispatch.jsonl"
    env = dict(os.environ)
    env.update(p05.TL_ENV)
    resume_aggregate_path = env.get("SGLANG_E067_RESUME_AGGREGATE_FILE")
    if resume_aggregate_path:
        env["SGLANG_E067_RESUME_AGGREGATE_ARM_FILE"] = str(resume_arm_path)
    else:
        env.pop("SGLANG_E067_RESUME_AGGREGATE_ARM_FILE", None)
    env.update(
        {
            "E067_PYTHON": "/data/t011/venv/e067-py312/bin/python",
            "E067_PORT": str(p02.PORT),
            "E067_MAX_RUNNING_REQUESTS": "32",
            "E067_MAX_MAMBA_CACHE_SIZE": "64",
            "E067_TRANSACTION_CAPACITY": "8",
            "E067_MAX_BATCH_SIZE": "8",
            "E067_MAX_WAIT_STEPS": "16",
            "E067_CUDA_GRAPH_MAX_BS_DECODE": "32",
            "E067_P06_PREFILL_GRAPH_BUCKET": "16",
            "E067_P06_HYBRID_PREFILL_GRAPH": "1",
            "E067_P06_PREFILL_DISPATCH_STATS": "1",
            "SGLANG_E067_BATCHED_PROBE_RESUME": "1"
            if batch_resume_enabled
            else "0",
            "E067_TRANSIENT_PROBE_PREFILL_BCG": "1" if label == "P1" else "0",
            "SGLANG_E067_TRANSIENT_PROBE_PREFILL_BCG": "1"
            if label == "P1"
            else "0",
            "SGLANG_E066_HOLD_PENDING_MS": "0",
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
            "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "0" if group == 0 else "1",
            "SGLANG_E067_DISABLE_SCHEDULER_BATCH_TRACE": "1",
            "SGLANG_E067_DECODE_GRAPH_STATS": "1",
            "SGLANG_E067_DECODE_GRAPH_STATS_ARM_FILE": str(graph_arm_path),
            "SGLANG_RECORD_STEP_TIME": "1",
            "SGLANG_E066_TX_EVIDENCE_FILE": str(tx_path),
            "SGLANG_E068_SCORE_INPUTS_FILE": "/dev/null",
            "E067_RUN_ID": run_id,
        }
    )
    if group == 0:
        env["SGLANG_E067_STAGE_TIMING_FILE"] = str(stage_path)
        env["SGLANG_E067_TL_DISPATCH_FILE"] = str(tl_dispatch_path)
        env["SGLANG_E067_TL_MAPPING_CHECK"] = "1"
    else:
        env.pop("SGLANG_E067_STAGE_TIMING_FILE", None)
        env.pop("SGLANG_E067_TL_DISPATCH_FILE", None)
        env.pop("SGLANG_E067_TL_MAPPING_CHECK", None)
    env.pop("SGLANG_E067_SCHEDULER_BATCH_FILE", None)
    for key in (
        "SGLANG_TEST_MICRO_EXTEND_SAME_STEP",
        "E067_D2_RID_FILE",
        "E067_D2_TRACE_FILE",
        "E067_BATCH_FORWARD_ARM_FILE",
        "E067_BATCH_FORWARD_CAPTURE_FILE",
        "E067_BATCH_FORWARD_TARGET_RIDS_FILE",
        "SGLANG_E067_CUDA_PROFILE_MIN_HISTORY",
        "SGLANG_E067_TORCH_PROFILE_FILE",
        "SGLANG_E067_TORCH_PROFILE_MIN_HISTORY",
    ):
        env.pop(key, None)

    smoke_jobs = None
    if group == 0:
        smoke_jobs = []
        for index in range(16):
            rid = f"{run_id}-smoke-{index:02d}"
            logical_id = (
                f"p06-smoke/wave-0/logical-{index:02d}"
                if index < 8
                else f"p06-smoke/wave-1/{'long-prefix ' * (index - 5)}logical-{index:02d}"
            )
            smoke_jobs.append(
                {
                    "logical_request_id": logical_id,
                    "rid": rid,
                    "plan": [
                        {
                            "after_output_tokens": 4,
                            "mode": "transient_probe",
                            "token_ids": [101],
                            "candidate_token_ids": [1001, 1002],
                            "operation_id": f"{rid}-probe-0",
                        }
                    ],
                    "seed": 6820600 + (index % 8),
                    "repeat": 0 if index < 8 else 1,
                    "plan_digest": p02._plan_digest(
                        [
                            {
                                "after_output_tokens": 4,
                                "mode": "transient_probe",
                                "token_ids": [101],
                                "candidate_token_ids": [1001, 1002],
                            }
                        ]
                    ),
                }
            )
        observer_targets_path.write_text(
            "".join(job["rid"] + "\n" for job in smoke_jobs)
        )
        formal_state_boundaries_path.write_text(
            json.dumps({job["rid"]: job["plan"] for job in smoke_jobs}, indent=2)
            + "\n"
        )
        env.update(
            {
                "E067_BATCH_FORWARD_ARM_FILE": str(observer_arm_path),
                "E067_BATCH_FORWARD_CAPTURE_FILE": str(observer_path),
                "E067_BATCH_FORWARD_TARGET_RIDS_FILE": str(observer_targets_path),
                "E067_BATCH_FORWARD_RAW_LOGITS_FILE": str(raw_logits_path),
                "E067_BATCH_FORMAL_STATE_TRACE_DIR": str(formal_state_dir),
                "E067_FORMAL_STATE_TRACE_BOUNDARIES_FILE": str(
                    formal_state_boundaries_path
                ),
                "E067_FORMAL_STATE_TRACE_DECODE_STEP": "3",
                "E067_CAPTURE_KV_LAYER_IDS": "2,4,6,8,10,12,14,16,18,20,22",
                "E067_CAPTURE_KV_SWA_LAYER_IDS": "4,8,12,16,20",
            }
        )

    p05._gpu_is_idle()
    client = None
    proc = None
    jobs = None
    try:
        with log_path.open("w") as log:
            proc = p02._start_server(
                profile_forward=False, nsys_path=p02.NSYS, log=log, env=env
            )
            if list(proc.args) != [str(SERVER)]:
                raise RuntimeError(f"unexpected server command: {proc.args!r}")
            p05._wait_ready(proc, p02.PORT, log_path, 600)
            log_text = log_path.read_text(errors="replace")
            args = p05._server_args(log_text)
            decode_buckets = p05._parse_capture_buckets(log_text)
            expected_decode = [1, 2, 4, 8, 12, 16, 24, 32]
            if decode_buckets != expected_decode:
                raise RuntimeError(f"Decode graph buckets {decode_buckets}")
            if (
                args.get("dtype") != "float16"
                or args.get("pp_size") != 1
                or args.get("model_path") != "/var/tmp/lfm3"
                or args.get("disable_overlap_schedule") is not True
                or args.get("disable_radix_cache") is not True
                or args.get("speculative_algorithm") is not None
                or args.get("cuda_graph_max_bs_decode") != 32
            ):
                raise RuntimeError(f"server fixed config mismatch: {args}")
            config = args.get("cuda_graph_config", {})
            prefill = config.get("prefill", {})
            if prefill.get("backend") != "breakable" or prefill.get("bs") != [16]:
                raise RuntimeError(
                    "P06 requires exactly one native prefill capture bucket (16): "
                    f"resolved={prefill}"
                )

            server_info = p05._server_info(f"http://127.0.0.1:{p02.PORT}/v1")
            server_args = server_info.get("server_args") or server_info
            fixed = {
                "max_running_requests": 32,
                "micro_extend_transaction_capacity": 8,
                "max_micro_extend_batch_size": 8,
                "micro_extend_max_wait_steps": 16,
                "max_mamba_cache_size": 64,
                "page_size": 256,
                "disable_overlap_schedule": True,
                "disable_radix_cache": True,
            }
            mismatch = {
                key: (server_args.get(key), value)
                for key, value in fixed.items()
                if server_args.get(key) != value
            }
            if mismatch:
                raise RuntimeError(f"server config mismatch: {mismatch}")

            root_cmd = Path(f"/proc/{proc.pid}/cmdline").read_bytes().replace(
                b"\0", b" "
            ).decode(errors="replace")
            server_processes = (
                [(proc.pid, root_cmd)]
                if "sglang.launch_server" in root_cmd
                else []
            ) + [
                (pid, command)
                for pid, command in p05._children(proc.pid)
                if "sglang.launch_server" in command
            ]
            if not server_processes:
                raise RuntimeError("could not identify launch_server process")
            process_env = p05._process_env(server_processes[-1][0])
            expected_env = {
                **p05.TL_ENV,
                "SGLANG_E067_TRANSIENT_PROBE_PREFILL_BCG": "1"
                if label == "P1"
                else "0",
                "SGLANG_E066_HOLD_PENDING_MS": "0",
                "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
                "SGLANG_E067_DECODE_GRAPH_STATS": "1",
                "SGLANG_E067_P06_HYBRID_PREFILL_GRAPH": "1",
                "SGLANG_E067_P06_PREFILL_DISPATCH_STATS": "1",
                "SGLANG_E067_BATCHED_PROBE_RESUME": "1"
                if batch_resume_enabled
                else "0",
            }
            env_mismatch = {
                key: (process_env.get(key), value)
                for key, value in expected_env.items()
                if process_env.get(key) != value
            }
            if env_mismatch:
                raise RuntimeError(f"service env mismatch: {env_mismatch}")
            if group != 0 and process_env.get("SGLANG_E067_STAGE_TIMING_FILE"):
                raise RuntimeError(
                    "formal performance service unexpectedly has per-forward stage logging enabled"
                )

            base_url = f"http://127.0.0.1:{p02.PORT}/v1"
            client = p02._client(base_url)
            warm_jobs = p05._warmup_jobs(experiment_id, f"g{group}-{label}")
            warmup = p02._run_jobs(
                client, run_id=run_id, condition=label, jobs=warm_jobs
            )
            (service_dir / "warmup.json").write_text(
                json.dumps(warmup, indent=2) + "\n"
            )
            if smoke_jobs is not None:
                observer_arm_path.touch()
            graph_arm_path.touch()
            if resume_aggregate_path:
                resume_arm_path.touch()
            p05._trigger_graph_arm(client)
            p05._wait_graph_armed(log_path, proc)
            before = p05._server_info(base_url)
            metrics_url = base_url.rsplit("/v1", 1)[0] + "/metrics"
            before_metrics = p05.LOCAL_HTTP.get(metrics_url, timeout=30)
            before_metrics.raise_for_status()
            (service_dir / "metrics-before.prom").write_text(before_metrics.text)

            jobs = smoke_jobs or p02._jobs(p05.PLAN_DIR, run_id, label, repeats=3)
            expected_jobs = 16 if smoke_jobs is not None else 96
            if len(jobs) != expected_jobs:
                raise RuntimeError(f"expected {expected_jobs} jobs, got {len(jobs)}")
            result = (
                _run_smoke_jobs(client, run_id=run_id, condition=label, jobs=jobs)
                if smoke_jobs is not None
                else p02._run_jobs(client, run_id=run_id, condition=label, jobs=jobs)
            )
            if smoke_jobs is None and (
                result["output_tokens"] != 24576 or result["client_workers"] != 32
            ):
                raise RuntimeError(f"workload mismatch: {result}")
            operations = sum(len(row["observed_operations"]) for row in result["results"])
            expected_operations = 16 if smoke_jobs is not None else 795
            if operations != expected_operations:
                raise RuntimeError(f"{label} observed {operations} operations")
            after = p05._server_info(base_url)
            if resume_aggregate_path:
                states = after.get("internal_states") or []
                resume_snapshots = [
                    state.pop("e067_micro_extend_resume")
                    for state in states
                    if state.get("e067_micro_extend_resume") is not None
                ]
                if len(resume_snapshots) != 1:
                    raise RuntimeError(
                        "expected one active TP resume aggregate, got "
                        f"{len(resume_snapshots)}"
                    )
                aggregate = resume_snapshots[0]
                aggregate["event"] = "micro_extend_resume_aggregate"
                aggregate["aggregate_arm_monotonic"] = time.monotonic()
                Path(resume_aggregate_path).write_text(
                    json.dumps(aggregate, separators=(",", ":")) + "\n"
                )
            after_metrics = p05.LOCAL_HTTP.get(metrics_url, timeout=30)
            after_metrics.raise_for_status()
            (service_dir / "metrics-after.prom").write_text(after_metrics.text)
            result.update(
                source_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                server_args=args,
                server_internal_states_before=before.get("internal_states"),
                server_internal_states_after=after.get("internal_states"),
                p06_prefill_bcg_stats_delta=_stats_delta(before, after),
                decode_graph_stats_delta=_decode_stats_delta(before, after),
                plans=[
                    {
                        key: job[key]
                        for key in (
                            "rid",
                            "logical_request_id",
                            "seed",
                            "repeat",
                            "plan_digest",
                        )
                    }
                    for job in jobs
                ],
                decode_graph_buckets=decode_buckets,
            )
            measured_rids = {job["rid"] for job in jobs}
            tx_lines = [
                json.loads(line)
                for line in tx_path.read_text().splitlines()
                if line.strip()
            ] if tx_path.exists() else []
            measured_tx = [row for row in tx_lines if row.get("rid") in measured_rids]
            result["measured_transaction_events"] = len(measured_tx)
            dispatch_stats = result["p06_prefill_bcg_stats_delta"]
            if not dispatch_stats.get("stats_observed"):
                raise RuntimeError(f"{label} has no P06 final-dispatch statistics")
            transaction_forward_ids = {
                row.get("forward_batch_id")
                for row in measured_tx
                if row.get("forward_batch_id")
            }
            if dispatch_stats["transaction_forwards"] != len(
                transaction_forward_ids
            ):
                raise RuntimeError(
                    f"{label} dispatch counter/ledger mismatch: "
                    f"stats={dispatch_stats['transaction_forwards']} "
                    f"ledger={len(transaction_forward_ids)}"
                )
            if label == "P0":
                if (
                    dispatch_stats["replays"] != 0
                    or dispatch_stats["eager_forwards"]
                    != dispatch_stats["transaction_forwards"]
                ):
                    raise RuntimeError(
                        f"P0 must execute every transaction eagerly: {dispatch_stats}"
                    )
            else:
                if (
                    dispatch_stats["replays"] <= 0
                    or dispatch_stats["replays"]
                    > dispatch_stats["qualified_probe_forwards"]
                    or dispatch_stats["qualified_probe_forwards"]
                    > dispatch_stats["transaction_forwards"]
                    or dispatch_stats["eager_forwards"]
                    + dispatch_stats["replays"]
                    != dispatch_stats["transaction_forwards"]
                    or sum(dispatch_stats["fallbacks"].values())
                    != dispatch_stats["eager_forwards"]
                ):
                    raise RuntimeError(
                        f"P1 dispatch accounting is incomplete: {dispatch_stats}"
                    )
            (service_dir / f"{service_label}-sustained.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            (service_dir / "transaction-measured.jsonl").write_text(
                "".join(
                    json.dumps(row, separators=(",", ":")) + "\n"
                    for row in measured_tx
                )
            )
            (service_dir / "plans.json").write_text(
                json.dumps(jobs, indent=2) + "\n"
            )
            if smoke_jobs is not None:
                observed = [
                    json.loads(line)
                    for line in observer_path.read_text().splitlines()
                    if line.strip()
                ] if observer_path.exists() else []
                full_b8 = [
                    row
                    for row in observed
                    if row.get("forward_kind") == "transaction"
                    and row.get("batch_size") == 8
                    and row.get("extend_seq_lens") == [2] * 8
                    and len(row.get("rids", ())) == 8
                ]
                (service_dir / "batch-forward-measured.jsonl").write_text(
                    "".join(
                        json.dumps(row, separators=(",", ":")) + "\n"
                        for row in observed
                    )
                )
                expected_member_sets = [
                    {job["rid"] for job in jobs[index : index + 8]}
                    for index in (0, 8)
                ]
                observed_member_sets = [set(row.get("rids", ())) for row in full_b8]
                if len(full_b8) != 2 or sorted(map(sorted, observed_member_sets)) != sorted(map(sorted, expected_member_sets)):
                    raise RuntimeError(
                        f"{label} smoke expected two disjoint B8 x q2 transactions, "
                        f"got {observed_member_sets}"
                    )
                full_b8.sort(
                    key=lambda row: min(
                        int(rid.rsplit("-", 1)[1]) for rid in row["rids"]
                    )
                )
                observed_graph_route = [bool(row.get("can_run_graph")) for row in full_b8]
                expected_graph_route = label == "P1"
                if observed_graph_route != [expected_graph_route] * 2:
                    raise RuntimeError(
                        f"{label} smoke graph route mismatch: "
                        f"can_run_graph={observed_graph_route}, "
                        f"expected={expected_graph_route}"
                    )
                stats = result["p06_prefill_bcg_stats_delta"]
                if not stats.get("stats_observed"):
                    raise RuntimeError(f"{label} smoke has no dispatch stats: {stats}")
                if stats["transaction_forwards"] != 2:
                    raise RuntimeError(
                        f"{label} smoke expected two counted transaction forwards: {stats}"
                    )
                if label == "P0":
                    if stats["replays"] != 0 or stats["eager_forwards"] != 2:
                        raise RuntimeError(
                            f"P0 smoke must prove two eager transaction forwards: {stats}"
                        )
                else:
                    if (
                        stats["qualified_probe_forwards"] != 2
                        or stats["replays"] != 2
                        or stats["eager_forwards"] != 0
                        or stats["replayed_graph_segments"] <= 0
                        or len(list(service_dir.glob("raw-logits-*.pt"))) != 2
                    ):
                        raise RuntimeError(
                            f"P1 smoke did not prove two BCG replays and raw logits: {stats}"
                        )
                    if (
                        full_b8[0].get("transaction_req_rows")
                        == full_b8[1].get("transaction_req_rows")
                        or full_b8[0].get("full_req_to_token_mapping")
                        == full_b8[1].get("full_req_to_token_mapping")
                        or full_b8[0].get("positions")
                        == full_b8[1].get("positions")
                    ):
                        raise RuntimeError(
                            "second replay did not change temporary row order, positions, "
                            "and physical KV mapping"
                        )
                state_files = list(formal_state_dir.glob("*-decode-003.pt"))
                if len(state_files) != 16:
                    raise RuntimeError(
                        f"{label} smoke captured {len(state_files)}/16 pre-transaction states"
                    )
                final_events = {}
                for row in measured_tx:
                    if row.get("snapshot_stage") == "after_cleanup":
                        final_events[row["rid"]] = row.get("decision")
                if final_events != {rid: "discard" for rid in measured_rids}:
                    raise RuntimeError(
                        f"smoke operations did not all complete Discard cleanup: {final_events}"
                    )
            print(
                json.dumps(
                    {
                        "condition": service_label,
                        "p06_graph_condition": label,
                        "run_id": run_id,
                        "requests": result["job_count"],
                        "tokens": result["output_tokens"],
                        "wall": result["client_window_seconds"],
                        "tps": result["effective_output_tps"],
                        "p50": result["job_elapsed_p50_seconds"],
                        "p95": result["job_elapsed_p95_seconds"],
                        "bcg": result["p06_prefill_bcg_stats_delta"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    finally:
        if client is not None:
            client.close()
        if proc is not None:
            p02._stop_server(proc)
        p05._gpu_is_idle()

    result["decode_graph_aggregate"] = (
        p05._graph_aggregate(log_path.read_text(errors="replace"))
        if group != 0
        else None
    )
    (service_dir / f"{service_label}-sustained.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )

    return {
        "condition": service_label,
        "p06_graph_condition": label,
        "run_id": run_id,
        "effective_output_tps": result["effective_output_tps"],
        "client_window_seconds": result["client_window_seconds"],
        "job_elapsed_p50_seconds": result["job_elapsed_p50_seconds"],
        "job_elapsed_p95_seconds": result["job_elapsed_p95_seconds"],
        "p06_prefill_bcg_stats_delta": result["p06_prefill_bcg_stats_delta"],
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=p02.PORT)
    parser.add_argument("--plans-dir", type=Path, default=p05.PLAN_DIR)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--tl-dispatch-only",
        action="store_true",
        help="Validate B8 TileLang dispatch and mapping traces without numerical comparison.",
    )
    parser.add_argument(
        "--analyze-smoke-dir",
        type=Path,
        help="Analyze completed P0/P1 smoke artifacts offline without starting a service.",
    )
    parser.add_argument(
        "--smoke-from-eager-dir",
        type=Path,
        help="Reuse a completed P0 diagnostic service directory and run only P1.",
    )
    args = parser.parse_args()
    p02.PORT = args.port
    p05.PLAN_DIR = args.plans_dir
    if args.analyze_smoke_dir:
        root = args.analyze_smoke_dir
        manifest = json.loads((root / "experiment.json").read_text())
        experiment_id = manifest["experiment_id"]
    else:
        experiment_id = args.run_id or (
            dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid.uuid4().hex[:10]
        )
        root = OUT / experiment_id
        root.mkdir(parents=True, exist_ok=False)
        manifest = {
            "experiment_id": experiment_id,
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "baseline_commit": "8527f201bc6b9e3f7730b5cba50cac859ea71679",
            "orders": [list(order) for order in ORDERS],
            "fixed_workload": {
                "requests": 96,
                "workers": 32,
                "output_tokens_per_request": 256,
                "output_tokens": 24576,
                "operations": 795,
                "plans_dir": str(p05.PLAN_DIR),
                "seeds": [6732401, 6732402, 6732403],
            },
            "tilelang_environment": p05.TL_ENV,
            "measurement": "P05 _jobs/_run_jobs; 32 clients drain 96 queued jobs",
            "conditions": {},
        }
        (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.analyze_smoke_dir or args.smoke_only or args.smoke_from_eager_dir:
        if not args.analyze_smoke_dir:
            labels = ("P1",) if args.smoke_from_eager_dir else ("P0", "P1")
            for label in labels:
                print(f"Starting smoke: {label}", flush=True)
                manifest["conditions"][f"smoke-{label}"] = _run_condition(
                    root, experiment_id, 0, label
                )
                (root / "experiment.json").write_text(
                    json.dumps(manifest, indent=2) + "\n"
                )
        p0_service_dir = (
            args.smoke_from_eager_dir
            if args.smoke_from_eager_dir
            else root / "group-0/service-P0"
        )
        outputs = {
            "P0": json.loads((p0_service_dir / "P0-sustained.json").read_text()),
            "P1": json.loads(
                (root / "group-0/service-P1/P1-sustained.json").read_text()
            ),
        }
        by_logical = {
            label: {row["logical_request_id"]: row for row in data["results"]}
            for label, data in outputs.items()
        }
        comparisons = []
        import torch

        raw_records = {}
        for label in ("P0", "P1"):
            service_dir = p0_service_dir if label == "P0" else root / "group-0/service-P1"
            capture_path = service_dir / "batch-forward-measured.jsonl"
            records = [
                json.loads(line)
                for line in capture_path.read_text().splitlines()
                if line.strip()
            ]
            matches = [
                row
                for row in records
                if row.get("forward_kind") == "transaction"
                and row.get("batch_size") == 8
                and row.get("extend_seq_lens") == [2] * 8
            ]
            if len(matches) != 2:
                raise RuntimeError(
                    f"{label} observer captured {len(matches)} full B8 x q2 batches"
                )
            raw_records[label] = sorted(
                matches,
                key=lambda record: min(
                    int(rid.rsplit("-", 1)[1]) for rid in record["rids"]
                ),
            )
        tl_dispatch_summary = {}
        expected_layers = tuple(range(2, 23, 2))
        expected_paths = {
            layer_id: "tilelang_full" if layer_id % 4 == 2 else "tilelang_swa"
            for layer_id in expected_layers
        }
        for label in ("P0", "P1"):
            service_dir = (
                p0_service_dir
                if label == "P0"
                else root / "group-0/service-P1"
            )
            dispatch_path = service_dir / "tl-dispatch.jsonl"
            if not dispatch_path.exists():
                raise RuntimeError(f"{label} smoke has no TileLang dispatch trace")
            dispatch_rows = [
                json.loads(line)
                for line in dispatch_path.read_text().splitlines()
                if line.strip()
            ]
            transaction_rows = [
                row for row in dispatch_rows if row.get("transaction_marker")
            ]
            ledger_rows = [
                json.loads(line)
                for line in (service_dir / "transaction-measured.jsonl")
                .read_text()
                .splitlines()
                if line.strip()
            ]
            expected_forward_ids = {
                row["forward_batch_id"]
                for row in ledger_rows
                if row.get("snapshot_stage") == "decision"
            }
            ledger_members = {
                row["forward_batch_id"]: frozenset(
                    member["rid"] for member in row.get("forward_batch_members", [])
                )
                for row in ledger_rows
                if row.get("snapshot_stage") == "decision"
            }
            observed_members = {
                frozenset(row["rids"]) for row in raw_records[label]
            }
            if len(expected_forward_ids) != len(raw_records[label]):
                raise RuntimeError(
                    f"{label} measured ledger has {len(expected_forward_ids)} "
                    "transaction forwards for its observed B8 batches"
                )
            if set(ledger_members.values()) != observed_members:
                raise RuntimeError(
                    f"{label} ledger operation members differ from observed B8 members"
                )
            rows_by_forward = collections.defaultdict(list)
            for row in transaction_rows:
                rows_by_forward[row["forward_batch_id"]].append(row)
            actual_forward_ids = {
                forward_id
                for forward_id in rows_by_forward
                if forward_id in expected_forward_ids
            }
            if actual_forward_ids != expected_forward_ids:
                raise RuntimeError(
                    f"{label} TileLang trace does not match measured B8 forward IDs: "
                    f"expected={expected_forward_ids}, actual={actual_forward_ids}"
                )
            for forward_id in actual_forward_ids:
                rows = rows_by_forward[forward_id]
                counts = collections.Counter(row.get("layer_id") for row in rows)
                actual_paths = {row["layer_id"]: row.get("path") for row in rows}
                if counts != collections.Counter({layer_id: 1 for layer_id in expected_layers}):
                    raise RuntimeError(
                        f"{label}/{forward_id} did not dispatch every attention layer once: "
                        f"{counts}"
                    )
                if actual_paths != expected_paths:
                    raise RuntimeError(
                        f"{label}/{forward_id} FULL/SWA TileLang paths differ: "
                        f"{actual_paths}"
                    )
                for row in rows:
                    if (
                        row.get("batch_size") != 8
                        or row.get("extend_lens") != [2] * 8
                        or row.get("mapping_check_enabled") is not True
                        or row.get("mapping_matches_expected") is not True
                        or len(row.get("physical_mapping") or []) != 8
                    ):
                        raise RuntimeError(
                            f"{label}/{forward_id}/layer {row.get('layer_id')} "
                            f"has invalid TileLang dispatch or live mapping: {row}"
                        )
            if any(row.get("path") == "triton_fallback" for row in transaction_rows):
                raise RuntimeError(f"{label} B8 transaction used a Triton fallback")
            tl_dispatch_summary[label] = {
                "forward_ids": sorted(actual_forward_ids),
                "attention_layers_per_forward": len(expected_layers),
                "layer_paths": expected_paths,
                "tilelang_full_records": sum(
                    row.get("path") == "tilelang_full"
                    and row.get("forward_batch_id") in actual_forward_ids
                    for row in transaction_rows
                ),
                "tilelang_swa_records": sum(
                    row.get("path") == "tilelang_swa"
                    and row.get("forward_batch_id") in actual_forward_ids
                    for row in transaction_rows
                ),
                "mapping_checks_passed": sum(
                    row.get("forward_batch_id") in actual_forward_ids
                    for row in transaction_rows
                ),
                "fallback_records": sum(
                    row.get("path") == "triton_fallback"
                    and row.get("forward_batch_id") in actual_forward_ids
                    for row in transaction_rows
                ),
            }
        if args.tl_dispatch_only:
            summary = {
                "experiment_id": experiment_id,
                "source_commit": manifest["source_commit"],
                "tilelang_dispatch": tl_dispatch_summary,
                "numerical_comparison": "not_run_by_design",
            }
            (root / "tilelang-dispatch-summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            print(json.dumps(summary, indent=2), flush=True)
            return
        forward_layouts = {
            label: [
                {
                    "rids": record["rids"],
                    "temporary_req_rows": record["transaction_req_rows"],
                    "temporary_mamba_slots": record["transaction_mamba_slots"],
                    "seq_lens_cpu": record["extend_seq_lens_cpu"],
                    "positions": record["positions"],
                    "out_cache_loc": record["out_cache_loc"],
                    "full_req_to_token_mapping": record[
                        "full_req_to_token_mapping"
                    ],
                }
                for record in raw_records[label]
            ]
            for label in ("P0", "P1")
        }
        raw_comparisons = []
        raw_max_abs_diff = 0.0
        raw_argmax_equal = True
        for wave_index in range(2):
            aligned = {}
            row_orders = {}
            for label in ("P0", "P1"):
                record = raw_records[label][wave_index]
                row_orders[label] = [
                    int(rid.rsplit("-", 1)[1]) for rid in record["rids"]
                ]
                tensor = torch.load(
                    record["raw_logits_file"], map_location="cpu", weights_only=True
                )
                if len(record["rids"]) != 8 or tensor.shape[0] != 8:
                    raise RuntimeError(
                        f"{label} wave {wave_index} raw-logit rows ambiguous: "
                        f"rids={record['rids']}, logits={tuple(tensor.shape)}"
                    )
                order = sorted(
                    range(8),
                    key=lambda index: int(record["rids"][index].rsplit("-", 1)[1]),
                )
                aligned[label] = tensor[order]
            if row_orders["P0"] != row_orders["P1"]:
                raise RuntimeError(
                    f"P0/P1 actual B8 member row order differs in wave {wave_index}: "
                    f"{row_orders}"
                )
            if aligned["P0"].shape != aligned["P1"].shape:
                raise RuntimeError(f"raw transaction logits shape mismatch in wave {wave_index}")
            wave_diff = float((aligned["P0"] - aligned["P1"]).abs().max().item())
            wave_argmax_equal = bool(
                torch.equal(aligned["P0"].argmax(-1), aligned["P1"].argmax(-1))
            )
            raw_max_abs_diff = max(raw_max_abs_diff, wave_diff)
            raw_argmax_equal = raw_argmax_equal and wave_argmax_equal
            raw_comparisons.append(
                {
                    "wave": wave_index,
                    "shape": list(aligned["P0"].shape),
                    "actual_member_row_order_equal": True,
                    "max_abs_diff": wave_diff,
                    "argmax_equal": wave_argmax_equal,
                }
            )
        for logical_id in sorted(by_logical["P0"]):
            left = by_logical["P0"][logical_id]
            right = by_logical["P1"][logical_id]
            if left["prompt_token_ids"] != right["prompt_token_ids"]:
                raise RuntimeError(f"smoke prompt mismatch for {logical_id}")
            if left["response_token_ids"] != right["response_token_ids"]:
                raise RuntimeError(f"smoke Decode output mismatch for {logical_id}")
            left_ops = left["observed_operations"]
            right_ops = right["observed_operations"]
            if len(left_ops) != 1 or len(right_ops) != 1:
                raise RuntimeError(f"smoke Probe result missing for {logical_id}")
            left_scores = left_ops[0].get("result")
            right_scores = right_ops[0].get("result")
            if (
                not isinstance(left_scores, list)
                or not isinstance(right_scores, list)
                or len(left_scores) != len(right_scores)
            ):
                raise RuntimeError(
                    f"SDK Probe result has no comparable score arrays for {logical_id}: "
                    f"{left_ops[0]} / {right_ops[0]}"
                )
            score_diffs = [
                abs(float(left) - float(right))
                for left, right in zip(left_scores, right_scores)
            ]
            if max(score_diffs) > 0.02:
                raise RuntimeError(
                    f"Eager/BCG SDK score delta exceeds 0.02 for {logical_id}: {score_diffs}"
                )
            comparisons.append(
                {
                    "logical_request_id": logical_id,
                    "prompt_token_count": len(left["prompt_token_ids"]),
                    "output_tokens_equal": True,
                    "eager_operation_result": left_ops[0],
                    "bcg_operation_result": right_ops[0],
                    "comparable_score_differences": score_diffs,
                }
            )
        state_comparisons = []
        for logical_id in sorted(by_logical["P0"]):
            p0_result = by_logical["P0"][logical_id]
            p1_result = by_logical["P1"][logical_id]
            p0_state_path = (
                p0_service_dir
                / "formal-state"
                / f"{p0_result['rid']}-decode-003.pt"
            )
            p1_state_path = (
                root
                / "group-0/service-P1/formal-state"
                / f"{p1_result['rid']}-decode-003.pt"
            )
            p0_meta = json.loads(p0_state_path.with_suffix(".pt.json").read_text())
            p1_meta = json.loads(p1_state_path.with_suffix(".pt.json").read_text())
            p0_state = torch.load(p0_state_path, map_location="cpu", weights_only=True)
            p1_state = torch.load(p1_state_path, map_location="cpu", weights_only=True)
            if p0_state.keys() != p1_state.keys():
                raise RuntimeError(f"pre-transaction state keys differ for {logical_id}")
            tensor_diffs = {}
            for name in p0_state:
                if p0_state[name].shape != p1_state[name].shape:
                    raise RuntimeError(f"state tensor shape differs for {logical_id}: {name}")
                tensor_diffs[name] = (
                    float((p0_state[name].float() - p1_state[name].float()).abs().max())
                    if p0_state[name].numel()
                    else 0.0
                )
            state_comparisons.append(
                {
                    "logical_request_id": logical_id,
                    "same_formal_history": (
                        p0_meta["request_history_token_ids"]
                        == p1_meta["request_history_token_ids"]
                    ),
                    "same_prefix_length": p0_meta["prefix_len"] == p1_meta["prefix_len"],
                    "same_state_shapes": p0_meta["state_shapes"] == p1_meta["state_shapes"],
                    "physical_prefix_mapping_equal": (
                        p0_meta["prefix_cache_indices"]
                        == p1_meta["prefix_cache_indices"]
                    ),
                    "max_abs_difference_by_tensor": tensor_diffs,
                    "all_state_tensors_bitwise_equal": all(value == 0 for value in tensor_diffs.values()),
                }
            )
        if not all(row["same_formal_history"] and row["same_prefix_length"] for row in state_comparisons):
            raise RuntimeError("P0/P1 formal pre-transaction histories or positions differ")
        if not all(row["all_state_tensors_bitwise_equal"] for row in state_comparisons):
            raise RuntimeError("P0/P1 Conv/Mamba/KV state differs before the Probe transaction")
        smoke_report = {
            "experiment_id": experiment_id,
            "source_commit": manifest["source_commit"],
            "reused_p0_service_dir": str(p0_service_dir),
            "eager_vs_bcg_same_sdk_prompts_and_outputs": True,
            "raw_logits_per_wave": raw_comparisons,
            "raw_logits_max_abs_diff": raw_max_abs_diff,
            "raw_logits_argmax_equal": raw_argmax_equal,
            "forward_layouts": forward_layouts,
            "per_request": comparisons,
            "pre_transaction_state_comparisons": state_comparisons,
            "bcg_stats": outputs["P1"]["p06_prefill_bcg_stats_delta"],
            "tilelang_dispatch": tl_dispatch_summary,
            "prefill_cuda_graph_config_equal": (
                outputs["P0"]["server_args"].get("cuda_graph_config", {}).get("prefill")
                == outputs["P1"]["server_args"].get("cuda_graph_config", {}).get("prefill")
            ),
        }
        if not smoke_report["prefill_cuda_graph_config_equal"]:
            raise RuntimeError("P0/P1 ordinary Prefill graph configuration differs")
        (root / "smoke-comparison.json").write_text(
            json.dumps(smoke_report, indent=2) + "\n"
        )
        print(json.dumps(smoke_report, indent=2))
        return
    for group, order in enumerate(ORDERS, start=1):
        group_dir = root / f"group-{group}"
        group_dir.mkdir()
        for label in order:
            print(f"Starting group {group}: {label}", flush=True)
            manifest["conditions"][f"group-{group}-{label}"] = _run_condition(
                root, experiment_id, group, label
            )
            (root / "experiment.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
    print(json.dumps({"experiment_id": experiment_id, "root": str(root)}, indent=2))


if __name__ == "__main__":
    main()
