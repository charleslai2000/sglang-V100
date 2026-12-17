#!/usr/bin/env python3
"""Run isolated, server-side controlled A/B/C trials for E067."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import threading
import time
import uuid
from pathlib import Path

import requests
import httpx
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "experiments/E067-v1.0-v100-compat/tools"
SERVER = TOOLS / "run_paged_server.sh"
RUN_ISOLATED = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
DEFAULT_PLANS = ROOT / "experiments/E067-v1.0-v100-compat/evidence/dynamic-ab-c32-t8-2026-12-15"

# The host exports a corporate HTTP proxy. SDK calls to the local server must
# bypass it explicitly; NO_PROXY CIDR parsing differs between HTTP stacks.
LOCAL_HTTP = requests.Session()
LOCAL_HTTP.trust_env = False


def _extra(choice, name):
    value = getattr(choice, name, None)
    if value is not None:
        return value
    return (getattr(choice, "model_extra", None) or {}).get(name)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _plan_digest(plan) -> str:
    content = [
        {k: v for k, v in step.items() if k != "operation_id"}
        for step in plan
    ]
    return hashlib.sha256(_canonical(content).encode()).hexdigest()


def _load_plans(directory: Path, repeat: int, requests_count: int) -> dict[str, list[dict]]:
    path = directory / f"plans-r{repeat}.json"
    raw = json.loads(path.read_text())
    if len(raw) != requests_count:
        raise RuntimeError(f"{path}: {len(raw)} plans, expected {requests_count}")
    plans = {}
    for index, plan in enumerate(raw.values()):
        copied = [
            {key: value for key, value in step.items() if key != "operation_id"}
            for step in plan
        ]
        plans[f"logical-{index:03d}"] = copied
    return plans


def _request_payload(client, *, rid, logical_id, plan, tokens, mode, sampling_seed):
    context = {
        "source_system_file": "experiments/prompts/system-01.md",
        "source_user_file": "experiments/prompts/user-01.md",
        "runtime_test_plan": plan,
        "final_after_output_tokens": tokens,
    }
    extra = {
        "rid": rid,
        "return_token_ids": True,
        "return_prompt_token_ids": True,
    }
    if mode != "A":
        extra["cognitive_operation"] = {
            "operation_id": f"{rid}-runtime",
            "output_type": "CognitiveReasoning",
            "output_protocol": "CognitiveOutput",
            "constraint_level": "basic",
            "max_new_tokens": max(128, tokens),
            "context": context,
        }
    sent_at = time.monotonic()
    sent_epoch = time.time()
    response = client.chat.completions.create(
        model="lfm3",
        messages=[
            {"role": "system", "content": ""},
            {"role": "user", "content": f"independent randomized request {logical_id}"},
        ],
        max_tokens=tokens,
        temperature=0,
        seed=sampling_seed,
        stream=False,
        extra_body=extra,
    )
    completed_at = time.monotonic()
    completed_epoch = time.time()
    choice = response.choices[0]
    output_ids = list(choice.response_token_ids or [])
    prompt_ids = list(choice.prompt_token_ids or [])
    operations = _extra(choice, "cognitive_operation_results") or []
    expected_ids = [step["operation_id"] for step in plan]
    observed_ids = [op.get("operation_id") for op in operations]
    valid = (
        len(output_ids) == tokens
        and response.usage is not None
        and response.usage.completion_tokens == tokens
        and choice.finish_reason == "length"
        and (mode == "A" or observed_ids == expected_ids)
    )
    if not valid:
        raise RuntimeError(
            f"invalid response rid={rid}: finish={choice.finish_reason}, "
            f"output={len(output_ids)}, observed_ops={len(observed_ids)}, "
            f"expected_ops={len(expected_ids)}"
        )
    return {
        "rid": rid,
        "logical_request_id": logical_id,
        "sampling_seed": sampling_seed,
        "prompt_token_ids": prompt_ids,
        "response_token_ids": output_ids,
        "completion_tokens": response.usage.completion_tokens,
        "prompt_tokens": response.usage.prompt_tokens,
        "finish_reason": choice.finish_reason,
        "started_monotonic": sent_at,
        "completed_monotonic": completed_at,
        "started_epoch": sent_epoch,
        "completed_epoch": completed_epoch,
        "elapsed_seconds": completed_at - sent_at,
        "planned_operations": plan if mode != "A" else [],
        "observed_operations": operations,
        "operation_ids_match": mode == "A" or observed_ids == expected_ids,
    }


def _run_round(client, *, run_id, condition, repeat_label, plans, seed, tokens, warmup):
    prepared = []
    for index, (logical_id, template) in enumerate(plans.items()):
        rid = f"{run_id}-{condition}-{repeat_label}-q{index:03d}"
        plan = [
            {**step, "operation_id": f"{rid}-probe-{op_index}"}
            for op_index, step in enumerate(template)
        ]
        prepared.append((logical_id, rid, plan, seed * 100 + index))

    rid_file = os.environ.get("E067_D2_RID_FILE")
    if rid_file:
        Path(rid_file).write_text("\n".join(item[1] for item in prepared) + "\n")

    gate = threading.Event()
    def request_one(item):
        gate.wait()
        return _request_payload(
            client,
            rid=item[1],
            logical_id=item[0],
            plan=item[2],
            tokens=tokens,
            mode=condition,
            sampling_seed=item[3],
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prepared)) as executor:
        futures = [executor.submit(request_one, item) for item in prepared]
        gate.set()
        results = [future.result(timeout=900) for future in futures]
    wall_start = min(row["started_epoch"] for row in results)
    wall_end = max(row["completed_epoch"] for row in results)
    starts = [row["started_monotonic"] for row in results]
    ends = [row["completed_monotonic"] for row in results]
    duration = max(ends) - min(starts)
    total_outputs = sum(row["completion_tokens"] for row in results)
    return {
        "condition": condition,
        "repeat": repeat_label,
        "seed": seed,
        "run_id": run_id,
        "warmup": warmup,
        "wall_start_epoch": wall_start,
        "wall_end_epoch": wall_end,
        "client_window_seconds": duration,
        "client_start_monotonic": min(starts),
        "client_end_monotonic": max(ends),
        "output_tokens": total_outputs,
        "effective_output_tps": total_outputs / duration,
        "request_elapsed_seconds": [row["elapsed_seconds"] for row in results],
        "request_elapsed_p50_seconds": statistics.median(
            row["elapsed_seconds"] for row in results
        ),
        "request_elapsed_p95_seconds": sorted(
            row["elapsed_seconds"] for row in results
        )[int((len(results) - 1) * 0.95 + 0.5)],
        "tpod_reported": False,
        "latency_label": "end-to-end response time; first-token time unavailable",
        "operation_count": sum(len(row["observed_operations"]) for row in results),
        "plan_digests": {
            logical_id: _plan_digest(plan)
            for logical_id, _, plan, _ in prepared
        },
        "results": results,
    }


def _server_info(base_url):
    response = LOCAL_HTTP.get(base_url.rsplit("/v1", 1)[0] + "/server_info", timeout=30)
    response.raise_for_status()
    return response.json()


def _step_time_delta(before_states, after_states):
    def collect(states):
        out = {}
        for state in states or []:
            for batch_size, values in state.get("step_time_dict", {}).items():
                out.setdefault(str(batch_size), []).extend(float(x) for x in values)
        return out

    before = collect(before_states)
    after = collect(after_states)
    delta = {}
    for batch_size, values in after.items():
        prior = before.get(batch_size, [])
        new_values = values[len(prior) :] if values[: len(prior)] == prior else values
        delta[batch_size] = {
            "sample_count": len(new_values),
            "step_seconds_mean": statistics.fmean(new_values) if new_values else None,
            "step_seconds_p50": statistics.median(new_values) if new_values else None,
            "step_seconds_samples": new_values,
        }
    return delta


def _wait_ready(proc, port, log_path, timeout):
    url = f"http://127.0.0.1:{port}/ready"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"server exited {code}; see {log_path}")
        tail = log_path.read_text(errors="replace")[-65536:]
        if "Scheduler hit an exception:" in tail:
            raise RuntimeError(f"scheduler failed during startup; see {log_path}")
        try:
            response = LOCAL_HTTP.get(url, timeout=2)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError(f"server not ready after {timeout}s; see {log_path}")


def _stop_server(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    deadline = time.monotonic() + 30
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
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.25)
    raise RuntimeError(f"server process group {proc.pid} did not exit")


def _decode_telemetry(log_path: Path, start_epoch: float, end_epoch: float):
    pattern = re.compile(
        r"\[(?P<time>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*?"
        r"Decode batch.*?#running-req: (?P<running>\d+).*?"
        r"cuda graph: (?P<graph>True|False), gen throughput \(token/s\): (?P<tps>[\d.]+)"
    )
    rows = []
    for line in log_path.read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        timestamp = dt.datetime.strptime(match["time"], "%Y-%m-%d %H:%M:%S").timestamp()
        if start_epoch <= timestamp <= end_epoch:
            rows.append({
                "epoch": timestamp,
                "running_requests": int(match["running"]),
                "cuda_graph": match["graph"] == "True",
                "gen_throughput_tokens_per_second": float(match["tps"]),
                "raw": line,
            })
    return rows


def _gpu_is_idle():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    matching = [line for line in lines if "GPU-eaeb0cc6-58aa-8413-bef3-7fb075992189" in line]
    if not matching or any(int(line.rsplit(",", 1)[1].strip()) > 32 for line in matching):
        raise RuntimeError(f"V100 not idle before service start: {output}")


def _validate_d2_observer(trace_path, expected_rids):
    events = [json.loads(line) for line in Path(trace_path).read_text().splitlines() if line]
    rows = [row for row in events if row.get("event") == "decode_sample"]
    if not rows:
        raise RuntimeError(f"D2 observer emitted no Decode samples: {trace_path}")
    seen = {row.get("rid") for row in rows}
    missing = sorted(set(expected_rids) - seen)
    if missing:
        raise RuntimeError(f"D2 observer missed prepared RIDs: {missing}")
    required = (
        "raw_top2", "penalty_applied_top2_before_grammar", "penalizers_before_sample",
        "sampling_params", "sampled_token", "output_index", "req_pool_index",
        "batch_rids", "position", "input_token", "output_history_sha256",
        "runtime_phase", "operation_seq",
    )
    incomplete = [row for row in rows if any(key not in row for key in required)]
    if incomplete:
        raise RuntimeError(f"D2 observer records missing required fields: {incomplete[0]}")
    by_rid = {rid: sorted(row["output_index"] for row in rows if row["rid"] == rid) for rid in seen}
    bad_coverage = {
        rid: (indices[0] if indices else None, indices[-1] if indices else None, len(indices))
        for rid, indices in by_rid.items()
        if indices != list(range(1, 256))
    }
    if bad_coverage:
        raise RuntimeError(f"D2 observer did not cover each of 256 Decode samples per RID: {bad_coverage}")
    prepare_rows = [row for row in events if row.get("event") == "prepare_for_decode_pending_accumulation"]
    prepare_rids = {row.get("rid") for row in prepare_rows}
    missing_prepare = sorted(set(expected_rids) - prepare_rids)
    if missing_prepare:
        raise RuntimeError(f"D2 observer missed pending-token accumulation points: {missing_prepare}")
    decode_keys = {(row["rid"], row["output_index"]) for row in rows}
    prepare_counts = {}
    for row in prepare_rows:
        key = (row["rid"], row["output_index"])
        prepare_counts[key] = prepare_counts.get(key, 0) + 1
    if set(prepare_counts) != decode_keys or any(count != 1 for count in prepare_counts.values()):
        raise RuntimeError("D2 pending-token observations do not match Decode sample coverage one-to-one")
    return {
        "decode_records": len(rows), "rid_count": len(seen),
        "decode_records_by_rid": {rid: len(by_rid[rid]) for rid in sorted(seen)},
        "pre_probe_records": sum(row.get("operation_seq") == 0 for row in rows),
        "pending_accumulation_records": len(prepare_rows),
        "pending_accumulation_rid_count": len(prepare_rids),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(ROOT / "experiments/E067-v1.0-v100-compat/evidence/dynamic-c32-t8-acceptance"))
    parser.add_argument("--plans-dir", default=str(DEFAULT_PLANS))
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--port", type=int, default=31767)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("A", "B", "C", "C0", "C1", "B0", "B1"),
        default=("A", "B", "C0", "C1"),
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--d2-pair", action="store_true")
    parser.add_argument("--d2-preflight", action="store_true", help="run only C0/C1 real-GPU warmups and observer validation")
    parser.add_argument(
        "--transaction-tilelang",
        action="store_true",
        help="enable the existing TileLang FULL/SWA path only inside Micro-Extend",
    )
    args = parser.parse_args()
    if args.d2_pair and args.d2_preflight:
        parser.error("choose D2 pair or preflight")
    d2_mode = args.d2_pair or args.d2_preflight
    if args.requests != 32 or args.tokens != 256 or args.repeats != (1 if d2_mode else 3):
        parser.error("expected 32 × 256 × 3 acceptance, or D2 pair with one repeat")
    if args.d2_pair and tuple(args.conditions) not in (("C0", "C1"), ("B0", "B1")):
        parser.error("D2 pair requires exactly C0 C1 or B0 B1")
    if args.d2_preflight and (
        not args.conditions
        or any(c not in ("C0", "C1", "B0", "B1") for c in args.conditions)
    ):
        parser.error("D2 preflight accepts C0/C1 or B0/B1")
    if any(c in ("B0", "B1") for c in args.conditions) and not args.transaction_tilelang:
        parser.error("B0/B1 graph coverage conditions require --transaction-tilelang")
    experiment_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10]
    root = Path(args.output_root) / experiment_id
    root.mkdir(parents=True, exist_ok=False)
    plans_dir = Path(args.plans_dir)
    plans_by_repeat = {
        repeat: _load_plans(plans_dir, 1 if d2_mode else repeat, args.requests)
        for repeat in range(args.repeats)
    }
    if d2_mode:
        os.environ["E067_D2_RID_FILE"] = str(root / "prepared-rids.txt")
    for repeat, plans in plans_by_repeat.items():
        (root / f"plan-templates-r{repeat}.json").write_text(json.dumps(plans, indent=2))
    summary = {
        "experiment_id": experiment_id,
        "baseline_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config": {
            "model": "/var/tmp/lfm3", "dtype": "float16", "C": 32, "T": 8,
            "max_transaction_batch": 8, "max_wait_decode_steps": 16,
            "page_size": 256, "non_overlap": True, "radix": False,
            "speculation": False, "artificial_pending_hold_ms": 0,
            "max_output_tokens": args.tokens, "probe_probability": 1 / 32,
            "plan_source": str(plans_dir), "plans_reused": True,
            "single_client_process_concurrency": args.requests,
            "timing": "from first SDK call to last response; imports, process start, and file writes excluded",
            "transaction_tilelang": args.transaction_tilelang,
        },
        "conditions": {},
    }

    for condition in args.conditions:
        condition_id = f"{experiment_id}-{condition}"
        service_dir = root / f"service-{condition}"
        service_dir.mkdir()
        log_path = service_dir / "server.log"
        evidence_path = service_dir / "transactions.jsonl"
        with log_path.open("w") as log:
            env = dict(os.environ)
            env.update({
                "E067_PORT": str(args.port),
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
                "E067_RUN_ID": condition_id,
            })
            if args.transaction_tilelang:
                env.update({
                    "SGLANG_TL_PREFILL": "1",
                    "SGLANG_TL_SWA_EXTEND": "1",
                    "SGLANG_TL_PREFILL_MICRO_EXTEND_ONLY": "1",
                    "SGLANG_TL_DECODE": "0",
                    "SGLANG_TL_SHARED_DECODE": "0",
                })
            if d2_mode:
                (root / "observer-arm").touch(exist_ok=True)
                env.update({
                    "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "0",
                    "E067_D2_RID_FILE": str(root / "prepared-rids.txt"),
                    "E067_D2_TRACE_FILE": str(root / f"decode-{condition}.jsonl"),
                    "E067_D2_REFERENCE_OUTPUTS": str(root / "c0-reference-output-ids.json"),
                    "E067_BATCH_FORWARD_ARM_FILE": str(root / "observer-arm"),
                    "E067_BATCH_FORWARD_CAPTURE_FILE": str(root / f"extend-{condition}.jsonl"),
                    "E067_BATCH_FORWARD_TARGET_RIDS_FILE": str(root / "prepared-rids.txt"),
                    "E067_D2_INSTALL_MARKER": str(root / f"observer-installed-{condition}.json"),
                })
            if condition == "B":
                env["SGLANG_TEST_MICRO_EXTEND_SAME_STEP"] = "1"
            else:
                env.pop("SGLANG_TEST_MICRO_EXTEND_SAME_STEP", None)
            if condition == "B1":
                env["E067_CUDA_GRAPH_MAX_BS_DECODE"] = "32"
            elif condition == "B0":
                env.pop("E067_CUDA_GRAPH_MAX_BS_DECODE", None)
            if condition == "C0":
                env["SGLANG_E067_REPLAY_TRANSIENT_SAMPLER_HISTORY"] = "1"
                env["SGLANG_E067_REPLAY_TOKEN_PENALTY_HISTORY"] = "1"
            else:
                env.pop("SGLANG_E067_REPLAY_TRANSIENT_SAMPLER_HISTORY", None)
                env.pop("SGLANG_E067_REPLAY_TOKEN_PENALTY_HISTORY", None)
            server_command = [str(SERVER)]
            profile_output = os.environ.get("E067_NSYS_TRACE_OUTPUT")
            profile_condition = os.environ.get("E067_NSYS_TRACE_CONDITION", "C0")
            if profile_output and condition == profile_condition:
                server_command = [
                    "nsys",
                    "profile",
                    "--trace=cuda,nvtx,osrt",
                    "--sample=none",
                    "--capture-range=cudaProfilerApi",
                    "--capture-range-end=stop",
                    "--force-overwrite=true",
                    f"--output={profile_output}-{condition}",
                    str(SERVER),
                ]
            env.pop("SGLANG_TEST_MICRO_EXTEND_MAX_WAIT_STEPS", None)
            env.pop("SGLANG_TEST_MICRO_EXTEND_MAX_BATCH_SIZE", None)
            _gpu_is_idle()
            started = time.monotonic()
            proc = subprocess.Popen(
                server_command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            client = None
            try:
                print(f"[{condition}] service started pid={proc.pid} log={log_path}", flush=True)
                _wait_ready(proc, args.port, log_path, args.startup_timeout)
                if d2_mode:
                    marker = root / f"observer-installed-{condition}.json"
                    deadline = time.monotonic() + 30
                    while not marker.exists() and time.monotonic() < deadline:
                        time.sleep(0.1)
                    if not marker.exists():
                        raise RuntimeError(f"D2 observer was not installed; check env/PYTHONPATH, expected {marker}")
                    install = json.loads(marker.read_text())
                    if not install.get("installed") or not install.get("forward_observer_supported") or not install.get("sampling_observer_supported"):
                        raise RuntimeError(f"D2 observer installation is incomplete: {install}")
                startup_seconds = time.monotonic() - started
                print(f"[{condition}] ready after {startup_seconds:.1f}s", flush=True)
                base_url = f"http://127.0.0.1:{args.port}/v1"
                info = _server_info(base_url)
                args_payload = info.get("server_args") or info
                config_actual = {
                    key: args_payload.get(key)
                    for key in (
                        "max_running_requests", "micro_extend_transaction_capacity",
                        "max_micro_extend_batch_size", "micro_extend_max_wait_steps",
                        "max_mamba_cache_size", "page_size", "disable_overlap_schedule",
                        "disable_radix_cache", "speculative_algorithm",
                        "cuda_graph_config", "cuda_graph_max_bs_decode",
                    )
                }
                config_actual["transaction_tilelang_env"] = {
                    key: env.get(key)
                    for key in (
                        "SGLANG_TL_PREFILL", "SGLANG_TL_SWA_EXTEND",
                        "SGLANG_TL_PREFILL_MICRO_EXTEND_ONLY", "SGLANG_TL_DECODE",
                        "SGLANG_TL_SHARED_DECODE",
                    )
                }
                capture_match = re.search(
                    r"Capture target decode CUDA graph end\. bs=\[([^\]]+)\], elapsed=([\d.]+) s, mem usage=([\d.]+) GB, avail mem=([\d.]+) GB",
                    log_path.read_text(errors="replace"),
                )
                if capture_match:
                    config_actual["decode_graph_capture_bs"] = [
                        int(value.strip())
                        for value in capture_match.group(1).split(",")
                    ]
                    config_actual["decode_graph_capture_seconds"] = float(
                        capture_match.group(2)
                    )
                    config_actual["decode_graph_capture_memory_gb"] = float(
                        capture_match.group(3)
                    )
                    config_actual["decode_graph_capture_free_memory_gb"] = float(
                        capture_match.group(4)
                    )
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
                mismatches = {
                    key: (config_actual.get(key), value)
                    for key, value in expected.items()
                    if config_actual.get(key) != value
                }
                if mismatches:
                    raise RuntimeError(f"server config mismatch: {mismatches}; see {log_path}")

                client = OpenAI(
                    base_url=base_url,
                    api_key="not-required",
                    timeout=900,
                    max_retries=0,
                    http_client=httpx.Client(trust_env=False, timeout=900),
                )
                rounds = []
                warmup = {}
                from e067_random_probe_load import make_plan
                import random
                warm_rng = random.Random(6732400)
                warm_plans = {
                    f"logical-{index:03d}": make_plan(
                        f"warm-{index}", args.tokens, 1 / 32, warm_rng
                    )
                    for index in range(args.requests)
                }
                warmup = _run_round(
                    client,
                    run_id=experiment_id,
                    condition=condition,
                    repeat_label="warmup",
                    plans=warm_plans,
                    seed=6732400,
                    tokens=args.tokens,
                    warmup=True,
                )
                (service_dir / "warmup.json").write_text(json.dumps(warmup, indent=2))
                if d2_mode:
                    observer_warmup = _validate_d2_observer(
                        root / f"decode-{condition}.jsonl",
                        [row["rid"] for row in warmup["results"]],
                    )
                    (service_dir / "observer-warmup-validation.json").write_text(
                        json.dumps(observer_warmup, indent=2)
                    )
                print(f"[{condition}] independent warmup complete", flush=True)
                if args.d2_preflight:
                    summary["conditions"][condition] = {"observer_warmup": observer_warmup}
                    print(f"[{condition}] GPU observer preflight passed", flush=True)
                    continue
                for repeat in range(args.repeats):
                    plans = plans_by_repeat[repeat]
                    before_info = _server_info(base_url)
                    seed = 6732402 if args.d2_pair else 6732401 + repeat
                    result = _run_round(
                        client,
                        run_id=experiment_id,
                        condition=condition,
                        repeat_label=f"r{repeat}",
                        plans=plans,
                        seed=seed,
                        tokens=args.tokens,
                        warmup=False,
                    )
                    after_info = _server_info(base_url)
                    result["server_step_time_before"] = before_info.get("internal_states")
                    result["server_step_time_after"] = after_info.get("internal_states")
                    result["server_step_time_delta"] = _step_time_delta(
                        before_info.get("internal_states"),
                        after_info.get("internal_states"),
                    )
                    result_path = service_dir / f"{condition}-r{repeat}.json"
                    result_path.write_text(json.dumps(result, indent=2))
                    if args.d2_pair and condition in ("C0", "B0"):
                        reference = {
                            str(index): row["response_token_ids"]
                            for index, row in enumerate(result["results"])
                        }
                        (root / "c0-reference-output-ids.json").write_text(json.dumps(reference))
                    rounds.append({key: value for key, value in result.items() if key != "results"})
                    print(json.dumps({
                        "condition": condition,
                        "repeat": repeat,
                        "effective_output_tps": result["effective_output_tps"],
                        "output_tokens": result["output_tokens"],
                        "operation_count": result["operation_count"],
                        "request_elapsed_p50_s": result["request_elapsed_p50_seconds"],
                        "raw": str(result_path),
                    }), flush=True)
                # Let the native metrics reporter flush the final stable Decode window.
                time.sleep(2)
                _server_info(base_url)
                idle_metrics = LOCAL_HTTP.get(
                    base_url.rsplit("/v1", 1)[0] + "/metrics", timeout=30
                )
                idle_metrics.raise_for_status()
                (service_dir / "idle-metrics.prom").write_text(idle_metrics.text)
                _stop_server(proc)
                proc = None
                telemetry = []
                for result in rounds:
                    telemetry.append(_decode_telemetry(
                        log_path,
                        result["wall_start_epoch"],
                        result["wall_end_epoch"],
                    ))
                for result, lines in zip(rounds, telemetry):
                    stable = [
                        row for row in lines
                        if row["epoch"] >= result["wall_start_epoch"] + 10
                        and row["epoch"] <= result["wall_end_epoch"] - 5
                    ]
                    result["native_decode_telemetry"] = {
                        "all_decode_log_rows": len(lines),
                        "stable_decode_log_rows": len(stable),
                        "stable_gen_throughput_median": statistics.median(
                            row["gen_throughput_tokens_per_second"] for row in stable
                        ) if stable else None,
                        "stable_running_requests_mean": statistics.fmean(
                            row["running_requests"] for row in stable
                        ) if stable else None,
                        "stable_cuda_graph_hit_rate": statistics.fmean(
                            float(row["cuda_graph"]) for row in stable
                        ) if stable else None,
                        "decode_step_log_samples": stable,
                    }
                (service_dir / "condition-summary.json").write_text(json.dumps({
                    "condition": condition,
                    "service_run_id": condition_id,
                    "startup_seconds_excluded": startup_seconds,
                    "actual_server_config": config_actual,
                    "warmup": {key: value for key, value in warmup.items() if key != "results"},
                    "repeats": rounds,
                    "scheduler_ledger": str(evidence_path),
                    "server_log": str(log_path),
                }, indent=2))
                summary["conditions"][condition] = rounds
            except BaseException as exc:
                (service_dir / "invalid.json").write_text(json.dumps({
                    "condition": condition,
                    "error": f"{type(exc).__name__}: {exc}",
                    "server_log": str(log_path),
                    "ledger": str(evidence_path),
                }, indent=2))
                raise
            finally:
                if proc is not None:
                    _stop_server(proc)
                _gpu_is_idle()
                if client is not None:
                    client.close()

    if args.d2_preflight:
        summary["valid"] = True
        summary["preflight_only"] = True
        summary_path = root / "preflight-summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        print(json.dumps({"experiment_id": experiment_id, "preflight_valid": True, "summary": str(summary_path)}, indent=2))
        return
    for condition, repeats in summary["conditions"].items():
        expected_repeats = 1 if args.d2_pair else 3
        if len(repeats) != expected_repeats or any(row["output_tokens"] != 32 * 256 for row in repeats):
            raise RuntimeError(f"invalid measured rounds for {condition}")
    digest_sets = {
        condition: [row["plan_digests"] for row in repeats]
        for condition, repeats in summary["conditions"].items()
    }
    reference = digest_sets[args.conditions[0]]
    if any(value != reference for value in digest_sets.values()):
        raise RuntimeError("A/B/C logical plans differ; full experiment marked invalid")
    summary["plan_digest_identity_verified"] = True
    summary["valid"] = True
    summary_path = root / "experiment-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"experiment_id": experiment_id, "valid": True, "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
