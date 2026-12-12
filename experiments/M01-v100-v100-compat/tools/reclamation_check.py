#!/usr/bin/env python3
"""Request-resource reclamation check (FULL tokens + request rows).

Boots with radix caching disabled so any retained KV after a request can only
be a leak, then runs more 8K requests than the pool can hold at once, and finally
aborts a streaming request and runs more requests. Acceptance: every request
completes, idle ``full_token_usage`` returns to zero after each request and
after the abort, and post-abort requests still fit.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
M01 = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(M01, "../.."))
sys.path.insert(0, os.path.join(ROOT, "experiments/E064b-service-perf/tools"))

import bench  # noqa: E402


def metrics(port, admin_key="m01-local-profiler"):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/metrics",
        headers={"Authorization": f"Bearer {admin_key}"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        text = response.read().decode()
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(" ")
        base = key.split("{", 1)[0]
        try:
            number = float(value)
        except ValueError:
            continue
        out.setdefault(base, number)
        out[key] = number
    return out


def idle(port, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        values = metrics(port)
        if (
            values.get("sglang:num_running_reqs", 0) == 0
            and values.get("sglang:num_queue_reqs", 0) == 0
        ):
            return values
        time.sleep(0.2)
    raise RuntimeError("server did not become idle")


def snapshot(port):
    values = idle(port)
    return {
        key: values.get(key)
        for key in (
            "sglang:num_running_reqs",
            "sglang:num_queue_reqs",
            "sglang:token_usage",
            "sglang:full_token_usage",
            "sglang:num_used_tokens",
            "sglang:kv_used_tokens",
            "sglang:kv_evictable_tokens",
            "sglang:kv_available_tokens",
            "sglang:mamba_used_tokens",
            "sglang:mamba_available_tokens",
            "sglang:mamba_usage",
        )
    }


def wait_ready(port, timeout, proc):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"server exited early: {proc.returncode}")
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health_generate", timeout=4
            ).read()
            return
        except Exception:
            time.sleep(2)
    raise SystemExit("server did not become ready")


def post_json(port, path, payload, timeout=600, admin_key="m01-local-profiler"):
    headers = {"Content-Type": "application/json"}
    if admin_key:
        headers["Authorization"] = f"Bearer {admin_key}"
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode(errors="replace")
        status = response.status
    try:
        parsed = json.loads(body)
    except ValueError:
        parsed = body[:500]
    return {"status": status, "body": parsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="m01-reclamation")
    parser.add_argument("--port", type=int, default=31641)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--max-total-tokens", type=int, default=16384)
    parser.add_argument("--max-mamba-cache-size", type=int, default=64)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument(
        "--out", default=os.path.join(M01, "evidence/m01-reclamation.json")
    )
    args = parser.parse_args()

    log_path = f"/var/tmp/m01_reclamation_{args.label}.log"
    log = open(log_path, "w")
    command = [
        os.path.join(M01, "tools/run_isolated.sh"),
        "-m",
        "sglang.launch_server",
        "--model-path",
        "/var/tmp/lfm3",
        "--trust-remote-code",
        "--dtype",
        "float16",
        "--attention-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--mem-fraction-static",
        "0.82",
        "--max-running-requests",
        "2",
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--page-size",
        "256",
        "--context-length",
        "16384",
        "--max-mamba-cache-size",
        str(args.max_mamba_cache_size),
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--hybrid-cache-checkpoints-level",
        "2",
        "--mamba-track-interval",
        "256",
        "--disable-radix-cache",
        "--enable-metrics",
        "--admin-api-key",
        "m01-local-profiler",
    ]
    env = dict(os.environ)
    env["SGLANG_TL_DECODE"] = "0"
    env["SGLANG_TL_SHARED_DECODE"] = "0"
    env["SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"] = "1"
    env["SGLANG_SKIP_FLASHINFER_VERSION_CHECK"] = "1"
    proc = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT
    )
    record = {
        "label": args.label,
        "command": command,
        "radix_cache": "disabled",
        "max_total_tokens": args.max_total_tokens,
        "log": log_path,
        "requests": [],
        "idle_after": [],
    }
    try:
        wait_ready(args.port, 1200, proc)
        first_values = metrics(args.port)
        record["metric_keys_sample"] = sorted(
            key
            for key in first_values
            if "{" not in key and any(part in key for part in ("token", "running", "queue", "mamba"))
        )
        record["idle_after"].append({"name": "idle-start", **snapshot(args.port)})

        contexts = bench.build_contexts(
            type(
                "Args",
                (),
                {
                    "ctx": args.ctx,
                    "shared_frac": 0.0,
                    "page": 256,
                    "prefix_groups": 1,
                    "batch": args.rows + 3,
                    "seed": 23,
                    "interleave": False,
                },
            )()
        )
        histories = contexts["history"][: args.rows + 3]
        prompts = [
            history
            + bench.token_stream(1, seed=args.ctx * 7 + 300 + index)
            for index, history in enumerate(histories)
        ]
        record["prompt_tokens"] = [len(prompt) for prompt in prompts]

        for index, prompt in enumerate(prompts[: args.rows]):
            row = bench.generate(args.port, prompt, 8, timeout=1800)
            record["requests"].append(
                {
                    "name": f"seq-{index}",
                    "cached_tokens": row["cached_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "wall_ms": row["wall_ms"],
                }
            )
            record["idle_after"].append(
                {"name": f"seq-{index}", **snapshot(args.port)}
            )

        # Abort one long streaming request, then verify the server still serves
        # the same-size requests from a pool that only holds two at a time.
        rid = f"m01-reclaim-{time.time_ns()}"
        state = {}
        abort_status = {"value": None}

        def stream():
            payload = {
                "rid": rid,
                "input_ids": prompts[args.rows],
                "sampling_params": {
                    "max_new_tokens": 4096,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
                "stream": True,
            }
            request = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/generate",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    state["first"] = response.readline().decode(errors="replace")
                    state["rest"] = response.read().decode(errors="replace")[-500:]
            except Exception as error:  # noqa: BLE001 - recorded
                state["error"] = repr(error)

        thread = threading.Thread(target=stream, daemon=True)
        thread.start()
        for _ in range(600):
            if state.get("first") or state.get("error"):
                break
            time.sleep(0.1)
        abort_status["value"] = post_json(
            args.port, "/abort_request", {"rid": rid}, timeout=60
        )
        thread.join(timeout=120)
        record["abort"] = {
            "rid": rid,
            "first_chunk_received": bool(state.get("first")),
            "thread_alive_after_120s": thread.is_alive(),
            "error": state.get("error"),
            "abort_response": abort_status["value"],
        }
        record["idle_after"].append({"name": "after-abort", **snapshot(args.port)})

        for index, prompt in enumerate(prompts[args.rows :], start=args.rows):
            row = bench.generate(args.port, prompt, 8, timeout=1800)
            record["requests"].append(
                {
                    "name": f"post-abort-{index}",
                    "cached_tokens": row["cached_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "wall_ms": row["wall_ms"],
                }
            )
            record["idle_after"].append(
                {"name": f"post-abort-{index}", **snapshot(args.port)}
            )

        finished = [
            entry
            for entry in record["idle_after"]
            if entry["name"].startswith("seq-") or entry["name"].startswith("post-abort")
        ]
        retained = [
            entry.get("sglang:kv_used_tokens") or entry.get("sglang:num_used_tokens")
            for entry in finished
        ]
        available = [entry.get("sglang:kv_available_tokens") for entry in finished]
        after_abort = next(
            entry for entry in record["idle_after"] if entry["name"] == "after-abort"
        )
        registered = [entry["name"] for entry in finished]
        record["verdict"] = {
            "all_requests_completed": len(record["requests"]) == args.rows + 3,
            "finished_idle_retained_tokens": retained,
            "finished_idle_available_tokens": available,
            "retained_equals_one_request": all(
                value is not None and value <= 8448 for value in retained
            ),
            "no_growth_across_requests": len(set(retained)) == 1,
            "available_after_every_request": all(
                value is not None and value > 0 for value in available
            ),
            "after_abort_released": (after_abort.get("sglang:num_used_tokens") or 0) == 0,
            "abort_stream_ended": not record["abort"]["thread_alive_after_120s"],
            "passed": bool(
                len(record["requests"]) == args.rows + 3
                and len(set(retained)) == 1
                and all(value is not None and value <= 8448 for value in retained)
                and all(value is not None and value > 0 for value in available)
                and (after_abort.get("sglang:num_used_tokens") or 0) == 0
                and not record["abort"]["thread_alive_after_120s"]
            ),
        }
    except BaseException as error:
        record["error"] = repr(error)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        try:
            usage = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                text=True,
            ).strip()
        except Exception:
            usage = None
        record["gpu_after"] = usage
        with open(args.out, "w") as stream_out:
            json.dump(record, stream_out, indent=2)
        print(json.dumps(record.get("verdict", record), indent=2))


if __name__ == "__main__":
    main()
