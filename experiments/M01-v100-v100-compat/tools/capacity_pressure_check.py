#!/usr/bin/env python3
"""Concurrent capacity-pressure check for the M01 v1.0 PoC service.

Boots a pool that cannot hold all submitted prompts, submits them all at once,
and verifies that the scheduler queues/evicts rather than failing: every request
returns a normal completion, the server stays healthy, and total delivered
tokens match. This is a behavioural capacity gate, not a throughput benchmark.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="m01-capacity-pressure")
    parser.add_argument("--port", type=int, default=31645)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--max-total-tokens", type=int, default=24576)
    parser.add_argument("--max-running-requests", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument(
        "--out", default=os.path.join(M01, "evidence/m01-capacity-pressure.json")
    )
    args = parser.parse_args()

    log_path = f"/var/tmp/m01_capacity_pressure_{args.label}.log"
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
        str(args.max_running_requests),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--page-size",
        "256",
        "--context-length",
        "16384",
        "--max-mamba-cache-size",
        "128",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--hybrid-cache-checkpoints-level",
        "2",
        "--mamba-track-interval",
        "256",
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
        "max_total_tokens": args.max_total_tokens,
        "max_running_requests": args.max_running_requests,
        "rows": args.rows,
        "log": log_path,
    }
    try:
        wait_ready(args.port, 1200, proc)
        contexts = bench.build_contexts(
            type(
                "Args",
                (),
                {
                    "ctx": args.ctx,
                    "shared_frac": 0.0,
                    "page": 256,
                    "prefix_groups": 1,
                    "batch": args.rows,
                    "seed": 31,
                    "interleave": False,
                },
            )()
        )
        prompts = [
            history + bench.token_stream(1, seed=args.ctx * 11 + 700 + index)
            for index, history in enumerate(contexts["history"][: args.rows])
        ]
        record["prompt_tokens"] = [len(prompt) for prompt in prompts]
        results = [None] * args.rows

        def run(index):
            started = time.perf_counter()
            try:
                row = bench.generate(
                    args.port, prompts[index], args.new_tokens, timeout=2400
                )
                row["wall_s"] = round(time.perf_counter() - started, 2)
                results[index] = row
            except BaseException as error:  # noqa: BLE001 - recorded per row
                results[index] = {
                    "error": repr(error),
                    "wall_s": round(time.perf_counter() - started, 2),
                }

        threads = [
            threading.Thread(target=run, args=(index,)) for index in range(args.rows)
        ]
        wall_start = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        record["wall_s"] = round(time.perf_counter() - wall_start, 2)
        record["rows"] = results

        try:
            health = urllib.request.urlopen(
                f"http://127.0.0.1:{args.port}/health_generate", timeout=30
            )
            record["health_after"] = health.status
        except Exception as error:  # noqa: BLE001 - recorded
            record["health_after"] = repr(error)

        completed = [row for row in results if row and "error" not in row]
        generated = sum(row["completion_tokens"] or 0 for row in completed)
        cached = sum(row["cached_tokens"] or 0 for row in completed)
        record["verdict"] = {
            "requests": args.rows,
            "completed": len(completed),
            "failed": args.rows - len(completed),
            "generated_tokens": generated,
            "cached_tokens": cached,
            "prompt_tokens_sum": sum(len(prompt) for prompt in prompts),
            "health_after": record["health_after"],
            "passed": bool(
                len(completed) == args.rows
                and generated == args.rows * args.new_tokens
                and record["health_after"] == 200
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
        with open(args.out, "w") as stream:
            json.dump(record, stream, indent=2)
        print(json.dumps(record.get("verdict", record), indent=2))


if __name__ == "__main__":
    main()
