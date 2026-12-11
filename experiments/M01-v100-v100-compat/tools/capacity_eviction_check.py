#!/usr/bin/env python3
"""Eviction + exact-key replay check for the M01 v1.0 PoC service.

Boots a deliberately small FULL pool, inserts more unique 8K prefixes than the
pool can hold, then replays the first prefix. Acceptance is: the replayed
prefix is no longer fully cached, its greedy continuation matches the original
cold continuation, and an immediate repeat is cached again. No cache policy is
changed; this only observes the official allocator/radix behaviour.
"""
import argparse
import json
import os
import subprocess
import sys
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


def flush(port, admin_key):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/flush_cache",
        data=b"",
        headers={"Authorization": f"Bearer {admin_key}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise SystemExit(f"flush failed: {response.status}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="m01-eviction-replay")
    parser.add_argument("--port", type=int, default=31640)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--max-total-tokens", type=int, default=24576)
    parser.add_argument("--max-mamba-cache-size", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--admin-key", default="m01-local-profiler")
    parser.add_argument(
        "--out",
        default=os.path.join(M01, "evidence/m01-eviction-replay.json"),
    )
    args = parser.parse_args()

    log_path = f"/var/tmp/m01_eviction_replay_{args.label}.log"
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
        "4",
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--page-size",
        "256",
        "--context-length",
        "36864",
        "--max-mamba-cache-size",
        str(args.max_mamba_cache_size),
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--hybrid-cache-checkpoints-level",
        "2",
        "--mamba-track-interval",
        "256",
        "--enable-metrics",
        "--enable-streaming-session",
        "--admin-api-key",
        args.admin_key,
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
        "port": args.port,
        "ctx": args.ctx,
        "rows": args.rows,
        "max_total_tokens": args.max_total_tokens,
        "max_mamba_cache_size": args.max_mamba_cache_size,
        "new_tokens": args.new_tokens,
        "log": log_path,
        "command": command,
    }
    try:
        wait_ready(args.port, 1200, proc)
        flush(args.port, args.admin_key)
        time.sleep(1.0)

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
                    "seed": 11,
                    "interleave": False,
                },
            )()
        )
        histories = contexts["history"][: args.rows]
        prompts = [
            history
            + bench.token_stream(
                1, seed=args.ctx * 3 + 100 + index
            )
            for index, history in enumerate(histories)
        ]
        record["prompt_tokens"] = [len(prompt) for prompt in prompts]
        record["rounds"] = []

        first = bench.generate(
            args.port, prompts[0], args.new_tokens, timeout=3600
        )
        record["rounds"].append(
            {
                "name": "cold-first",
                "cached_tokens": first["cached_tokens"],
                "output_ids": first["output_ids"],
            }
        )

        # Insert enough unique prefixes to exceed the small pool. The extra
        # rounds also flush any request-private state between measurements.
        for index, prompt in enumerate(prompts[1:], start=1):
            row = bench.generate(
                args.port, prompt, args.new_tokens, timeout=3600
            )
            record["rounds"].append(
                {
                    "name": f"insert-{index}",
                    "cached_tokens": row["cached_tokens"],
                    "output_ids": row["output_ids"][:4],
                }
            )

        replay = bench.generate(
            args.port, prompts[0], args.new_tokens, timeout=3600
        )
        again = bench.generate(
            args.port, prompts[0], args.new_tokens, timeout=3600
        )
        record["rounds"].append(
            {
                "name": "replay-after-pressure",
                "cached_tokens": replay["cached_tokens"],
                "output_ids": replay["output_ids"],
            }
        )
        record["rounds"].append(
            {
                "name": "replay-immediate",
                "cached_tokens": again["cached_tokens"],
                "output_ids": again["output_ids"][:4],
            }
        )

        cold_ids = first["output_ids"]
        evicted = replay["cached_tokens"] < len(prompts[0]) - 1
        continuation_matches = replay["output_ids"][:4] == cold_ids[:4]
        recovered = again["cached_tokens"] >= len(prompts[0]) - 1
        record["verdict"] = {
            "first_prefix_evicted": evicted,
            "replayed_continuation_matches_cold": continuation_matches,
            "immediate_replay_fully_cached": recovered,
            "passed": bool(evicted and continuation_matches and recovered),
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
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader",
                ],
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
