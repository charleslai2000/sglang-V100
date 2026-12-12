#!/usr/bin/env python3
"""TTFT/TPOT probe for the M01 v1.0 PoC service.

Boots the E064b-shaped service, warms ``--concurrency`` long-context prompts
(shared prefix + per-row private suffix, the acceptance workload shape) into the
cache, then streams one generation per row concurrently and records
time-to-first-token and inter-token latency from each SSE stream.
"""
import argparse
import json
import os
import statistics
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

ADMIN = "m01-local-profiler"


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


def flush(port):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/flush_cache",
        data=b"",
        headers={"Authorization": f"Bearer {ADMIN}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.status


def stream_once(port, ids, max_new):
    payload = {
        "input_ids": ids,
        "sampling_params": {
            "max_new_tokens": max_new,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        "stream": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first = None
    chunk_times = []
    cached = None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode(errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            now = time.perf_counter() - started
            try:
                item = json.loads(body)
            except ValueError:
                continue
            if first is None:
                first = now
            chunk_times.append(now)
            meta = item.get("meta_info") or {}
            details = meta.get("cached_tokens_details") or {}
            if details.get("cached_tokens") is not None:
                cached = details.get("cached_tokens")
            elif meta.get("cached_tokens") is not None:
                cached = meta.get("cached_tokens")
    total = time.perf_counter() - started
    gaps = [
        chunk_times[i + 1] - chunk_times[i] for i in range(len(chunk_times) - 1)
    ]
    return {
        "ttft_s": first,
        "total_s": total,
        "chunks": len(chunk_times),
        "tpot_s": statistics.mean(gaps) if gaps else None,
        "tpot_p50_s": statistics.median(gaps) if gaps else None,
        "cached_tokens": cached,
    }


def stream_concurrent(port, prompts, max_new):
    results = [None] * len(prompts)
    errors = [None] * len(prompts)

    def worker(index):
        try:
            results[index] = stream_once(port, prompts[index], max_new)
        except BaseException as error:  # surfaced per row, not dropped
            errors[index] = repr(error)

    threads = [
        threading.Thread(target=worker, args=(index,))
        for index in range(len(prompts))
    ]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    return results, errors, wall


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="m01-stream-latency")
    parser.add_argument("--port", type=int, default=31680)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--disable-decode-optimizations", action="store_true")
    parser.add_argument(
        "--out", default=os.path.join(M01, "evidence/m01-stream-latency.json")
    )
    args = parser.parse_args()

    log_path = f"/var/tmp/m01_stream_latency_{args.label}.log"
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
        "32",
        "--page-size",
        "256",
        "--context-length",
        "36864",
        "--swa-full-tokens-ratio",
        "0.2",
        "--cuda-graph-max-bs-decode",
        "32",
        "--enable-metrics",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--hybrid-cache-checkpoints-level",
        "2",
        "--mamba-track-interval",
        "256",
        "--max-mamba-cache-size",
        "2048",
        "--enable-streaming-session",
        "--admin-api-key",
        ADMIN,
    ]
    env = dict(os.environ)
    env["SGLANG_TL_DECODE"] = (
        "0" if args.disable_decode_optimizations else "1"
    )
    env["SGLANG_TL_PREFILL"] = os.environ.get(
        "SGLANG_TL_PREFILL",
        "0" if args.disable_decode_optimizations else "1",
    )
    env["SGLANG_TL_SHARED_DECODE"] = os.environ.get(
        "SGLANG_TL_SHARED_DECODE",
        "0" if args.disable_decode_optimizations else "1",
    )
    env["SGLANG_DISABLE_LEAN_ATTENTION"] = "1"
    env["M01_TL_DISABLE_LEAN"] = "1"
    env["SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"] = "1"
    env["SGLANG_SKIP_FLASHINFER_VERSION_CHECK"] = "1"
    proc = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT
    )
    record = {
        "label": args.label,
        "ctx": args.ctx,
        "shared_frac": args.shared_frac,
        "new_tokens": args.new_tokens,
        "concurrency": args.concurrency,
        "disable_decode_optimizations": args.disable_decode_optimizations,
        "log": log_path,
        "runs": [],
    }
    try:
        wait_ready(args.port, 1200, proc)
        contexts = bench.build_contexts(
            type(
                "Args",
                (),
                {
                    "ctx": args.ctx,
                    "shared_frac": args.shared_frac,
                    "page": 256,
                    "prefix_groups": 1,
                    "batch": args.concurrency,
                    "seed": 41,
                    "interleave": False,
                },
            )()
        )
        prompts = contexts["history"]
        warm = []
        for prompt in prompts:
            warm.append(bench.generate(args.port, prompt, 2, timeout=1800))
        record["warm"] = {
            "cached_tokens": [item["cached_tokens"] for item in warm],
            "prompt_tokens": [item["prompt_tokens"] for item in warm],
            "wall_ms": [item["wall_ms"] for item in warm],
        }
        for index in range(args.repeats):
            results, errors, wall = stream_concurrent(
                args.port, prompts, args.new_tokens
            )
            record["runs"].append(
                {
                    "phase": "warm",
                    "index": index,
                    "wall_s": wall,
                    "errors": [error for error in errors if error],
                    "rows": results,
                }
            )
        if args.cold:
            record["flush_status"] = flush(args.port)
            time.sleep(1.0)
            results, errors, wall = stream_concurrent(
                args.port, prompts, args.new_tokens
            )
            record["runs"].append(
                {
                    "phase": "cold",
                    "index": 0,
                    "wall_s": wall,
                    "errors": [error for error in errors if error],
                    "rows": results,
                }
            )
        warm_rows = [
            row
            for run in record["runs"]
            if run["phase"] == "warm"
            for row in run["rows"]
            if row is not None
        ]
        ttft = [row["ttft_s"] for row in warm_rows if row["ttft_s"] is not None]
        tpot = [row["tpot_s"] for row in warm_rows if row["tpot_s"]]
        record["verdict"] = {
            "concurrency": args.concurrency,
            "rows": len(warm_rows),
            "ttft_s": {
                "p50": percentile(ttft, 0.5),
                "p90": percentile(ttft, 0.9),
                "max": max(ttft) if ttft else None,
            },
            "tpot_s": {
                "p50": percentile(tpot, 0.5),
                "p90": percentile(tpot, 0.9),
                "max": max(tpot) if tpot else None,
            },
            "tokens_per_s": (
                len(warm_rows) * (args.new_tokens - 1)
                / statistics.mean(
                    run["wall_s"]
                    for run in record["runs"]
                    if run["phase"] == "warm"
                )
                if warm_rows
                else None
            ),
            "cached_tokens": [row["cached_tokens"] for row in warm_rows],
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
        with open(args.out, "w") as stream:
            json.dump(record, stream, indent=2)
        print(json.dumps(record.get("verdict", record), indent=2))


if __name__ == "__main__":
    main()
