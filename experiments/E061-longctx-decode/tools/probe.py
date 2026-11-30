"""E061: measure real b32 long-context decode and its GPU-side breakdown.

Workload per case (context length L, shared fraction f, batch B):

1. ``shared``: prefill the f*L-token common prefix once, so later requests can
   hit it in the device radix cache.
2. ``history``: B concurrent requests of length L, each the common prefix plus a
   unique suffix.  Their ``cached_tokens`` must equal the prefix, which is the
   physical KV-sharing check; each request's KV then stays resident.
3. ``decode``: B concurrent requests whose prompt is the same history plus
   <=``new_tokens`` fresh tokens (so no more than 1K new input), generating
   ``decode_tokens``.  ForwardPassMetrics spans are collected for this window so
   GPU prefill work, GPU decode work and scheduler gaps can be separated.

Only FPM/DeviceTimer GPU event spans are reported as GPU time; client TTFT/TPOT
is reported separately.
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import zmq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../E059-three-tier-eval/tools")))
import harness  # noqa: E402

from sglang.srt.observability.forward_pass_metrics import decode  # noqa: E402

FPM_ENDPOINT = "ipc:///tmp/e061-fpm"


def token_stream(count, seed):
    """Deterministic, non-cyclic token ids (disjoint segments never alias)."""
    rng = random.Random(seed)
    return [rng.randrange(100, 60000) for _ in range(count)]


METRIC_KEYS = (
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:cache_hit_rate",
    "sglang:num_used_tokens",
    "sglang:kv_used_tokens",
    "sglang:full_token_usage",
    "sglang:swa_token_usage",
    "sglang:mamba_usage",
    "sglang:is_cuda_graph",
    "sglang:cuda_graph_passes_total",
    "sglang:token_usage",
)


class MetricsSampler:
    """Poll /metrics during a window and keep the per-key envelope."""

    def __init__(self, port, interval=0.2):
        self.port = port
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                values = harness.metrics(self.port)
            except Exception:  # noqa: BLE001
                values = {}
            sample = {}
            for key, value in values.items():
                base = key.split("{", 1)[0]
                if base in METRIC_KEYS:
                    sample[base] = value
            if sample:
                self.samples.append(sample)
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def envelope(self):
        out = {}
        for key in METRIC_KEYS:
            values = [s[key] for s in self.samples if key in s]
            if values:
                out[key] = {"max": max(values), "min": min(values), "n": len(values)}
        return out


class SpanCollector:
    """FPM (DeviceTimer) span collector with monotonic arrival timestamps."""

    def __init__(self, endpoint):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(zmq.RCVTIMEO, 50)
        self.socket.connect(endpoint + ".0")
        self.spans = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                _, _, payload = self.socket.recv_multipart()
            except zmq.Again:
                continue
            message = decode(payload)
            scheduled = message.scheduled_requests
            if (
                scheduled.num_prefill_requests == 0
                and scheduled.num_decode_requests == 0
            ):
                continue
            self.spans.append(
                {
                    "t": time.monotonic(),
                    "counter_id": message.counter_id,
                    "gpu_ms": message.wall_time * 1000.0,
                    "prefill_reqs": scheduled.num_prefill_requests,
                    "prefill_tokens": scheduled.sum_prefill_tokens,
                    "decode_reqs": scheduled.num_decode_requests,
                    "decode_kv_tokens": scheduled.sum_decode_kv_tokens,
                    "queued_prefill": message.queued_requests.num_prefill_requests,
                    "queued_decode": message.queued_requests.num_decode_requests,
                }
            )

    def start(self):
        self._thread.start()
        time.sleep(1.0)  # SUB handshake
        return self

    def drain(self):
        self.spans.clear()

    def window(self, start, end):
        return [span for span in self.spans if start <= span["t"] <= end]

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self.socket.close(linger=0)
        self.context.term()


def classify(spans):
    prefill = [s for s in spans if s["decode_reqs"] == 0]
    mixed = [s for s in spans if s["decode_reqs"] > 0 and s["prefill_reqs"] > 0]
    decode_only = [s for s in spans if s["decode_reqs"] > 0 and s["prefill_reqs"] == 0]
    return prefill, mixed, decode_only


def summarize(values, digits=3):
    values = sorted(values)
    if not values:
        return {}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), digits),
        "median": round(statistics.median(values), digits),
        "p90": round(values[int(0.9 * (len(values) - 1))], digits),
        "p99": round(values[int(0.99 * (len(values) - 1))], digits),
        "min": round(values[0], digits),
        "max": round(values[-1], digits),
    }


def generate_stream(port, ids, max_new, timeout=3600):
    """Streaming generate with fixed output length (ignore_eos) + metadata."""
    import urllib.request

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
    ttft = None
    chunks = 0
    meta = {}
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if ttft is None:
                    ttft = (time.perf_counter() - started) * 1000
                chunks += 1
                meta = obj.get("meta_info", meta)
    except Exception as exc:  # noqa: BLE001
        return {"err": repr(exc)[:300]}
    total = (time.perf_counter() - started) * 1000
    completion = meta.get("completion_tokens") or chunks
    return {
        "wall_ms": round(total, 1),
        "ttft_ms": round(ttft, 2) if ttft else None,
        "tpot_ms": round((total - (ttft or 0)) / max(completion - 1, 1), 2),
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": completion,
        "cached": meta.get("cached_tokens"),
        "tiers": meta.get("cached_tokens_details") or {},
        "err": None,
    }


def run_batch(port, prompts, max_new, timeout=3600):
    """Issue one request per prompt concurrently; keep per-request results."""
    def one(index):
        return generate_stream(port, prompts[index], max_new, timeout=timeout)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        results = list(pool.map(one, range(len(prompts))))
    return {
        "wall_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": results,
    }


def phase_report(batch, key_prefix=""):
    rows = batch["results"]
    ttft = summarize([r["ttft_ms"] for r in rows if r.get("ttft_ms")])
    tpot = summarize([r["tpot_ms"] for r in rows if r.get("tpot_ms")])
    cached = summarize([r["cached"] for r in rows if r.get("cached") is not None], 1)
    completion = summarize(
        [r["completion_tokens"] for r in rows if r.get("completion_tokens")], 1
    )
    return {
        key_prefix + "wall_ms": batch["wall_ms"],
        key_prefix + "ttft_ms": ttft,
        key_prefix + "tpot_ms": tpot,
        key_prefix + "cached_tokens": cached,
        key_prefix + "completion_tokens": completion,
        key_prefix + "errors": [r.get("err") for r in rows if r.get("err")],
        key_prefix + "prompt_tokens": [r.get("prompt_tokens") for r in rows][:4],
    }


def case(args, port, spans, ctx, shared_frac, batch, groups=1):
    if batch is None:
        batch = args.batch
    shared_len = int(ctx * shared_frac)
    unique_len = ctx - shared_len
    # ``groups`` disjoint shared prefixes of ceil(batch/groups) requests each;
    # groups=1 means the whole batch shares one prefix.
    per_group = -(-batch // groups)
    prefixes = [
        token_stream(shared_len, seed=args.seed + ctx * 7 + 1 + g)
        if shared_len
        else []
        for g in range(groups)
    ]
    suffixes = [
        token_stream(unique_len, seed=args.seed + ctx * 7 + 100 + i)
        for i in range(batch)
    ]
    fresh = [
        token_stream(args.new_tokens, seed=args.seed + ctx * 7 + 1000 + i)
        for i in range(batch)
    ]
    # Row -> prefix group. The decode batch keeps submission order, so an
    # interleaved order puts 8 different prefixes inside one 8-row group.
    row_prefix = [
        (i % groups) if args.interleave else (i // per_group)
        for i in range(batch)
    ]

    harness.flush(port)
    time.sleep(1.5)
    record = {
        "groups": groups,
        "interleave": bool(args.interleave),
        "row_prefix": row_prefix,
        "ctx": ctx,
        "shared_frac": shared_frac,
        "shared_tokens": shared_len,
        "unique_tokens": unique_len,
        "batch": batch,
        "new_tokens": args.new_tokens,
        "decode_tokens": args.decode_tokens,
        "warm": {},
        "decode": [],
        "metrics": {},
    }

    # 1. Prefill the common prefix once.
    spans.drain()
    started = time.monotonic()
    shared_batch = run_batch(
        port,
        [
            prefixes[g] + token_stream(8, seed=args.seed + 5 + g)
            for g in range(groups)
        ],
        max_new=1,
    )
    ended = time.monotonic()
    record["warm"]["shared"] = phase_report(shared_batch)
    record["warm"]["shared"]["gpu_ms"] = round(
        sum(s["gpu_ms"] for s in spans.window(started, ended)), 2
    )

    # 2. Warm the full history for every request; only the unique suffix is new.
    spans.drain()
    started = time.monotonic()
    history_batch = run_batch(
        port,
        [
            prefixes[row_prefix[i]] + suffix
            for i, suffix in enumerate(suffixes)
        ],
        max_new=1,
    )
    ended = time.monotonic()
    record["warm"]["history"] = phase_report(history_batch)
    history_spans = spans.window(started, ended)
    record["warm"]["history"]["gpu_ms"] = round(
        sum(s["gpu_ms"] for s in history_spans), 2
    )
    record["warm"]["history"]["spans"] = len(history_spans)

    # 3. Measured decode: every request extends <=1K new input tokens.
    for rep in range(args.reps):
        prompts = [
            prefixes[row_prefix[i]] + suffix + fresh[i]
            for i, suffix in enumerate(suffixes)
        ]
        spans.drain()
        time.sleep(args.settle)
        profiled = (
            args.profile_dir
            and rep == 0
            and ctx == args.profile_ctx
            and abs(shared_frac - args.profile_shared_frac) < 1e-9
        )
        if profiled:
            os.makedirs(args.profile_dir, exist_ok=True)
            profile_id = f"{args.label}-b{batch}-ctx{ctx}"
            record.setdefault("profile", []).append({"profile_id": profile_id})

            def _watch():
                # Start Kineto only once real decode steps are running: chunked
                # prefill would otherwise consume the whole num_steps budget.
                deadline = time.monotonic() + 1800
                while time.monotonic() < deadline:
                    ready = sum(
                        1
                        for span in spans.spans
                        if span["decode_reqs"] > 0 and span["prefill_reqs"] == 0
                    )
                    if ready >= args.profile_after_steps:
                        break
                    time.sleep(0.02)
                try:
                    response = harness.req(
                        port,
                        "/start_profile",
                        {
                            "output_dir": args.profile_dir,
                            "num_steps": args.profile_steps,
                            "activities": ["CPU", "GPU"],
                            "with_stack": False,
                            "record_shapes": False,
                            "profile_id": profile_id,
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    response = {"err": repr(exc)[:200]}
                record["profile"][-1]["start"] = response
                record["profile"][-1]["decode_spans_before_start"] = ready

            watcher = threading.Thread(target=_watch, daemon=True)
            watcher.start()
        metrics_sampler = MetricsSampler(port).start()
        started = time.monotonic()
        decode_batch = run_batch(port, prompts, max_new=args.decode_tokens)
        ended = time.monotonic()
        metrics_sampler.stop()
        if profiled:
            watcher.join(timeout=1800)
            deadline = time.time() + 300
            traces = []
            while time.time() < deadline:
                traces = sorted(
                    os.path.join(args.profile_dir, name)
                    for name in os.listdir(args.profile_dir)
                    if name.endswith(".trace.json.gz")
                )
                if traces:
                    break
                time.sleep(2)
            record["profile"][-1]["traces"] = traces
        window = spans.window(started, ended)
        prefill, mixed, decode_only = classify(window)
        steady = [s for s in decode_only if s["decode_reqs"] == batch]
        rep_record = phase_report(decode_batch)
        rep_record.update(
            {
                "rep": rep,
                "profiled": bool(profiled),
                "gpu_total_ms": round(sum(s["gpu_ms"] for s in window), 2),
                "gpu_prefill_ms": round(sum(s["gpu_ms"] for s in prefill), 2),
                "gpu_mixed_ms": round(sum(s["gpu_ms"] for s in mixed), 2),
                "gpu_decode_ms": round(sum(s["gpu_ms"] for s in decode_only), 2),
                "spans_prefill": len(prefill),
                "spans_mixed": len(mixed),
                "spans_decode": len(decode_only),
                "steady_decode_spans": len(steady),
                "steady_decode_gpu_ms": summarize(
                    [s["gpu_ms"] for s in steady]
                ),
                "steady_decode_kv_tokens": summarize(
                    [s["decode_kv_tokens"] for s in steady], 1
                ),
                "steady_decode_reqs": summarize([s["decode_reqs"] for s in steady], 1),
                "first_span_latency_ms": round(
                    (min(s["t"] for s in window) - started) * 1000, 1
                )
                if window
                else None,
                "time_to_first_decode_span_ms": round(
                    (min(s["t"] for s in steady) - started) * 1000, 1
                )
                if steady
                else None,
                "metrics_envelope": metrics_sampler.envelope(),
            }
        )
        record["decode"].append(rep_record)

    record["metrics_final"] = {
        key: value for key, value in harness.metrics(port).items()
        if key.split("{", 1)[0] in METRIC_KEYS
    }
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--port", type=int, default=30610)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--contexts", default="1024,8192,16384,32768")
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument(
        "--extra-case",
        default="32768:0.75",
        help="comma separated ctx:shared_frac[:batch[:groups]] extra cases",
    )
    parser.add_argument(
        "--interleave",
        action="store_true",
        help="round-robin the prefix groups so 8 neighbouring rows differ",
    )
    parser.add_argument(
        "--prefix-groups",
        type=int,
        default=1,
        help="independent shared prefixes in the default cases",
    )
    parser.add_argument("--new-tokens", type=int, default=512)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--settle", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--profile-dir", default="")
    parser.add_argument("--profile-steps", type=int, default=40)
    parser.add_argument("--profile-after-steps", type=int, default=6)
    parser.add_argument("--profile-ctx", type=int, default=32768)
    parser.add_argument("--profile-shared-frac", type=float, default=0.5)
    parser.add_argument("--server-args", default="")
    parser.add_argument("--env", default="", help="k=v;k=v extra server env")
    parser.add_argument(
        "--out",
        default=os.path.join(HERE, "../evidence/probe.json"),
    )
    args = parser.parse_args()
    args.out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    env_extra = {}
    for item in args.env.split(";"):
        if "=" in item:
            key, _, value = item.partition("=")
            env_extra[key.strip()] = value.strip()
    extra_args = [
        "--enable-forward-pass-metrics",
        "--forward-pass-metrics-ipc-name",
        FPM_ENDPOINT,
    ] + args.server_args.split()

    boot = harness.boot(
        f"E061_{args.label}",
        args.port,
        "L1",
        extra_args=extra_args,
        env_extra=env_extra,
    )
    result = {"label": args.label, "boot": boot, "env": env_extra, "cases": []}
    if not boot["ok"]:
        harness.stop(args.port, root_pid=boot["pid"])
        with open(args.out, "w") as stream:
            json.dump(result, stream, indent=2)
        raise SystemExit("server did not become ready")

    spans = SpanCollector(FPM_ENDPOINT).start()
    try:
        cases = []
        for item in args.extra_case.split(","):
            if not item:
                continue
            parts = item.split(":")
            cases.append(
                (
                    int(parts[0]),
                    float(parts[1]),
                    int(parts[2]) if len(parts) > 2 else None,
                    int(parts[3]) if len(parts) > 3 else 1,
                )
            )
        contexts = [int(value) for value in args.contexts.split(",") if value]
        planned = [
            (ctx, args.shared_frac, args.batch, args.prefix_groups)
            for ctx in contexts
        ] + cases
        for ctx, frac, batch, groups in planned:
            result["cases"].append(
                case(args, args.port, spans, ctx, frac, batch, groups)
            )
            # Flush after every case so a long matrix keeps its finished rows.
            with open(args.out, "w") as stream:
                json.dump(result, stream, indent=2)
            print(
                json.dumps(
                    {
                        "case": ctx,
                        "shared_frac": frac,
                        "batch": batch,
                        "steady_ms": result["cases"][-1]["decode"][-1][
                            "steady_decode_gpu_ms"
                        ].get("median"),
                    }
                ),
                flush=True,
            )
    finally:
        spans.stop()
        cleanup = harness.stop(args.port, root_pid=boot["pid"])
    result["cleanup"] = cleanup
    with open(args.out, "w") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2)[:2000], flush=True)


if __name__ == "__main__":
    main()
