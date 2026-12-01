"""E063: run one integrated workload against a freshly booted server.

Two workload classes:

* ``c8``      — the E059 C-8 protocol (40 clients x 20 rounds, 1K+1K input,
                256 output, Poisson 8 rps, max-parallel 64), driven by the
                unmodified ``benchmark/hicache/bench_multiturn.py`` through
                ``tools/c8.py`` so the workload itself is unchanged.
* ``harness`` — 40 logical long-context sessions, at most ``--concurrency``
                requests resident, 50%/75% shared prefix, 256-1024 token
                extends, 32-84 token generation segments and 5-10 token scoring
                probes (``load_harness.py``).

Both run under the same telemetry: server-side ForwardPassMetrics spans (per
forward: prefill/decode request counts, token counts, GPU time), a /metrics
sampler and the client-side per-request record. Optionally a Kineto profile is
captured for a window of the run.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import zmq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(HERE, "../../E059-three-tier-eval/tools"))
sys.path.insert(0, HERE)

import harness  # noqa: E402
import load_harness  # noqa: E402
from sglang.srt.observability.forward_pass_metrics import decode  # noqa: E402

FPM_ENDPOINT = "ipc:///tmp/e063-fpm"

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
    "sglang:hicache_host_used_tokens",
    "sglang:hicache_host_total_tokens",
    "sglang:hicache_backup_tokens_total",
    "sglang:hicache_dropped_tokens_total",
    "sglang:hicache_backup_dropped_tokens_total",
    "sglang:prefetched_tokens_total",
    "sglang:storage_prefetch_hit_tokens_total",
    "sglang:storage_prefetch_unfulfilled_tokens_total",
    "sglang:storage_prefetch_deferred_tokens_total",
    "sglang:evicted_tokens_total",
    "sglang:kv_evictable_tokens",
    "sglang:swa_evictable_tokens",
    "sglang:prefetch_bandwidth",
)


class MetricsSampler:
    def __init__(self, port, interval=0.25):
        self.port = port
        self.interval = interval
        self.samples = []
        self._stop = False
        self._thread = None

    def _run(self):
        import threading

        while not self._stop:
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
            time.sleep(self.interval)

    def start(self):
        import threading

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=5)

    def envelope(self):
        """Gauges report mean/max/min; counters report the run's delta."""
        out = {}
        for key in METRIC_KEYS:
            values = [s[key] for s in self.samples if key in s]
            if not values:
                continue
            if key.endswith("_total"):
                out[key] = {
                    "n": len(values),
                    "first": values[0],
                    "last": values[-1],
                    "delta": values[-1] - values[0],
                }
            else:
                out[key] = {
                    "n": len(values),
                    "mean": round(sum(values) / len(values), 4),
                    "max": max(values),
                    "min": min(values),
                }
        return out


class SpanCollector:
    """Server-side ForwardPassMetrics spans, one per forward."""

    def __init__(self, endpoint):
        import threading

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(zmq.RCVTIMEO, 50)
        self.socket.connect(endpoint + ".0")
        self.spans = []
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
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
                    "gpu_ms": round(message.wall_time * 1000.0, 3),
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
        time.sleep(1.0)
        return self

    def stop(self):
        self._stop = True
        self._thread.join(timeout=5)
        self.socket.close(linger=0)
        self.context.term()


def run_c8(port, args):
    command = [
        load_harness.os.environ.get("E059_PYTHON", sys.executable),
        os.path.join(HERE, "../../E059-three-tier-eval/tools/c8.py"),
        "--host", "127.0.0.1",
        "--num-clients", str(args.sessions),
        "--num-rounds", str(args.turns),
        "--request-length", "1024",
        "--sub-question-input-length", "1024",
        "--output-length", "256",
        "--request-rate", "8",
        "--distribution", "poisson",
        "--max-parallel", str(args.c8_max_parallel),
        "--seed", "42",
        "--disable-auto-run",
        "--port", str(port),
        "--model-path", harness.MODEL,
        "--log-file", f"/var/tmp/e063_c8_{args.label}.jsonl",
        "--tag", args.label,
    ]
    environment = dict(
        os.environ,
        PYTHONPATH=os.path.join(REPO, "python") + ":/var/tmp/stubs",
    )
    log_path = f"/var/tmp/e063_c8_{args.label}.log"
    with open(log_path, "w") as stream:
        code = subprocess.run(
            command, stdout=stream, stderr=subprocess.STDOUT, env=environment
        ).returncode
    rows = []
    jsonl = f"/var/tmp/e063_c8_{args.label}.jsonl"
    if os.path.exists(jsonl):
        with open(jsonl) as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    # The benchmark writes one JSON line per tag carrying its own summary; keep
    # the summary (throughput, TTFT/latency percentiles, cache hit) so the
    # evidence is self-contained, plus the per-request rows when present.
    summary = rows[0].get("summary") if rows else None
    return {"rc": code, "log": log_path, "summary": summary, "client_rows": rows}


def run_harness(port, args):
    load_harness_args = argparse.Namespace(
        sessions=args.sessions,
        concurrency=args.concurrency,
        turns=args.turns,
        ctx=args.ctx,
        shared_frac=args.shared_frac,
        prefix_groups=args.prefix_groups,
        body_tokens=args.body_tokens,
        extend_min=args.extend_min,
        extend_max=args.extend_max,
        turn_gen_min=args.turn_gen_min,
        turn_gen_max=args.turn_gen_max,
        segment_min=args.segment_min,
        segment_max=args.segment_max,
        probe_min=args.probe_min,
        probe_max=args.probe_max,
        probe_len=args.probe_len,
        max_seconds=args.max_seconds,
        deadline=0.0,
    )
    return load_harness.run(port, load_harness_args)


def profile_window(port, args, output_dir, profile_id):
    """Ask the server for a Kineto window once decode is running."""
    import threading

    def request_profile():
        try:
            harness.req(
                port,
                "/start_profile",
                {
                    "output_dir": output_dir,
                    "num_steps": args.profile_steps,
                    "activities": ["CPU", "GPU"],
                    "with_stack": False,
                    "record_shapes": False,
                    "profile_id": profile_id,
                },
            )
        except Exception as exc:  # noqa: BLE001
            print(f"profile start failed: {exc!r}", flush=True)

    threading.Timer(args.profile_after_s, request_profile).start()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--port", type=int, default=30810)
    parser.add_argument("--tier", default="L3")
    parser.add_argument("--workload", choices=["c8", "harness"], default="harness")
    parser.add_argument("--env", default="")
    parser.add_argument("--server-args", default="")
    parser.add_argument("--sessions", type=int, default=40)
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--c8-max-parallel", type=int, default=64)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument("--prefix-groups", type=int, default=1)
    parser.add_argument("--body-tokens", type=int, default=512)
    parser.add_argument("--extend-min", type=int, default=256)
    parser.add_argument("--extend-max", type=int, default=1024)
    parser.add_argument("--turn-gen-min", type=int, default=192)
    parser.add_argument("--turn-gen-max", type=int, default=256)
    parser.add_argument("--segment-min", type=int, default=32)
    parser.add_argument("--segment-max", type=int, default=84)
    parser.add_argument("--probe-min", type=int, default=5)
    parser.add_argument("--probe-max", type=int, default=10)
    parser.add_argument("--probe-len", type=int, default=64)
    parser.add_argument("--max-seconds", type=float, default=900.0)
    parser.add_argument("--profile-dir", default="")
    parser.add_argument("--profile-steps", type=int, default=40)
    parser.add_argument("--profile-after-s", type=float, default=20.0)
    parser.add_argument("--keep-spans", action="store_true")
    parser.add_argument("--reset-l3", dest="reset_l3", action="store_true", default=True)
    parser.add_argument("--keep-l3", dest="reset_l3", action="store_false")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env_extra = {}
    for item in args.env.split(";"):
        if "=" in item:
            key, _, value = item.partition("=")
            env_extra[key.strip()] = value.strip()

    extra_args = [
        "--enable-forward-pass-metrics",
        "--forward-pass-metrics-ipc-name",
        FPM_ENDPOINT,
    ] + (args.server_args.split() if args.server_args else [])
    if args.tier == "L3" and args.reset_l3:
        import shutil

        store = os.environ.get("E059_L3_DIR", "/root/e059_l3")
        shutil.rmtree(store, ignore_errors=True)
    boot = harness.boot(
        f"E063_{args.label}", args.port, args.tier,
        extra_args=extra_args, env_extra=env_extra,
    )
    record = {
        "label": args.label,
        "workload": args.workload,
        "tier": args.tier,
        "env": env_extra,
        "args": vars(args),
        "boot": boot,
    }
    try:
        if not boot["ok"]:
            raise SystemExit(f"boot failed: {boot}")
        harness.flush(args.port)
        spans = SpanCollector(FPM_ENDPOINT).start()
        metrics = MetricsSampler(args.port).start()
        time.sleep(1.0)
        started = time.perf_counter()
        if args.workload == "c8":
            result = run_c8(args.port, args)
            if result.get("summary"):
                record["c8_summary"] = result["summary"]
        else:
            if args.profile_dir:
                os.makedirs(args.profile_dir, exist_ok=True)
                profile_window(
                    args.port, args, args.profile_dir,
                    f"{args.label}-{args.workload}",
                )
            result = run_harness(args.port, args)
        wall = time.perf_counter() - started
        time.sleep(1.5)  # let the last spans arrive
        metrics.stop()
        spans.stop()
        record["wall_s"] = round(wall, 2)
        record["result"] = result
        record["metrics"] = metrics.envelope()
        record["spans"] = {
            "count": len(spans.spans),
            "raw": spans.spans if args.keep_spans else None,
        }
        if args.profile_dir:
            traces = sorted(
                os.path.join(args.profile_dir, name)
                for name in os.listdir(args.profile_dir)
                if name.endswith(".trace.json.gz")
            )
            record["profile"] = {"dir": args.profile_dir, "traces": traces}
        print(json.dumps({"label": args.label, "wall_s": record["wall_s"],
                          "spans": len(spans.spans)}), flush=True)
    finally:
        record["cleanup"] = harness.stop(args.port, root_pid=boot.get("pid"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as stream:
        json.dump(record, stream, indent=1)
    print(json.dumps({"out": args.out, "cleanup": record["cleanup"]}))


if __name__ == "__main__":
    main()
