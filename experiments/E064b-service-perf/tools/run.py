"""E064-B: boot a server, run the selected workloads on warmed real contexts.

    python run.py --label base-32K50-L1 --port 31060 --tier L1 --ctx 32768 \
        --shared-frac 0.5 --batch 32 --workloads decode,warm,rotate \
        --decode-tokens 256 --tokens-per-turn 64 --turns 4 --out evidence/...

Each workload gets its own flush + warm-up so its spans and its /metrics window
describe only that workload. The prompt is built with E061's construction
(shared prefix prefilled once, unique suffix per row), so the measured phase
starts from resident KV and the checks (context, physical sharing, cache hit)
refer to a real deployment shape.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(HERE, "../../E059-three-tier-eval/tools"))
sys.path.insert(0, os.path.join(HERE, "../../E064-reason-loop/tools"))
sys.path.insert(0, HERE)

import bench  # noqa: E402
import harness  # noqa: E402
from telemetry import MetricsSampler, SpanCollector  # noqa: E402

FPM_ENDPOINT = "ipc:///tmp/e064b-fpm"


def phase_spans(collector, started, ended):
    return [s for s in collector.spans if started <= s["t"] <= ended]


def span_budget(spans):
    """Split a phase's GPU spans into extend / micro-extend / decode."""
    out = {"extend": [], "micro": [], "mixed": [], "decode": []}
    for span in spans:
        if span["decode_reqs"] == 0:
            per_req = span["prefill_tokens"] / max(span["prefill_reqs"], 1)
            out["extend" if per_req > 16 else "micro"].append(span)
        elif span["prefill_reqs"] > 0:
            out["mixed"].append(span)
        else:
            out["decode"].append(span)

    def total(name):
        return round(sum(s["gpu_ms"] for s in out[name]), 1)

    def per_forward(name):
        return bench.summarize([s["gpu_ms"] for s in out[name]], 3)

    return {
        "spans": len(spans),
        "gpu_ms": round(sum(s["gpu_ms"] for s in spans), 1),
        "extend_ms": total("extend"),
        "micro_ms": total("micro"),
        "mixed_ms": total("mixed"),
        "decode_ms": total("decode"),
        "extend_forwards": len(out["extend"]),
        "micro_forwards": len(out["micro"]),
        "mixed_forwards": len(out["mixed"]),
        "decode_forwards": len(out["decode"]),
        "extend_ms_per_forward": per_forward("extend"),
        "micro_ms_per_forward": per_forward("micro"),
        "decode_ms_per_forward": per_forward("decode"),
        "decode_batch": bench.summarize(
            [s["decode_reqs"] for s in out["decode"] if s["decode_reqs"]], 1
        ),
        "extend_tokens": sum(s["prefill_tokens"] for s in out["extend"]),
        "micro_tokens": sum(s["prefill_tokens"] for s in out["micro"]),
        "micro_batch": bench.summarize(
            [s["prefill_reqs"] for s in out["micro"] if s["prefill_reqs"]], 1
        ),
    }


def start_profile(args, port, name, state):
    """Ask for a Kineto window once the measured phase of `name` is running."""
    if not args.profile_dir or args.profile_workload != name:
        return
    import threading

    def request_profile():
        try:
            payload = json.dumps({
                "output_dir": os.path.abspath(args.profile_dir),
                "num_steps": args.profile_steps,
                "activities": ["CPU", "GPU"],
                "with_stack": False,
                "record_shapes": bool(args.profile_shapes),
                "profile_id": f"e064b-{args.label}-{name}",
            }).encode()
            request = __import__("urllib.request", fromlist=["Request"]).Request(
                f"http://127.0.0.1:{port}/start_profile",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {args.profile_admin_key}",
                },
            )
            with __import__("urllib.request", fromlist=["urlopen"]).urlopen(
                request, timeout=30
            ) as response:
                response_body = response.read().decode()[:500]
            response = {"status": response.status, "body": response_body}
            state["started"] = f"e064b-{args.label}-{name}"
            state["response"] = response
        except Exception as exc:  # noqa: BLE001
            state["error"] = repr(exc)[:300]

    timer = threading.Timer(args.profile_after_s, request_profile)
    timer.daemon = True
    timer.start()


def run_workload(args, name, port, spans, contexts):
    harness.flush(port)
    time.sleep(1.5)
    spans.spans.clear()
    record = {"workload": name}
    shared = bench.warm_shared(port, args, contexts)
    record["warm_shared"] = shared
    history = bench.warm_history(port, args, contexts)
    record["warm_history"] = history
    spans.spans.clear()

    metrics = MetricsSampler(port).start()
    profile_state = {}
    start_profile(args, port, name, profile_state)
    started = time.monotonic()
    if name == "decode":
        result = bench.workload_decode(port, args, contexts)
        rows = result["rows"]
    elif name == "warm":
        result = bench.workload_stream(port, args, contexts, 0)
        rows = result["rows"]
    elif name == "rotate":
        result = bench.workload_stream(port, args, contexts, 1)
        rows = result["rows"]
    else:
        raise SystemExit(f"unknown workload {name}")
    ended = time.monotonic()
    time.sleep(1.2)
    metrics.stop()
    window = metrics.envelope()

    record["wall_s"] = result["wall_s"]
    # A pure decode row still has to prefill its one fresh token; every other
    # workload sends its new tokens as user input, so nothing is expected.
    record["ledger"] = bench.ledger(
        rows, expected_fresh=args.decode_fresh if name == "decode" else None
    )
    record["tokens_per_s"] = round(
        record["ledger"]["generated_tokens"] / max(result["wall_s"], 1e-9), 1
    )
    record["budget"] = span_budget(phase_spans(spans, started, ended))
    record["budget"]["wall_ms"] = round(result["wall_s"] * 1000.0, 1)
    record["budget"]["duty_pct"] = round(
        100.0 * record["budget"]["gpu_ms"] / max(result["wall_s"] * 1000.0, 1e-9), 2
    )
    record["physical"] = bench.verify_physical(window, args, contexts)
    record["profile"] = profile_state
    record["metrics"] = window
    record["rows"] = rows if name != "decode" else [
        {k: v for k, v in row.items() if k != "output_ids"} for row in rows
    ]
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--port", type=int, default=31060)
    parser.add_argument("--tier", default="L1")
    parser.add_argument("--env", default="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1")
    parser.add_argument("--server-args", default="")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument("--prefix-groups", type=int, default=1)
    parser.add_argument("--interleave", action="store_true")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--page", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--decode-fresh", type=int, default=1,
                        help="fresh input tokens per row before the pure decode")
    parser.add_argument("--new-min", type=int, default=1)
    parser.add_argument("--new-max", type=int, default=1)
    parser.add_argument("--tokens-per-turn", type=int, default=64)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--first-turn-tokens", type=int, default=8,
                        help="fresh tokens on a session's first turn (never 0: a "
                             "turn repeating the warmed length re-runs a chunk)")
    parser.add_argument("--workloads", default="decode,warm,rotate")
    parser.add_argument("--logprobs", action="store_true",
                        help="collect output logprobs (parity runs)")
    parser.add_argument("--warm-concurrency", type=int, default=0,
                        help="history warm-up wave size (0 = whole batch)")
    parser.add_argument("--warm-passes", type=int, default=1,
                        help="repeat the history warm-up until every row is resident")
    parser.add_argument("--profile-dir", default="",
                        help="capture a Kineto window during this workload")
    parser.add_argument("--profile-workload", default="decode")
    parser.add_argument("--profile-steps", type=int, default=12)
    parser.add_argument("--profile-after-s", type=float, default=32.0,
                        help="Delay capture after workload submission to avoid setup forwards.")
    parser.add_argument("--profile-shapes", action="store_true",
                        help="record tensor shapes (identifies lm_head)")
    parser.add_argument("--profile-admin-key", default="e064b-local-profiler")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env_extra = {}
    for item in args.env.split(";"):
        if "=" in item:
            key, _, value = item.partition("=")
            env_extra[key.strip()] = value.strip()
    extra = ["--enable-forward-pass-metrics",
             "--forward-pass-metrics-ipc-name", FPM_ENDPOINT]
    if "warm" in args.workloads or "rotate" in args.workloads:
        extra.append("--enable-streaming-session")
    if args.profile_dir:
        extra.extend(["--admin-api-key", args.profile_admin_key])
    if args.server_args:
        extra.extend(args.server_args.split())

    boot = harness.boot(f"E064b_{args.label}", args.port, args.tier,
                        extra_args=extra, env_extra=env_extra)
    contexts = bench.build_contexts(args)
    record = {
        "label": args.label,
        "tier": args.tier,
        "env": env_extra,
        "args": vars(args),
        "boot": boot,
        "context": {
            "shared_tokens": contexts["shared_len"],
            "unique_tokens": contexts["unique_len"],
            "row_group": contexts["row_group"],
            "batch": args.batch,
            "actual_tokens": [len(row) for row in contexts["history"]],
        },
        "cases": {},
    }
    try:
        if not boot["ok"]:
            raise SystemExit(f"boot failed: {boot}")
        spans = SpanCollector(FPM_ENDPOINT).start()
        for name in [n for n in args.workloads.split(",") if n]:
            case = run_workload(args, name, args.port, spans, contexts)
            record["cases"][name] = case
            print(json.dumps({
                "label": args.label, "workload": name,
                "tok_per_s": case["tokens_per_s"],
                "wall_s": case["wall_s"],
                "recompute": case["ledger"]["history_recompute_tokens"],
                "cached_frac": case["ledger"]["cached_fraction"],
                "micro_ms": case["budget"]["micro_ms"],
                "decode_ms": case["budget"]["decode_ms"],
            }), flush=True)
        spans.stop()
    finally:
        record["cleanup"] = harness.stop(args.port, root_pid=boot.get("pid"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as stream:
        json.dump(record, stream, indent=1)
    print(json.dumps({"out": args.out, "cleanup": record["cleanup"]}))


if __name__ == "__main__":
    main()
