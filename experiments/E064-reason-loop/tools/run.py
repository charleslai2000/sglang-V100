"""E064: run one loop variant against a freshly booted server with telemetry.

Boots the server (tier L1/L2/L3, frozen E054 configuration), collects the
server-side ForwardPassMetrics spans and a /metrics sampler, runs `loop.py`'s
variant, and writes one evidence record: client ledgers + GPU/queue/capacity.

    python run.py --variant A --label A-32k50-L1 --port 30900 --tier L1 \
        --ctx 32768 --shared-frac 0.5 --out evidence/A-32k50-L1.json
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
sys.path.insert(0, os.path.join(HERE, "../../E063-integrated-validation/tools"))
sys.path.insert(0, HERE)

import harness  # noqa: E402
import loop  # noqa: E402
from telemetry import MetricsSampler, SpanCollector  # noqa: E402

FPM_ENDPOINT = "ipc:///tmp/e064-fpm"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["A", "B", "C", "D"], required=True)
    parser.add_argument("--label", default="run")
    parser.add_argument("--port", type=int, default=30900)
    parser.add_argument("--tier", default="L1")
    parser.add_argument("--env", default="")
    parser.add_argument("--server-args", default="")
    parser.add_argument("--sessions", type=int, default=32)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument("--prefix-groups", type=int, default=1)
    parser.add_argument("--body-tokens", type=int, default=512)
    parser.add_argument("--gen", type=int, default=480)
    parser.add_argument("--seg-min", type=int, default=32)
    parser.add_argument("--seg-max", type=int, default=84)
    parser.add_argument("--probe-len", type=int, default=8)
    parser.add_argument("--no-logprobs", action="store_true",
                        help="skip output logprobs (they cost per-step scalar reads)")
    parser.add_argument("--streaming-session", action="store_true",
                        help="add --enable-streaming-session (variant C needs it)")
    parser.add_argument("--keep-spans", action="store_true",
                        help="(always on; kept so older command lines still work)")
    parser.add_argument("--profile-dir", default="",
                        help="capture a Kineto window into this directory")
    parser.add_argument("--profile-steps", type=int, default=20)
    parser.add_argument("--profile-after-s", type=float, default=2.0,
                        help="seconds into the reasoning phase to start profiling")
    parser.add_argument("--profile-with-stack", action="store_true",
                        help="record call stacks (needed for the sync analysis)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    env_extra = {}
    for item in args.env.split(";"):
        if "=" in item:
            key, _, value = item.partition("=")
            env_extra[key.strip()] = value.strip()
    extra = [
        "--enable-forward-pass-metrics",
        "--forward-pass-metrics-ipc-name",
        FPM_ENDPOINT,
    ]
    if args.streaming_session or args.variant == "C":
        extra.append("--enable-streaming-session")
    if args.server_args:
        extra.extend(args.server_args.split())

    boot = harness.boot(f"E064_{args.label}", args.port, args.tier,
                        extra_args=extra, env_extra=env_extra)
    record = {
        "label": args.label,
        "variant": args.variant,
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
        profile_state = {}

        def on_reason_start():
            """Ask for a Kineto window once the loop under test is running."""
            if not args.profile_dir:
                return
            import threading

            def request_profile():
                profile_id = f"e064-{args.label}"
                try:
                    post = harness.req
                    post(args.port, "/start_profile", {
                        "output_dir": os.path.abspath(args.profile_dir),
                        "num_steps": args.profile_steps,
                        "activities": ["CPU", "GPU"],
                        "with_stack": bool(args.profile_with_stack),
                        "record_shapes": False,
                        "profile_id": profile_id,
                    })
                    profile_state["started"] = profile_id
                except Exception as exc:  # noqa: BLE001
                    profile_state["error"] = repr(exc)[:300]

            timer = threading.Timer(args.profile_after_s, request_profile)
            timer.daemon = True
            timer.start()

        loop_args = argparse.Namespace(
            variant=args.variant,
            sessions=args.sessions,
            ctx=args.ctx,
            shared_frac=args.shared_frac,
            prefix_groups=args.prefix_groups,
            body_tokens=args.body_tokens,
            gen=args.gen,
            seg_min=args.seg_min,
            seg_max=args.seg_max,
            probe_len=args.probe_len,
            on_reason_start=on_reason_start,
            no_logprobs=args.no_logprobs,
        )
        result = loop.run(args.port, loop_args)
        time.sleep(1.5)
        metrics.stop()
        spans.stop()
        record["wall_s"] = result["wall_s"]
        record["result"] = result
        record["metrics"] = metrics.envelope()
        record["profile"] = profile_state
        record["spans"] = {"count": len(spans.spans), "raw": spans.spans}
        print(json.dumps({"label": args.label, "variant": args.variant,
                          "wall_s": result["wall_s"],
                          "tok_per_s": result["reason_tok_per_s"],
                          "spans": len(spans.spans)}), flush=True)
    finally:
        record["cleanup"] = harness.stop(args.port, root_pid=boot.get("pid"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as stream:
        json.dump(record, stream, indent=1)
    print(json.dumps({"out": args.out, "cleanup": record["cleanup"]}))


if __name__ == "__main__":
    main()
