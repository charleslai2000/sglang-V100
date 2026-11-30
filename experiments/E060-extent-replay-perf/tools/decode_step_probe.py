"""Collect real CUDA DeviceTimer/FPM decode-step spans from an SGLang server.

Runs one cold L3 server, warms unique 32K prefixes, then captures one-token
iterations using the production FP16 + TileLang configuration. FPM wall_time is
the DeviceTimer GPU event span, not request TPOT.
"""
import json
import os
import sys
import time

import zmq

HERE = os.path.dirname(os.path.abspath(__file__))
E059_TOOLS = os.path.abspath(os.path.join(HERE, "../../E059-three-tier-eval/tools"))
sys.path.insert(0, E059_TOOLS)
import harness

from sglang.srt.observability.forward_pass_metrics import decode

PORT = int(os.environ.get("E060_PORT", "30572"))
LABEL = "E060_decode"
OUT = os.environ.get("E060_DECODE_OUT", os.path.join(os.path.dirname(HERE), "evidence/decode_fpm.json"))


def main():
    endpoint = "ipc:///tmp/e060-fpm"
    boot = harness.boot(
        LABEL,
        PORT,
        "L3",
        extra_args=["--enable-forward-pass-metrics", "--forward-pass-metrics-ipc-name", endpoint],
        log_dir=os.environ.get("E060_LOG_DIR", "/var/tmp"),
    )
    result = {"boot": boot, "endpoint": endpoint, "decode": []}
    if not boot["ok"]:
        harness.stop(PORT)
        with open(OUT, "w") as f:
            json.dump(result, f, indent=2)
        raise SystemExit("server did not become ready")

    # Let the SUB handshake settle before issuing the measured decode iterations.
    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.setsockopt(zmq.RCVTIMEO, 100)
    sock.connect(endpoint + ".0")
    time.sleep(1)
    ids = harness.prompt_of(32768, salt=8200)
    warm = harness.generate(PORT, ids, max_new=1)
    result["warmup"] = {
        k: warm.get(k) for k in ("err", "ttft_ms", "cached", "prompt_tokens")
    }
    # Warm the exact 32769-token prefix that the first measured Decode step will
    # consume (the preceding request ended after a 32768-token cached prefix).
    cached_prompt = ids + [ids[-1]]
    prefix_warm = harness.generate(PORT, cached_prompt, max_new=1)
    result["prefix_warmup"] = {
        k: prefix_warm.get(k)
        for k in ("err", "ttft_ms", "cached", "prompt_tokens")
    }
    while True:
        try:
            sock.recv_multipart()
        except zmq.Again:
            break
    req = harness.generate(PORT, cached_prompt, max_new=32, stream=True, timeout=600)
    if req.get("err"):
        result.setdefault("request_errors", []).append(req["err"])
    deadline = time.monotonic() + 5
    seen = []
    while time.monotonic() < deadline:
        try:
            _, _, payload = sock.recv_multipart()
        except zmq.Again:
            continue
        msg = decode(payload)
        scheduled = msg.scheduled_requests
        if scheduled.num_decode_requests and scheduled.sum_decode_kv_tokens > 10000:
            seen.append({
                "counter_id": msg.counter_id,
                "gpu_span_ms": msg.wall_time * 1000,
                "num_decode_requests": scheduled.num_decode_requests,
                "sum_decode_kv_tokens": scheduled.sum_decode_kv_tokens,
                "var_decode_kv_tokens": scheduled.var_decode_kv_tokens,
                "queued_prefill": msg.queued_requests.num_prefill_requests,
            })
    result["decode"].extend(seen)
    print(json.dumps({"spans": seen, "request_tpot_ms": req.get("tpot_ms")}), flush=True)
    sock.close(linger=0)
    ctx.term()
    harness.stop(PORT)
    gpu_spans = sorted(x["gpu_span_ms"] for x in result["decode"])
    result["decode_step_ms"] = {
        "count": len(gpu_spans),
        "median": gpu_spans[len(gpu_spans) // 2] if gpu_spans else None,
        "p90": gpu_spans[int(0.9 * (len(gpu_spans) - 1))] if gpu_spans else None,
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["decode_step_ms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
