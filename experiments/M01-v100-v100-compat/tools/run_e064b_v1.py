#!/usr/bin/env python3
"""Run the existing E064b benchmark against the isolated M01 v1.0 service.

Reuses E064b's contexts, clients, token ledger, and workload implementations;
only the server boot/cleanup is pinned to the isolated v1.0 source + validated
SM70 environment. Usage matches tools/run.py, with server args supplied here.
"""
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
M01 = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(M01, "../.."))
E064 = os.path.join(REPO, "experiments/E064b-service-perf/tools")
sys.path[:0] = [os.path.join(REPO, "python"), E064,
                os.path.join(REPO, "experiments/E064-reason-loop/tools")]
import argparse
import json
import bench
import run as e064_run
import harness
from telemetry import MetricsSampler, SpanCollector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--port", type=int, default=31410)
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--shared-frac", type=float, default=.5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workloads", default="decode,warm,rotate")
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--decode-fresh", type=int, default=1)
    p.add_argument("--new-min", type=int, default=256)
    p.add_argument("--new-max", type=int, default=1024)
    p.add_argument("--tokens-per-turn", type=int, default=64)
    p.add_argument("--turns", type=int, default=4)
    p.add_argument("--warm-concurrency", type=int, default=8)
    p.add_argument("--history-concurrency", type=int, default=8,
                   help="Parallel warmup requests when populating per-row history KV.")
    p.add_argument("--history-rows", type=int, default=0,
                   help="Number of rows whose history is warmed; 0 means the full batch.")
    p.add_argument("--page", type=int, default=256)
    p.add_argument("--prefix-groups", type=int, default=1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--first-turn-tokens", type=int, default=8)
    p.add_argument("--max-mamba-cache-size", type=int)
    p.add_argument(
        "--disable-decode-optimizations",
        action="store_true",
        help="Ablate both E061/E062 TileLang decode paths.",
    )
    p.add_argument(
        "--disable-cuda-graphs",
        action="store_true",
        help="Disable decode and prefill CUDA graphs for low-batch diagnostics.",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.interleave = False
    args.new_tokens = None
    args.logprobs = False
    FPM = f"ipc:///tmp/m01-e064b-{args.port}"
    srv = ["--model-path", "/var/tmp/lfm3", "--trust-remote-code",
           "--dtype", "float16", "--attention-backend", "triton",
           "--sampling-backend", "pytorch", "--host", "127.0.0.1",
           "--mem-fraction-static", "0.82", "--max-running-requests", "32",
           "--page-size", "256", "--context-length", "36864",
           "--swa-full-tokens-ratio", "0.2",
           "--cuda-graph-max-bs-decode", "32", "--enable-metrics",
           "--mamba-radix-cache-strategy", "extra_buffer",
           "--hybrid-cache-checkpoints-level", "2",
           "--mamba-track-interval", "256", "--enable-streaming-session",
           "--enable-forward-pass-metrics", "--forward-pass-metrics-ipc-name", FPM]
    if args.max_mamba_cache_size is not None:
        srv += ["--max-mamba-cache-size", str(args.max_mamba_cache_size)]
    if args.disable_cuda_graphs:
        srv += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
    import subprocess
    import urllib.request
    env = dict(os.environ)
    decode_enabled = "0" if args.disable_decode_optimizations else "1"
    shared_enabled = "0" if args.disable_decode_optimizations else "1"
    env.update(
        {
            "SGLANG_TL_DECODE": decode_enabled,
            "SGLANG_TL_SHARED_DECODE": shared_enabled,
            "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK": "1",
            "SGLANG_SKIP_FLASHINFER_VERSION_CHECK": "1",
            "PYTHONPATH": os.path.join(M01, "source/python")
            + ":"
            + os.environ.get("PYTHONPATH", ""),
        }
    )
    for item in srv:
        pass
    command=[os.path.join(M01,"tools/run_isolated.sh"),"-m","sglang.launch_server",
             "--port",str(args.port),*srv]
    log_path=f"/var/tmp/m01_e064b_v1_{args.label}.log"
    log=open(log_path,"w")
    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=REPO)
    started=time.monotonic(); ready=False
    with harness.PeakSampler() as peak:
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline and proc.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health_generate",timeout=4).read()
                ready=True; break
            except Exception: time.sleep(2)
    boot={"ok":ready,"pid":proc.pid,"port":args.port,"ready_s":round(time.monotonic()-started,1) if ready else None,"peak_mib":peak.peak,"log":log_path,"command":command}
    record = {"label":args.label,"args":vars(args),"boot":boot}
    try:
        if not boot["ok"]:
            raise SystemExit(f"boot failed: {boot}")
        harness.flush(args.port)
        contexts = bench.build_contexts(args)
        record["context"] = {"shared_tokens":contexts["shared_len"],
                             "unique_tokens":contexts["unique_len"],"batch":args.batch}
        record["cases"] = {}
        for name in args.workloads.split(","):
            harness.flush(args.port); time.sleep(1.5)
            history_setup = {"shared": None, "history": None}
            if name != "prefill":
                history_setup["shared"] = bench.warm_shared(args.port,args,contexts)
                # History warmup is setup, not the measured c32 workload.
                saved_warm_concurrency = args.warm_concurrency
                saved_batch = args.batch
                saved_contexts = contexts
                args.warm_concurrency = args.history_concurrency
                if args.history_rows > 0:
                    args.batch = min(args.history_rows, saved_batch)
                    contexts = dict(contexts)
                    contexts["history"] = contexts["history"][: args.batch]
                try:
                    history_setup["history"] = bench.warm_history(args.port,args,contexts)
                    record.setdefault("setup", {})[name] = history_setup
                finally:
                    args.warm_concurrency = saved_warm_concurrency
                    args.batch = saved_batch
                    contexts = saved_contexts
            spans = SpanCollector(FPM).start()
            t0=time.monotonic()
            if name=="prefill":
                row=bench.generate(args.port,contexts["history"][0],args.decode_tokens)
                res={"wall_s":row["wall_ms"]/1000,"rows":[row]}; rows=res["rows"]
            elif name=="decode":
                res=bench.workload_decode(args.port,args,contexts); rows=res["rows"]
            elif name=="warm":
                res=bench.workload_stream(args.port,args,contexts,0); rows=res["rows"]
            elif name=="rotate":
                res=bench.workload_stream(args.port,args,contexts,1); rows=res["rows"]
            else: raise ValueError(name)
            t1=time.monotonic(); time.sleep(1.2); spans.stop()
            ledger=bench.ledger(
                rows,
                expected_fresh=args.decode_fresh if name=="decode" else (
                    len(contexts["history"][0]) if name=="prefill" else None
                ),
            )
            safe_rows = [row for row in rows if row is not None]
            record["cases"][name]={"wall_s":res["wall_s"],"tokens_per_s":round(ledger["generated_tokens"]/max(res["wall_s"],1e-9),1),"ledger":ledger,"history_setup":history_setup,"rows":safe_rows if name!="decode" else [{k:v for k,v in row.items() if k!="output_ids"} for row in safe_rows],"phase_spans":[s for s in spans.spans if t0<=s["t"]<=t1]}
            print(name,record["cases"][name]["tokens_per_s"],flush=True)
    except BaseException as exc:
        record["failure"] = {"type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()}
        raise
    finally:
        record["cleanup"]=harness.stop(args.port,root_pid=boot.get("pid"))
        os.makedirs(os.path.dirname(os.path.abspath(args.out)),exist_ok=True)
        with open(args.out,"w") as f: json.dump(record,f,indent=1)

if __name__=="__main__": main()
