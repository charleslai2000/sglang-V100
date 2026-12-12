#!/usr/bin/env python3
"""Run one matched E061 b32 Graph workload with targeted Q/K/V capture."""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
M01 = os.path.abspath(os.path.join(HERE, "../.."))
ROOT = os.path.abspath(os.path.join(M01, "../.."))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("tl", "native"), required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--evidence", required=True)
    p.add_argument("--layer", type=int, default=2)
    args = p.parse_args()

    source_file = os.path.join(M01, "tools/targeted_attention_probe/sitecustomize.py")
    capture_dir = os.path.join(M01, "evidence/attention-captures", args.label)
    os.makedirs(capture_dir, exist_ok=True)
    for stale in os.listdir(capture_dir):
        if stale.endswith(".pt"):
            os.unlink(os.path.join(capture_dir, stale))
    env = dict(os.environ)
    env.update({
        "M01_DIVERGENCE_SPEC": os.path.abspath(args.spec),
        "M01_DIVERGENCE_CAPTURE_DIR": capture_dir,
        "M01_DIVERGENCE_CAPTURE_LAYER": str(args.layer),
        "M01_DIVERGENCE_LAYER": str(args.layer),
        "M01_DIVERGENCE_CONTEXT": "16384",
        "M01_DIVERGENCE_FRESH": "1",
        "M01_SESSION_BOUNDARY_PROBE_DIR": os.path.join(M01, "tools/session_boundary_probe"),
        "M01_TARGETED_CAPTURE_PROBE_DIR": os.path.dirname(source_file),
    })
    command = [
        "/data/t011/venv/sglang/bin/python",
        os.path.join(M01, "tools/run_e064b_v1.py"),
        "--label", args.label,
        "--port", str(args.port),
        "--ctx", "16384",
        "--shared-frac", "0.5",
        "--batch", "32",
        "--workloads", "decode",
        "--decode-tokens", "132",
        "--decode-fresh", "1",
        "--history-concurrency", "4",
        "--history-setup", "full",
        "--history-rows", "0",
        "--max-mamba-cache-size", "2048",
        "--session-boundary-probe",
        "--tl-disable-lean-attention",
        "--retain-output-ids",
    ] + (["--disable-decode-optimizations"] if args.arm == "native" else []) + [
        "--out", os.path.abspath(args.evidence),
    ]
    # Disable only E062; the SGLANG_TL_DECODE flag selects E061 native vs TileLang.
    env["SGLANG_TL_DECODE"] = "0" if args.arm == "native" else "1"
    env["SGLANG_TL_SHARED_DECODE"] = "0"
    env["M01_DIVERGENCE_CAPTURE_LAYER"] = str(args.layer)

    # run_e064b_v1 spawns its serving child; the isolated launcher prepends both
    # probe directories so sitecustomize runs from the server process startup.
    proc = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if proc.returncode:
        raise SystemExit(proc.returncode)
    files = sorted(name for name in os.listdir(capture_dir) if name.endswith(".pt"))
    if not files:
        raise RuntimeError(f"no targeted production Attention captures in {capture_dir}")
    for name in files:
        src = os.path.join(capture_dir, name)
        dst = os.path.join(
            os.path.dirname(os.path.abspath(args.output)),
            args.label + "-" + args.arm + "-" + name,
        )
        os.replace(src, dst)
    with open(args.output, "w") as stream:
        json.dump({"arm": args.arm, "capture_dir": capture_dir, "files": files,
                   "evidence": os.path.abspath(args.evidence), "returncode": proc.returncode},
                  stream, indent=2)


if __name__ == "__main__":
    main()
