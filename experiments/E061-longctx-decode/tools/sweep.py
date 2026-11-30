"""E061: run probe.py over a variant matrix, one server at a time.

Usage:
    python sweep.py --variants variants.json [--only label,label] [--dry-run]

Each variant:
    {
      "label": "splitk16",
      "env": {"SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS": "0"},
      "args": ["--triton-attention-num-kv-splits", "16"],
      "contexts": "8192,32768",
      "extra": "32768:0.75",
      "reps": 3
    }

Servers run sequentially (one GPU); the probe stops each server and verifies
that process exit and GPU release happen before the next variant starts.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence"))
PROBE = os.path.join(HERE, "probe.py")
PYTHON = os.environ.get("E059_PYTHON", "/data/t011/repos/marlin_v100-g002/source/.venv/bin/python")
REPO = os.path.abspath(os.path.join(HERE, "../../.."))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--port", type=int, default=30620)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.variants) as stream:
        variants = json.load(stream)
    selected = {name for name in args.only.split(",") if name}
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(REPO, "python"), "/var/tmp/stubs"]
    )
    env.setdefault("E059_MODEL", "/var/tmp/lfm3")

    results = []
    for index, variant in enumerate(variants):
        label = variant["label"]
        if selected and label not in selected:
            continue
        out = os.path.join(EVIDENCE, f"{label}.json")
        command = [
            PYTHON,
            PROBE,
            "--label",
            label,
            "--port",
            str(args.port + index),
            "--batch",
            str(variant.get("batch", 32)),
            "--contexts",
            variant.get("contexts", "1024,8192,16384,32768"),
            "--shared-frac",
            str(variant.get("shared_frac", 0.5)),
            "--extra-case",
            variant.get("extra", ""),
            "--new-tokens",
            str(variant.get("new_tokens", 512)),
            "--decode-tokens",
            str(variant.get("decode_tokens", 64)),
            "--reps",
            str(variant.get("reps", 3)),
            "--out",
            out,
        ]
        env_extra = variant.get("env") or {}
        if env_extra:
            command += ["--env=" + ";".join(f"{k}={v}" for k, v in env_extra.items())]
        if variant.get("args"):
            command += ["--server-args=" + " ".join(variant["args"])]
        if variant.get("profile"):
            command += ["--profile-dir", variant["profile"]]
        print(json.dumps({"run": label, "command": command}), flush=True)
        if args.dry_run:
            continue
        run_env = dict(env)
        completed = subprocess.run(
            command,
            cwd=REPO,
            env=run_env,
            stdout=open(os.path.join("/var/tmp", f"e061_{label}.log"), "w"),
            stderr=subprocess.STDOUT,
        )
        record = {"label": label, "returncode": completed.returncode, "out": out}
        if os.path.exists(out):
            with open(out) as stream:
                payload = json.load(stream)
            record["boot"] = payload.get("boot")
            record["cases"] = [
                {
                    "ctx": case["ctx"],
                    "shared_frac": case["shared_frac"],
                    "batch": case["batch"],
                }
                for case in payload.get("cases", [])
            ]
            record["cleanup"] = payload.get("cleanup")
        results.append(record)
        print(json.dumps(record), flush=True)
        if completed.returncode != 0:
            raise SystemExit(f"variant {label} failed with {completed.returncode}")
    print(json.dumps({"runs": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
