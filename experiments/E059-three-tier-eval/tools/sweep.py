"""Boot each cache tier once and run both workloads against it."""

import json
import os
import subprocess
import sys

import harness

PY = os.environ.get("E059_PYTHON", sys.executable)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("E059_OUT", "/var/tmp")
C8 = [
    os.path.join(HERE, "c8.py"),
    "--host", "127.0.0.1",
    "--num-clients", "40", "--num-rounds", "20",
    "--request-length", "1024", "--sub-question-input-length", "1024",
    "--output-length", "256", "--request-rate", "8",
    "--distribution", "poisson", "--max-parallel", "64", "--seed", "42",
    "--disable-auto-run",
]
T010 = [
    os.path.join(HERE, "t010.py"),
    "--requests", "800", "--prefixes", "48", "--prefix-len", "32768",
    "--question-len", "64", "--output-len", "64", "--workers", "4",
]


def run(cmd, log):
    with open(log, "w") as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONPATH=os.path.join(harness.REPO, "python") + ":/var/tmp/stubs")).returncode


def main():
    tiers = sys.argv[1:] or ["L1", "L2", "L3"]
    port = int(os.environ.get("E059_PORT", "30570"))
    results = []
    for tier in tiers:
        if tier == "L3":
            subprocess.run(["rm", "-rf", os.environ.get("E059_L3_DIR", "/root/e059_l3")])
        harness.stop(port)
        boot = harness.boot(f"{tier}", port, tier)
        if not boot["ok"]:
            results.append({"tier": tier, "boot": boot, "error": "boot failed"})
            continue
        entry = {"tier": tier, "boot": boot, "runs": {}}
        for name, cmd, extra in (
            ("c8", C8, ["--port", str(port), "--model-path", harness.MODEL,
                        "--log-file", f"{OUT}/e059_c8_{tier}.jsonl",
                        "--tag", tier]),
            ("t010", T010, [f"T010{tier}", str(port), "--out",
                            f"{OUT}/e059_t010_{tier}.jsonl"]),
        ):
            before = harness.metrics(port)
            rc = run([PY] + cmd + extra, f"{OUT}/e059_{name}_{tier}.log")
            after = harness.metrics(port)
            entry["runs"][name] = {
                "rc": rc,
                "metrics_delta": {
                    k: after[k] - before.get(k, 0.0)
                    for k in after if k not in ("process_start_time_seconds",)
                },
            }
            print(json.dumps({"tier": tier, "run": name, "rc": rc}), flush=True)
        harness.stop(port)
        results.append(entry)
        json.dump(results, open(f"{OUT}/e059_sweep.json", "w"), indent=1)
    print("SWEEP_DONE", flush=True)


main()
