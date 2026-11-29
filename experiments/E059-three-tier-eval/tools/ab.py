"""Targeted A/B: storage prefetch policy, and host-tier capacity at the LRU cliff."""

import json
import os
import statistics
import subprocess
import sys
import threading
import time

import harness


class UtilSampler:
    """GPU busy fraction while a workload runs: the direct idle measure."""

    def __init__(self, interval=0.1):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            ).stdout.strip().splitlines()
            if out:
                util, mem = out[0].split(",")
                self.samples.append((float(util), float(mem)))
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def summary(self):
        utils = [u for u, _ in self.samples]
        if not utils:
            return {}
        utils.sort()
        busy = sum(1 for u in utils if u >= 50)
        return {
            "median_util": round(statistics.median(utils), 1),
            "p10_util": round(utils[int(0.1 * (len(utils) - 1))], 1),
            "p90_util": round(utils[int(0.9 * (len(utils) - 1))], 1),
            "idle_frac": round(1 - busy / len(utils), 3),
            "peak_mib": max(m for _, m in self.samples),
        }

PY = os.environ.get("E059_PYTHON", sys.executable)
HERE = os.path.dirname(os.path.abspath(__file__))
port = int(os.environ.get("E059_PORT", "30585"))
REQUESTS = os.environ.get("E059_AB_REQUESTS", "200")

CASES = [
    ("B_06", "L2", [], "0.6"),
    ("B_08", "L2", [], "0.8"),
    ("B_10", "L2", [], "1.0"),
]


def main():
    results = []
    for label, tier, extra, fraction in CASES:
        os.environ["E059_HOST_FRACTION"] = fraction
        # tier flag lists are built at import time, so rebuild the fraction arg
        if tier == "L2":
            harness.TIERS["L2"] = [
                "--enable-hierarchical-cache",
                "--hicache-host-memory-mode", "cache",
                "--hicache-host-memory-fraction", fraction,
                "--hicache-write-policy", "write_through",
            ]
        harness.stop(port)
        boot = harness.boot(label, port, tier, extra_args=extra)
        entry = {"label": label, "tier": tier, "fraction": fraction,
                 "extra": extra, "boot": {k: boot[k] for k in ("ok", "ready_s", "peak_mib")}}
        if boot["ok"]:
            before = harness.metrics(port)
            util = UtilSampler()
            util.__enter__()
            cmd = [PY, os.path.join(HERE, "t010.py"), label, str(port),
                   "--requests", REQUESTS, "--prefixes", "48",
                   "--prefix-len", "32768", "--question-len", "64",
                   "--output-len", "64", "--workers", "4",
                   "--out", f"/var/tmp/e059_ab_{label}.jsonl"]
            subprocess.run(cmd, env=dict(os.environ,
                           PYTHONPATH=os.path.join(harness.REPO, "python")))
            util.__exit__()
            entry["util"] = util.summary()
            after = harness.metrics(port)
            entry["metrics_delta"] = {
                k: after[k] - before.get(k, 0.0) for k in after
                if "prefill_effective" in k or "evicted_tokens" in k
                or "cached_tokens_total" in k
            }
        results.append(entry)
        json.dump(results, open("/var/tmp/e059_ab.json", "w"), indent=1)
    harness.stop(port)
    print("AB_DONE", flush=True)


main()
