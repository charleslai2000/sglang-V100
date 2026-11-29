"""Compute floor, per-tier restore cost, and one profiled T010 window."""

import json
import os
import subprocess
import sys

import harness

PY = os.environ.get("E059_PYTHON", sys.executable)
HERE = os.path.dirname(os.path.abspath(__file__))
port = int(os.environ.get("E059_PORT", "30580"))


def run(script, args, log):
    with open(log, "w") as fh:
        return subprocess.run(
            [PY, os.path.join(HERE, script)] + args, stdout=fh,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONPATH=os.path.join(harness.REPO, "python")),
        ).returncode


harness.stop(port)
boot = harness.boot("PROBE", port, "L3")
print(json.dumps(boot), flush=True)
if boot["ok"]:
    print("decode rc", run("decode_probe.py", ["L3P", str(port)], "/var/tmp/e059_decode.log"), flush=True)
    print("restore rc", run("restore_probe.py", ["L3P", str(port)], "/var/tmp/e059_restore.log"), flush=True)
    # profiled T010 window: 120 requests, enough to span steady state
    trace = "/var/tmp/e059_trace_l3"
    subprocess.run(["rm", "-rf", trace])
    os.makedirs(trace, exist_ok=True)
    print(harness.req(port, "/start_profile", {"output_dir": trace}), flush=True)
    print("t010 rc", run("t010.py", ["L3PROF", str(port), "--requests", "120",
                                     "--prefixes", "48", "--prefix-len", "32768",
                                     "--question-len", "64", "--output-len", "64",
                                     "--workers", "4", "--out",
                                     "/var/tmp/e059_t010_L3PROF.jsonl"],
                         "/var/tmp/e059_t010_L3PROF.log"), flush=True)
    print(harness.req(port, "/stop_profile", {}), flush=True)
harness.stop(port)
print("PROBES_DONE", flush=True)
