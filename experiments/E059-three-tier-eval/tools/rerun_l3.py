import json, os, subprocess, sys
import harness

PY = os.environ.get("E059_PYTHON", sys.executable)
HERE = os.path.dirname(os.path.abspath(__file__))
port = 30571
harness.stop(port)
boot = harness.boot("L3b", port, "L3")
print(json.dumps(boot), flush=True)
if boot["ok"]:
    cmd = [PY, os.path.join(HERE, "t010.py"), "L3", str(port),
           "--requests", "800", "--prefixes", "48", "--prefix-len", "32768",
           "--question-len", "64", "--output-len", "64", "--workers", "4",
           "--out", "/var/tmp/e059_t010_L3.jsonl"]
    subprocess.run(cmd, env=dict(os.environ,
                   PYTHONPATH=os.path.join(harness.REPO, "python")))
harness.stop(port)
print("L3_T010_DONE", flush=True)
