"""E054 boot harness: launch the server, sample GPU memory, parse pool sizes.

Usage: e054_boot.py <label> <port> <mem_fraction> <l3_dir> [extra args...]
Writes /var/tmp/e054_boot_<label>.json with the memory timeline, the device
pool sizes reported by the server, and the cold-start peak.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request

PY = "/data/t011/repos/marlin_v100-g002/source/.venv/bin/python"
REPO = "/data/workspace/3rdparty/sglang-V100"


def gpu_used_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.strip().splitlines()[0]
    return float(out)


def build_cmd(port, mem_fraction, l3_dir, extra):
    cmd = [
        PY, "-m", "sglang.launch_server",
        "--model-path", "/var/tmp/lfm3",
        "--trust-remote-code",
        "--dtype", "float16",
        "--attention-backend", "triton",
        "--sampling-backend", "pytorch",
        "--context-length", "36864",
        "--mem-fraction-static", str(mem_fraction),
        "--max-running-requests", "32",
        "--cuda-graph-max-bs-decode", "32",
        "--mamba-radix-cache-strategy", "extra_buffer",
        "--enable-hierarchical-cache",
        "--hicache-host-memory-mode", "cache",
        "--hicache-host-memory-fraction", "0.05",
        "--hicache-io-backend", "direct",
        "--hicache-mem-layout", "page_first_direct",
        "--hicache-storage-backend", "extent",
        "--hicache-storage-prefetch-policy", "wait_complete",
        "--hicache-storage-backend-extra-config",
        json.dumps({
            "storage_dir": l3_dir,
            "file_size": "40G",
            "extent_size": "64M",
            "prefetch_timeout_base": 20.0,
            "prefetch_timeout_per_ki_token": 5.0,
        }),
        "--page-size", "256",
        "--enable-metrics",
        "--port", str(port),
        "--host", "127.0.0.1",
    ]
    return cmd + extra


POOL_PATTERNS = [
    ("full_swa_tokens", r"full_layer_tokens=(\d+), swa_layer_tokens=(\d+)"),
    ("max_total", r"max_total_num_tokens[=: ]+(\d+)"),
    ("mamba_slots", r"[Mm]amba[^\n]*?size[=: ]+(\d{2,})"),
    ("mem_lines", r"((?:KV|kv|Memory pool|pool)[^\n]{0,120}?(?:\d+\.\d+ GB|\d+ MiB))"),
]


def main():
    label, port, mem_fraction, l3_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    extra = sys.argv[5:]
    os.makedirs(l3_dir, exist_ok=True)
    log_path = f"/var/tmp/e054_srv_{label}.log"
    log = open(log_path, "w")
    env = dict(os.environ)
    env["SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"] = "1"
    env["PYTHONPATH"] = "python"
    base = gpu_used_mib()
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        build_cmd(port, mem_fraction, l3_dir, extra),
        cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
    )

    samples = []
    ready_ns = None
    while time.perf_counter() - t0 < 420:
        used = gpu_used_mib()
        samples.append((round(time.perf_counter() - t0, 2), used))
        if ready_ns is None:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=1
                ) as resp:
                    if resp.status == 200:
                        ready_ns = time.perf_counter() - t0
            except Exception:
                pass
        if ready_ns is not None and time.perf_counter() - t0 > ready_ns + 6:
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)

    text = open(log_path, errors="replace").read()
    result = {
        "label": label,
        "ok": ready_ns is not None,
        "base_mib": base,
        "ready_s": None if ready_ns is None else round(ready_ns, 1),
        "peak_mib": max(u for _, u in samples) if samples else None,
        "steady_mib": samples[-1][1] if samples else None,
        "pool_log": [
            ln for ln in text.splitlines()
            if re.search(r"full_layer_tokens|swa_layer_tokens|max_total_num_tokens|"
                         r"mamba|Mamba|Mem fraction|memory pool|KV Cache|kv cache", ln)
            and "server_args" not in ln
        ][-14:],
        "samples_tail": samples[-8:],
        "error": None if ready_ns is not None else text[-2500:],
    }
    json.dump(result, open(f"/var/tmp/e054_boot_{label}.json", "w"), indent=1)
    print(json.dumps({k: result[k] for k in
                      ("label", "ok", "base_mib", "peak_mib", "steady_mib", "ready_s")}))
    for ln in result["pool_log"]:
        print("  " + ln[:200])
    if not result["ok"]:
        print(result["error"][-1200:])
        subprocess.run(["fuser", "-k", f"{port}/tcp"], capture_output=True)


main()
