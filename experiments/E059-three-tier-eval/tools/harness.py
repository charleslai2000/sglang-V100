"""Self-contained serving harness for the three-tier cache evaluation.

No dependency on scratch scripts: server boot, tier flags, workload payloads,
request accounting and tier telemetry all live here.
"""

import json
import os
import signal
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PYTHON = os.environ.get(
    "E059_PYTHON", "/data/t011/repos/marlin_v100-g002/source/.venv/bin/python"
)
MODEL = os.environ.get("E059_MODEL", "/var/tmp/lfm3")

# Frozen FP16 production configuration (E054), plus the TileLang dispatch from
# E057/E058 and the ordinary (non split-KV) micro-extend path.
BASE_ARGS = [
    "--model-path", MODEL,
    "--trust-remote-code",
    "--dtype", "float16",
    "--attention-backend", "triton",
    "--sampling-backend", "pytorch",
    "--host", "127.0.0.1",
    "--enable-metrics",
    "--mamba-radix-cache-strategy", "extra_buffer",
    "--mem-fraction-static", "0.82",
    "--max-mamba-cache-size", "2048",
    "--swa-full-tokens-ratio", "0.2",
    "--page-size", "256",
    "--context-length", "36864",
    "--max-running-requests", "32",
    "--cuda-graph-max-bs-decode", "32",
]
BASE_ENV = {
    "SGLANG_TL_PREFILL": "1",
    "SGLANG_TL_VERIFY": "0",
    "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK": "1",
    "SGLANG_SKIP_FLASHINFER_VERSION_CHECK": "1",
}

TIERS = {
    # device radix only
    "L1": [],
    # + host (L2) as a persistent cache tier
    "L2": [
        "--enable-hierarchical-cache",
        "--hicache-host-memory-mode", "cache",
        "--hicache-host-memory-fraction", os.environ.get("E059_HOST_FRACTION", "0.6"),
        "--hicache-write-policy", "write_through",
    ],
    # + extent file backend (L3)
    "L3": [
        "--enable-hierarchical-cache",
        "--hicache-host-memory-mode", "cache",
        "--hicache-host-memory-fraction", os.environ.get("E059_HOST_FRACTION", "0.6"),
        "--hicache-io-backend", "direct",
        "--hicache-mem-layout", "page_first_direct",
        "--hicache-write-policy", "write_through",
        "--hicache-storage-backend", "extent",
        "--hicache-storage-prefetch-policy", "wait_complete",
        "--hicache-storage-backend-extra-config", json.dumps({
            "storage_dir": os.environ.get("E059_L3_DIR", "/root/e059_l3"),
            "file_size": os.environ.get("E059_L3_FILE", "12G"),
            "extent_size": "64M",
            "prefetch_timeout_base": 20.0,
            "prefetch_timeout_per_ki_token": 5.0,
        }),
    ],
}


def _port_open(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def _pids_on_port(port):
    """Every process whose command line names this server port.

    A launched engine forks a scheduler child and renames some workers, so the
    listening socket and the GPU allocation can live in different pids; both
    must go or the next boot runs out of device memory.
    """
    needle = f"--port {port}"
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as fh:
                cmd = fh.read().replace(b"\x00", b" ").decode(errors="replace")
        except OSError:
            continue
        if needle in cmd and ("sglang" in cmd or "pt_main_thread" in cmd):
            pids.append(int(entry))
    return pids


def stop(port, wait=40):
    """Stop the whole server tree holding `port` without matching our shell."""
    subprocess.run(["fuser", "-k", f"{port}/tcp"], capture_output=True)
    for _ in range(wait):
        for pid in _pids_on_port(port):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if not _port_open(port):
            break
        time.sleep(1)
    # wait for the device memory to come back (a stale pool OOMs the next boot)
    for _ in range(60):
        try:
            used = float(subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True).stdout.strip().splitlines()[0])
        except Exception:
            used = 0.0
        if used < 1500:
            break
        time.sleep(2)
    time.sleep(2)


class PeakSampler:
    def __init__(self, interval=0.1):
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True,
                ).stdout.strip().splitlines()[0]
                self.peak = max(self.peak, float(out))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()


def boot(label, port, tier, extra_args=(), log_dir="/var/tmp"):
    """Launch one server for `tier`; returns its metrics dict."""
    args = [PYTHON, "-m", "sglang.launch_server", "--port", str(port)] + BASE_ARGS
    args += TIERS[tier] + list(extra_args)
    env = dict(os.environ, **BASE_ENV)
    env["PYTHONPATH"] = "python"
    log_path = os.path.join(log_dir, f"e059_srv_{label}.log")
    log = open(log_path, "w")
    started = time.perf_counter()
    proc = subprocess.Popen(
        args, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO
    )
    ok, ready = False, None
    with PeakSampler() as sampler:
        deadline = time.time() + 900
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health_generate", timeout=5
                ).read()
                ok, ready = True, time.perf_counter() - started
                break
            except Exception:
                time.sleep(2)
    return {"label": label, "tier": tier, "port": port, "ok": ok,
            "ready_s": round(ready, 1) if ready else None,
            "peak_mib": sampler.peak, "log": log_path, "pid": proc.pid}


def req(port, path, payload=None, timeout=1800):
    url = f"http://127.0.0.1:{port}{path}"
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = resp.read().decode()
            try:
                return json.loads(body)
            except json.JSONDecodeError:
                return {"raw": body}
    except urllib.error.HTTPError as exc:
        return {"http_error": f"{exc.code}: {exc.read().decode()[:400]}"}
    except Exception as exc:  # noqa: BLE001
        return {"http_error": repr(exc)[:400]}


def flush(port):
    return req(port, "/flush_cache", {})


def metrics(port):
    text = req(port, "/metrics").get("raw", "")
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(" ")
        try:
            out[key] = float(value)
        except ValueError:
            continue
    return out


def generate(port, ids, max_new=32, stream=False, return_logprob=False, timeout=1800):
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0},
        "return_logprob": return_logprob,
        "stream": stream,
    }
    t0 = time.perf_counter()
    if not stream:
        out = req(port, "/generate", payload, timeout=timeout)
        meta = out.get("meta_info", {})
        return {
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": meta.get("completion_tokens"),
            "cached": meta.get("cached_tokens"),
            "tiers": meta.get("cached_tokens_details") or {},
            "hicache": meta.get("hicache"),
            "ttft_ms": round((meta.get("ttft") or 0) * 1000, 2) if meta.get("ttft") else None,
            "ids": meta.get("output_ids") or [],
            "logprobs": [x[0] for x in (meta.get("output_token_logprobs") or [])],
            "err": out.get("http_error"),
        }
    # streaming: TTFT is the first chunk's arrival
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    ttft, last, meta = None, None, {}
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            last = obj
            meta = obj.get("meta_info", meta)
    total = (time.perf_counter() - t0) * 1000
    return {
        "wall_ms": round(total, 1),
        "ttft_ms": round(ttft, 2) if ttft else None,
        "tpot_ms": round((total - (ttft or 0)) / max(max_new - 1, 1), 2),
        "prompt_tokens": meta.get("prompt_tokens"),
        "cached": meta.get("cached_tokens"),
        "tiers": meta.get("cached_tokens_details") or {},
        "hicache": meta.get("hicache"),
        "err": meta.get("http_error"),
    }


_POOL = None


def pool_ids():
    """Deterministic token pool from the reference prompt (repo-independent)."""
    global _POOL
    if _POOL is None:
        ref = os.path.join(os.path.dirname(__file__), "..", "evidence", "pool.json")
        if os.path.exists(ref):
            _POOL = json.load(open(ref))
        else:
            import random

            rng = random.Random(20261129)
            _POOL = [rng.randrange(100, 60000) for _ in range(8192)]
    return _POOL


def prompt_of(n, salt=0):
    pool = pool_ids()
    i = salt * 977
    return [pool[(i + k) % len(pool)] for k in range(n)]


def summarize(rows, key="ttft_ms"):
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return {}
    vals.sort()
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "p90": round(vals[int(0.9 * (len(vals) - 1))], 2),
        "p99": round(vals[int(0.99 * (len(vals) - 1))], 2),
        "max": round(vals[-1], 2),
    }
