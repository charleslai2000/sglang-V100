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
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as fh:
                argv = [
                    part.decode(errors="replace")
                    for part in fh.read().split(b"\x00")
                    if part
                ]
        except OSError:
            continue
        try:
            port_arg = argv.index("--port")
        except ValueError:
            continue
        is_server = (
            "sglang.launch_server" in argv
            or "legacy_replay_patch" in argv
            or any("pt_main_thread" in arg for arg in argv)
        )
        if is_server and port_arg + 1 < len(argv) and argv[port_arg + 1] == str(port):
            pids.append(int(entry))
    return pids


def _parent_pid(pid):
    try:
        with open(f"/proc/{pid}/status") as status_file:
            ppid_line = next(
                line for line in status_file if line.startswith("PPid:")
            )
        return int(ppid_line.split()[1])
    except (OSError, StopIteration, ValueError):
        return None


def _alive(pid):
    """True only for a live (non-zombie) process."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat", "rb") as stat_file:
            state = stat_file.read().rsplit(b")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != b"Z"


def _descendants(roots):
    """Return roots plus their current /proc descendants."""
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        parent = _parent_pid(pid)
        if parent is not None:
            children.setdefault(parent, []).append(pid)
    result = set(roots)
    frontier = list(roots)
    while frontier:
        for child in children.get(frontier.pop(), ()):
            if child not in result:
                result.add(child)
                frontier.append(child)
    return result


def _gpu_memory_used_mib():
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip().splitlines()[0]
        return float(output)
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def stop(port, wait=180, root_pid=None, gpu_baseline_mib=None):
    """Stop the server tree gracefully, escalating only after the grace window.

    Only the tree root gets SIGTERM: the launcher closes storage (Extent
    checkpoint) through its own shutdown path before its workers exit. SIGKILL
    is reserved for a root that is still alive when the window expires, because
    killing a scheduler mid-checkpoint is what loses the durable state.
    """
    import signal

    if gpu_baseline_mib is None:
        gpu_baseline_mib = _gpu_memory_used_mib()
    gpu_release_limit = (
        max(1500.0, gpu_baseline_mib + 512.0)
        if gpu_baseline_mib is not None
        else None
    )
    pids = set(_pids_on_port(port))
    if root_pid is not None and _alive(root_pid):
        roots = [root_pid]
    else:
        roots = [pid for pid in pids if _parent_pid(pid) not in pids]
        if not roots:
            roots = list(pids)
    # Snapshot the entire tree before shutdown can orphan workers by reparenting
    # them. Keep these PIDs in the cleanup set even after the listener exits.
    tracked = _descendants(roots)
    for pid in roots:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        tracked.update(_descendants(roots))
        alive = {pid for pid in tracked if _alive(pid)}
        used = _gpu_memory_used_mib()
        if not alive and used is not None and gpu_release_limit is not None and used <= gpu_release_limit:
            time.sleep(2)  # let the driver finish releasing allocations
            used = _gpu_memory_used_mib()
            if used is not None and used <= gpu_release_limit:
                return {"alive_pids": [], "gpu_memory_mib": used}
        time.sleep(1)

    # Graceful shutdown did not complete in time: kill the remaining process
    # tree, then require both process exit and GPU release before another boot.
    tracked.update(_descendants(roots))
    for pid in tracked:
        if _alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    cleanup_deadline = time.monotonic() + 120
    while time.monotonic() < cleanup_deadline:
        tracked.update(_descendants(roots))
        alive = {pid for pid in tracked if _alive(pid)}
        used = _gpu_memory_used_mib()
        if not alive and used is not None and gpu_release_limit is not None and used <= gpu_release_limit:
            return {"alive_pids": [], "gpu_memory_mib": used}
        time.sleep(1)
    raise RuntimeError(
        f"server cleanup failed for port {port}: alive={sorted(alive)}, "
        f"gpu_memory_mib={used}"
    )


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


def boot(label, port, tier, extra_args=(), log_dir="/var/tmp", entry=None,
         env_extra=None, deadline=900, startup_grace_s=0):
    """Launch one server for `tier`; returns its metrics dict.

    ``entry`` replaces the ``-m sglang.launch_server`` program (E060 uses it to
    boot the same store under the legacy replay implementation). ``deadline``
    bounds the readiness wait, which a large un-checkpointed WAL can exceed.
    """
    args = [PYTHON, *(entry or ["-m", "sglang.launch_server"]),
            "--port", str(port)] + BASE_ARGS
    args += TIERS[tier] + list(extra_args)
    env = dict(os.environ, **BASE_ENV)
    gpu_baseline_mib = _gpu_memory_used_mib()
    env["PYTHONPATH"] = "python"
    if env_extra:
        env.update(env_extra)
    log_path = os.path.join(log_dir, f"e059_srv_{label}.log")
    log = open(log_path, "w")
    started = time.perf_counter()
    proc = subprocess.Popen(
        args, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO
    )
    if startup_grace_s:
        # Give large legacy WALs time to pass ExtentFileBackend construction
        # before polling readiness or applying the startup deadline.
        time.sleep(startup_grace_s)
    ok, ready = False, None
    with PeakSampler() as sampler:
        deadline_at = time.time() + deadline
        while time.time() < deadline_at:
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
            "peak_mib": sampler.peak, "log": log_path, "pid": proc.pid,
            "gpu_baseline_mib": gpu_baseline_mib}


def req(port, path, payload=None, timeout=1800, headers=None):
    url = f"http://127.0.0.1:{port}{path}"
    data = None if payload is None else json.dumps(payload).encode()
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, data=data, headers=request_headers)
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


def flush(port, admin_api_key=None):
    headers = (
        {"Authorization": f"Bearer {admin_api_key}"}
        if admin_api_key
        else {}
    )
    result = req(port, "/flush_cache", {}, headers=headers)
    if "http_error" in result:
        raise RuntimeError(f"/flush_cache failed: {result['http_error']}")
    if "Cache flushed." not in result.get("raw", ""):
        raise RuntimeError(f"/flush_cache did not confirm success: {result}")
    return result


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
