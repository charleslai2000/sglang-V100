"""E054 load harness: capacity, cold-start peak, and per-length serving numbers.

Tasks
  stress  <nreq> <len>     concurrent unique prompts; peak GPU, throughput, retracts
  matrix  <len,len,...>    warm -> flush -> restore per length (tier split + TTFT/TPOT)
  capacity                 distinct 8K prefixes; effective device residency
  hotprefix <prefix_len>   extend a cached prefix by 5/8/10 tokens
"""

import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/var/tmp")

CASES = json.load(open("/var/tmp/lfm3_ref/input_ids.json"))
K4 = CASES["k4"]
SHIFT = [(t + 1237) % 60000 for t in K4]
BASE = (K4 + SHIFT + K4[::-1] + SHIFT[::-1])
POOL = [t for t in BASE if t > 100]


class PeakSampler:
    def __init__(self, interval=0.1):
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _used(self):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        ).stdout.strip().splitlines()[0]
        return float(out)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self._used())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=2)


def req(port, path, payload=None, timeout=900):
    data = json.dumps(payload).encode() if payload is not None else b"{}"
    r = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            body = f.read().decode()
    except urllib.error.HTTPError as exc:
        return {"http_error": exc.code, "body": exc.read().decode()[:200]}
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return {"raw": body[:200]}


def metrics(port, names):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as f:
        text = f.read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        head = line.split("{")[0].split(" ")[0]
        for name in names:
            if head == name:
                out[name] = out.get(name, 0.0) + float(line.split()[-1])
    return out


GAUGES = [
    "sglang:kv_used_tokens", "sglang:kv_available_tokens",
    "sglang:kv_evictable_tokens", "sglang:swa_used_tokens",
    "sglang:swa_available_tokens", "sglang:mamba_used_tokens",
    "sglang:mamba_available_tokens", "sglang:token_usage",
    "sglang:cache_hit_rate",
]


def prompt_of(n, salt=0):
    ids = []
    i = salt * 977
    while len(ids) < n:
        ids.append(POOL[i % len(POOL)])
        i += 1
    return ids


def generate(port, ids, max_new=32, stream=False):
    t0 = time.perf_counter()
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0},
        "stream": stream,
    }
    if not stream:
        out = req(port, "/generate", payload)
        total = (time.perf_counter() - t0) * 1000
        meta = out.get("meta_info", {})
        return {
            "total_ms": round(total, 1),
            "ttft_ms": None,
            "tpot_ms": round((meta.get("e2e_latency", 0) * 1000) / max(max_new, 1), 1) or None,
            "prompt_tokens": meta.get("prompt_tokens"),
            "cached": meta.get("cached_tokens"),
            "details": meta.get("cached_tokens_details") or {},
            "ids": (meta.get("output_ids") or [])[:8],
            "err": out.get("http_error"),
        }
    data = json.dumps(payload).encode()
    r = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate", data=data,
        headers={"Content-Type": "application/json"},
    )
    first = None
    meta = {}
    chunks = 0
    with urllib.request.urlopen(r, timeout=1800) as f:
        for raw in f:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body in ("", "[DONE]"):
                continue
            ev = json.loads(body)
            if ev.get("meta_info"):
                meta = ev["meta_info"]
            if ev.get("text"):
                chunks += 1
                if first is None:
                    first = time.perf_counter()
    total = (time.perf_counter() - t0) * 1000
    ttft = (first - t0) * 1000 if first else None
    return {
        "total_ms": round(total, 1),
        "ttft_ms": round(ttft, 1) if ttft else None,
        "tpot_ms": round((total - ttft) / (chunks - 1), 2) if ttft and chunks > 1 else None,
        "prompt_tokens": meta.get("prompt_tokens"),
        "cached": meta.get("cached_tokens"),
        "details": meta.get("cached_tokens_details") or {},
        "ids": (meta.get("output_ids") or [])[:8],
        "err": None,
    }


def flush(port):
    for _ in range(60):
        out = req(port, "/flush_cache")
        body = json.dumps(out).lower()
        if "flushed" in body and "not flushed" not in body:
            time.sleep(1.5)
            return True
        time.sleep(1.0)
    raise RuntimeError("flush failed")


def task_stress(port, nreq, length, label):
    ids_list = [prompt_of(length, salt=i) for i in range(nreq)]
    flush(port)
    results = [None] * nreq

    def worker(i):
        try:
            results[i] = generate(port, ids_list[i], max_new=32)
        except Exception as exc:  # noqa: BLE001
            results[i] = {"err": type(exc).__name__, "detail": str(exc)[:120]}

    with PeakSampler() as sampler:
        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(nreq)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        time.sleep(0.6)
        gauges = metrics(port, GAUGES)

    ok = [r for r in results if r and not r.get("err")]
    tokens = sum(32 for _ in ok)
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms")]
    out = {
        "label": label, "nreq": nreq, "len": length,
        "ok": len(ok), "failed": nreq - len(ok),
        "wall_s": round(wall, 2),
        "decode_tok_s": round(tokens / wall, 1),
        "ttft_median_ms": round(statistics.median(ttfts), 1) if ttfts else None,
        "ttft_max_ms": max(ttfts) if ttfts else None,
        "peak_mib": sampler.peak,
        "prompt_tokens_ok": all(r.get("prompt_tokens") == length for r in ok),
        "errors": [r for r in results if r and r.get("err")][:3],
        "gauges": gauges,
    }
    print(json.dumps(out))
    return out


def task_matrix(port, lengths, label):
    rows = []
    for length in lengths:
        ids = prompt_of(length, salt=41)
        warm = generate(port, ids, max_new=8, stream=True)
        flush(port)
        with PeakSampler(0.2) as sampler:
            r = generate(port, ids, max_new=8, stream=True)
        d = r.get("details") or {}
        rows.append({
            "len": length,
            "prompt_tokens": r.get("prompt_tokens"),
            "length_ok": r.get("prompt_tokens") == length,
            "cached": r.get("cached"),
            "device": d.get("device", 0), "host": d.get("host", 0),
            "storage": d.get("storage") or 0,
            "ttft_ms": r.get("ttft_ms"),
            "total_ms": r.get("total_ms"),
            "warm_ttft_ms": warm.get("ttft_ms"),
            "ids": r.get("ids"),
            "peak_mib": sampler.peak,
        })
        print(json.dumps(rows[-1]), flush=True)
    out = {"label": label, "rows": rows}
    return out


def task_capacity(port, label, prefix_len=8192, max_n=12):
    """Distinct prefixes; read device residency after each insert (no flush)."""
    flush(port)
    rows = []
    for i in range(max_n):
        ids = prompt_of(prefix_len, salt=700 + i)
        r = generate(port, ids, max_new=4)
        g = metrics(port, GAUGES)
        rows.append({
            "i": i, "cached": r.get("cached"), "ttft_ms": r.get("ttft_ms"),
            "kv_used": g.get("sglang:kv_used_tokens"),
            "kv_available": g.get("sglang:kv_available_tokens"),
            "swa_used": g.get("sglang:swa_used_tokens"),
            "mamba_used": g.get("sglang:mamba_used_tokens"),
        })
        print(json.dumps(rows[-1]), flush=True)
    out = {"label": label, "prefix_len": prefix_len, "rows": rows}
    return out


def task_hotprefix(port, label, prefix_len=4096, extends=(5, 8, 10), repeats=5):
    flush(port)
    ids = prompt_of(prefix_len, salt=99)
    generate(port, ids, max_new=4)
    rows = []
    for k in extends:
        samples = []
        hit = None
        for _ in range(repeats):
            r = generate(port, ids + [7] * k, max_new=8, stream=True)
            samples.append(r["ttft_ms"])
            hit = r.get("cached")
        rows.append({
            "extend_tokens": k,
            "ttft_median_ms": round(statistics.median(samples), 2),
            "ttft_min_ms": round(min(samples), 2),
            "cached_tokens": hit,
        })
        print(json.dumps(rows[-1]), flush=True)
    return {"label": label, "prefix_len": prefix_len, "rows": rows}


def main():
    port, task = int(sys.argv[1]), sys.argv[2]
    if task == "stress":
        out = task_stress(port, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif task == "matrix":
        out = task_matrix(port, [int(x) for x in sys.argv[3].split(",")], sys.argv[4])
    elif task == "capacity":
        out = task_capacity(port, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8192)
    elif task == "hotprefix":
        out = task_hotprefix(port, sys.argv[3],
                             int(sys.argv[4]) if len(sys.argv) > 4 else 4096)
    else:
        raise SystemExit(f"unknown task {task}")
    json.dump(out, open(f"/var/tmp/e054_{task}_{out['label']}.json", "w"), indent=1)


if __name__ == '__main__':
    main()
