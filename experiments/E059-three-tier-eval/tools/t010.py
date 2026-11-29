"""T010-style long-context, working-set-resident workload (800 requests).

Same protocol as the reference T010: a long context per request, a working set
several times the device cache, and 800 requests issued in order so that each
prefix is revisited after it has plausibly been evicted. Scaled to this host
(31 GiB RAM, 16 GiB GPU): 32 distinct 32K prefixes = 1.05M token working set.
"""

import argparse
import json
import statistics
import threading
import time

import harness


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("port", type=int)
    ap.add_argument("--requests", type=int, default=800)
    ap.add_argument("--prefixes", type=int, default=32)
    ap.add_argument("--prefix-len", type=int, default=32768)
    ap.add_argument("--question-len", type=int, default=64)
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    harness.flush(args.port)
    bases = [harness.prompt_of(args.prefix_len, salt=900 + i)
             for i in range(args.prefixes)]
    questions = [
        [1000 + 7 * v + k for k in range(args.question_len)]
        for v in range(args.variants)
    ]

    rows, lock = [], threading.Lock()
    idx = {"n": 0}
    started = time.perf_counter()

    def worker():
        while True:
            with lock:
                if idx["n"] >= args.requests:
                    return
                n = idx["n"]
                idx["n"] += 1
            b = bases[n % args.prefixes]
            q = questions[(n // args.prefixes) % args.variants]
            r = harness.generate(args.port, b + q, max_new=args.output_len,
                                 stream=True)
            r["i"] = n
            r["prefix_id"] = n % args.prefixes
            with lock:
                rows.append(r)

    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    wall = time.perf_counter() - started

    out_tokens = sum(args.output_len for _ in rows)
    tier_tokens = {"device": 0, "host": 0, "storage": 0}
    for r in rows:
        for k in tier_tokens:
            tier_tokens[k] += int((r.get("tiers") or {}).get(k) or 0)
    hicache_rows = [r["hicache"] for r in rows if r.get("hicache")]
    sources = {}
    restore = {}
    for h in hicache_rows:
        sources[h.get("matched_source")] = sources.get(h.get("matched_source"), 0) + 1
        restore[h.get("restore_source")] = restore.get(h.get("restore_source"), 0) + 1

    summary = {
        "label": args.label,
        "workload": "T010",
        "params": vars(args),
        "requests_done": len(rows),
        "wall_s": round(wall, 1),
        "output_tokens": out_tokens,
        "output_tps": round(out_tokens / wall, 2),
        "request_tps": round(len(rows) / wall, 3),
        "ttft_ms": harness.summarize(rows, "ttft_ms"),
        "tpot_ms": harness.summarize(rows, "tpot_ms"),
        "cached_tier_tokens": tier_tokens,
        "matched_source": sources,
        "restore_source": restore,
        "errors": sum(1 for r in rows if r.get("err")),
        "working_set_tokens": args.prefixes * (args.prefix_len + args.question_len),
    }
    path = args.out or f"/var/tmp/e059_t010_{args.label}.jsonl"
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    json.dump(summary, open(path.replace(".jsonl", "_summary.json"), "w"), indent=1)
    print(json.dumps(summary), flush=True)


main()
