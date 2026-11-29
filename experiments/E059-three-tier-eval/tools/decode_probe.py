"""Pure-decode timing: separates compute cost from cache-induced GPU idle.

Primes each length once, then measures decode-only throughput/TPOT at several
batches so a tier's TTFT gain can be read against a fixed compute floor.
"""

import argparse
import json
import statistics
import threading
import time

import harness


def batch_decode(port, ids_list, max_new):
    out = [None] * len(ids_list)

    def one(i, ids):
        t0 = time.perf_counter()
        r = harness.generate(port, ids, max_new=max_new, stream=True)
        out[i] = {
            "ms": (time.perf_counter() - t0) * 1000,
            "ttft_ms": r["ttft_ms"],
            "tpot_ms": r["tpot_ms"],
            "tiers": r["tiers"],
        }

    th = [threading.Thread(target=one, args=(i, ids)) for i, ids in enumerate(ids_list)]
    t0 = time.perf_counter()
    [t.start() for t in th]
    [t.join() for t in th]
    wall = (time.perf_counter() - t0) * 1000
    return {
        "n": len(ids_list),
        "wall_ms": round(wall, 1),
        "decode_tps": round(len(ids_list) * max_new / (wall / 1000), 2),
        "ttft_median_ms": round(statistics.median(o["ttft_ms"] for o in out), 2),
        "tpot_median_ms": round(statistics.median(o["tpot_ms"] for o in out), 3),
        "rows": out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("port", type=int)
    ap.add_argument("--lengths", default="1024,8192,32768")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--max-new", type=int, default=64)
    args = ap.parse_args()
    harness.flush(args.port)
    rows = []
    for length in (int(x) for x in args.lengths.split(",")):
        bases = [harness.prompt_of(length, salt=400 + i) for i in range(32)]
        for ids in bases:
            harness.generate(args.port, ids, max_new=1)
        for bs in (int(x) for x in args.batches.split(",")):
            # warm the exact batch shape once
            batch_decode(args.port, bases[:bs], 8)
            r = batch_decode(args.port, bases[:bs], args.max_new)
            r.pop("rows")
            r.update({"length": length, "batch": bs})
            rows.append(r)
            print(json.dumps(r), flush=True)
    json.dump({"label": args.label, "rows": rows},
              open(f"/var/tmp/e059_decode_{args.label}.json", "w"), indent=1)


main()
