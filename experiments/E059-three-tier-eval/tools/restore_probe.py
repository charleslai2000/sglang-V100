"""Cost of getting a prefix back, per tier and length.

For each length: cold recompute, device hit, host restore (L2) and storage
restore (L3) are provoked in isolation and timed with the request's own
telemetry (stage latencies plus tier token split).
"""

import argparse
import json

import harness


def one(port, ids, max_new=4):
    r = harness.generate(port, ids, max_new=max_new, stream=True)
    h = r.get("hicache") or {}
    return {
        "ttft_ms": r["ttft_ms"],
        "tpot_ms": r["tpot_ms"],
        "cached": r["cached"],
        "tiers": r["tiers"],
        "matched_source": h.get("matched_source"),
        "restore_source": h.get("restore_source"),
        "stage_latency_s": h.get("stage_latency_seconds"),
        "pools": h.get("completed_pools"),
        "outcome": h.get("outcome"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("port", type=int)
    ap.add_argument("--lengths", default="4096,16384,32768")
    ap.add_argument("--host-evict-prefixes", type=int, default=24)
    args = ap.parse_args()
    port = args.port
    rows = []
    for length in (int(x) for x in args.lengths.split(",")):
        target = harness.prompt_of(length, salt=1300)
        others = [harness.prompt_of(length, salt=1400 + i)
                  for i in range(args.host_evict_prefixes)]
        harness.flush(port)
        cold = one(port, target)
        warm = one(port, target)
        harness.flush(port)
        host = one(port, target)
        # push the target out of the host pool so only storage still holds it
        for ids in others:
            harness.generate(port, ids, max_new=1)
        storage = one(port, target)
        row = {"length": length, "cold": cold, "device": warm,
               "host_restore": host, "storage_restore": storage}
        rows.append(row)
        print(json.dumps({k: {"ttft": v["ttft_ms"], "cached": v["cached"],
                              "tiers": v["tiers"], "src": v["matched_source"],
                              "restore": v["restore_source"],
                              "stage": v["stage_latency_s"]}
                          for k, v in row.items() if k != "length"}
                         | {"length": length}), flush=True)
    json.dump({"label": args.label, "rows": rows},
              open(f"/var/tmp/e059_restore_{args.label}.json", "w"), indent=1)


main()
