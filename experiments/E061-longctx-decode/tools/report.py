"""E061: summarise probe evidence into the report tables.

    python report.py evidence/baseline.json [evidence/v_*.json ...]

Prints markdown tables:
  1. b32 context curve (GPU step time, residency, physical KV sharing),
  2. batch controls (b1/b8/b32 at the same context),
  3. variant deltas against the baseline row with the same (ctx, shared_frac).
"""
import argparse
import glob
import json
import os


def load(paths):
    records = []
    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            with open(path) as stream:
                payload = json.load(stream)
            payload["_path"] = path
            records.append(payload)
    return records


def steady(case, key="steady_decode_gpu_ms"):
    reps = [rep for rep in case["decode"] if not rep.get("profiled")]
    values = [rep[key]["median"] for rep in reps if rep.get(key)]
    if not values:
        return None
    return min(values)


def client(case, key):
    reps = [rep for rep in case["decode"] if not rep.get("profiled")]
    values = [rep[key]["median"] for rep in reps if rep.get(key)]
    return min(values) if values else None


def envelope(case, key, field="max"):
    reps = [rep for rep in case["decode"] if not rep.get("profiled")]
    values = [
        rep["metrics_envelope"][key][field]
        for rep in reps
        if rep.get("metrics_envelope", {}).get(key)
    ]
    return max(values) if values else None


def fmt(value, digits=2, scale=1.0):
    if value is None:
        return "-"
    return f"{value * scale:.{digits}f}"


def row(record, case, label=None):
    batch = case["batch"]
    ctx = case["ctx"]
    ms = steady(case)
    kv_used = envelope(case, "sglang:kv_used_tokens") or envelope(
        case, "sglang:num_used_tokens"
    )
    ideal = batch * ctx
    sharing = (kv_used / ideal) if (kv_used and ideal) else None
    return {
        "label": label or record["label"],
        "batch": batch,
        "ctx": ctx,
        "frac": case["shared_frac"],
        "gpu_ms": ms,
        "per_req_ms": (ms / batch) if ms else None,
        "kv_tokens": kv_used,
        "sharing": sharing,
        "full_usage": envelope(case, "sglang:full_token_usage"),
        "running": envelope(case, "sglang:num_running_reqs"),
        "queue": envelope(case, "sglang:num_queue_reqs"),
        "cache_hit": envelope(case, "sglang:cache_hit_rate"),
        "ttft_ms": client(case, "ttft_ms"),
        "tpot_ms": client(case, "tpot_ms"),
        "spans": case["decode"][0]["steady_decode_spans"],
        "cached": case["decode"][0]["cached_tokens"]["median"],
        "graph": envelope(case, "sglang:cuda_graph_passes_total"),
    }


HEADER = (
    "| run | b | ctx | shared | GPU ms/step | ms/req/step | kv tokens | share | "
    "full% | queue | TTFT ms | TPOT ms | spans |"
)
SEP = "|" + "---|" * 14


def emit(rows):
    print(HEADER)
    print(SEP)
    for r in rows:
        print(
            f"| {r['label']} | {r['batch']} | {r['ctx']} | {r['frac']:.2f} | "
            f"{fmt(r['gpu_ms'])} | {fmt(r['per_req_ms'], 3)} | "
            f"{fmt(r['kv_tokens'], 0)} | {fmt(r['sharing'], 2)} | "
            f"{fmt(r['full_usage'], 3, 100)} | {fmt(r['queue'], 0)} | "
            f"{fmt(r['ttft_ms'])} | {fmt(r['tpot_ms'])} | {r['spans']} |"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    records = load(args.paths)

    rows = []
    for record in records:
        for case in record["cases"]:
            rows.append(row(record, case))

    print("## Context curve (b32)\n")
    emit([r for r in rows if r["batch"] == 32 and r["label"] == "baseline"])
    print("\n## Batch controls\n")
    emit([r for r in rows if r["label"] == "baseline" and r["batch"] != 32])
    print("\n## All runs\n")
    emit(rows)

    base = {
        (r["ctx"], round(r["frac"], 3), r["batch"]): r
        for r in rows
        if r["label"] == "baseline"
    }
    variants = [r for r in rows if r["label"] != "baseline"]
    if variants:
        print("\n## Variant deltas\n")
        print("| run | b | ctx | GPU ms/step | vs baseline | delta% |")
        print("|---|---|---|---|---|---|")
        for r in variants:
            ref = base.get((r["ctx"], round(r["frac"], 3), r["batch"]))
            if ref and ref["gpu_ms"] and r["gpu_ms"]:
                delta = (r["gpu_ms"] / ref["gpu_ms"] - 1.0) * 100
                print(
                    f"| {r['label']} | {r['batch']} | {r['ctx']} | "
                    f"{fmt(r['gpu_ms'])} | {fmt(ref['gpu_ms'])} | {delta:+.1f} |"
                )
            else:
                print(
                    f"| {r['label']} | {r['batch']} | {r['ctx']} | "
                    f"{fmt(r['gpu_ms'])} | - | - |"
                )


if __name__ == "__main__":
    main()
