"""Build the E063 report tables from the evidence JSONs.

    python make_report.py --out md          # markdown into evidence/report.md
    python make_report.py --out json

Reads `evidence/*.json` written by `run.py` and prints the tables used by the
README: workload summary, phase budget, batch distribution, A/B of the shared
path, numerics and cache pressure. Numbers are derived, never transcribed.
"""

import argparse
import gzip
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence"))

MICRO_EXTEND_TOKENS = 16

# label -> evidence file (all produced by tools/run.py)
RUNS = [
    "h1p-base", "h1p-shared", "h1p-sort",
    "h4p-base", "h4p-shared", "h4p-sort",
    "h4p75-base", "h4p75-shared", "h4p75-sort",
    "c8-base", "c8-sort",
]
PAIRS = [
    ("32K 50% one prefix", "h1p-base", "h1p-shared", "h1p-sort"),
    ("32K 50% four prefixes", "h4p-base", "h4p-shared", "h4p-sort"),
    ("32K 75% four prefixes", "h4p75-base", "h4p75-shared", "h4p75-sort"),
    ("C-8 (40x20)", "c8-base", None, "c8-sort"),
]


def load(label):
    for suffix in (".json", ".json.gz"):
        path = os.path.join(EVIDENCE, f"{label}{suffix}")
        if not os.path.exists(path):
            continue
        if suffix.endswith(".gz"):
            with gzip.open(path, "rt") as stream:
                return json.load(stream)
        with open(path) as stream:
            return json.load(stream)
    return None


def summarize(values, digits=2):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), digits),
        "p50": round(statistics.median(values), digits),
        "p90": round(values[int(0.9 * (len(values) - 1))], digits),
        "p99": round(values[int(0.99 * (len(values) - 1))], digits),
        "max": round(values[-1], digits),
    }


def phases(record):
    spans = record["spans"].get("raw") or []
    buckets = {"extend": [], "micro": [], "mixed": [], "decode": []}
    for span in spans:
        if span["decode_reqs"] == 0:
            per_req = span["prefill_tokens"] / max(span["prefill_reqs"], 1)
            buckets["extend" if per_req > MICRO_EXTEND_TOKENS else "micro"].append(span)
        elif span["prefill_reqs"] > 0:
            buckets["mixed"].append(span)
        else:
            buckets["decode"].append(span)
    total = sum(span["gpu_ms"] for span in spans) or 1e-9
    out = {}
    for name, group in buckets.items():
        out[name] = {
            "forwards": len(group),
            "gpu_ms": round(sum(s["gpu_ms"] for s in group), 1),
            "share": round(100.0 * sum(s["gpu_ms"] for s in group) / total, 1),
            "ms_per_forward": summarize([s["gpu_ms"] for s in group], 2),
            "prefill_reqs": summarize([s["prefill_reqs"] for s in group], 1),
            "prefill_tokens_per_req": summarize(
                [
                    s["prefill_tokens"] / max(s["prefill_reqs"], 1)
                    for s in group
                    if s["prefill_reqs"]
                ],
                1,
            ),
            "decode_reqs": summarize([s["decode_reqs"] for s in group], 1),
        }
    return out, total


def batch_stats(record):
    spans = record["spans"].get("raw") or []
    decode = [s["decode_reqs"] for s in spans if s["decode_reqs"] > 0 and s["prefill_reqs"] == 0]
    histogram = {}
    for value in decode:
        histogram[min(value, 32)] = histogram.get(min(value, 32), 0) + 1
    return {
        "decode_batches": len(decode),
        "decode_reqs": summarize(decode, 1),
        "histogram": dict(sorted(histogram.items())),
        "queue": summarize(
            [s["queued_prefill"] + s["queued_decode"] for s in spans], 1
        ),
    }


def run_rows():
    rows = []
    for label in RUNS:
        record = load(label)
        if record is None:
            continue
        phase, total_gpu = phases(record)
        result = record["result"]
        metrics = record.get("metrics") or {}
        rows.append(
            {
                "label": label,
                "workload": record["workload"],
                "wall_s": record["wall_s"],
                "tier": record["tier"],
                "env": record["env"],
                "forwards": len(record["spans"].get("raw") or []),
                "gpu_ms_total": round(total_gpu, 1),
                "gpu_busy_pct": round(100.0 * total_gpu / (record["wall_s"] * 1000.0), 2),
                "phases": phase,
                "batch": batch_stats(record),
                "throughput": (
                    result.get("output_tok_per_s")
                    or (record.get("c8_summary") or {}).get("output_token_throughput")
                ),
                "generated": result.get("generated_tokens"),
                "requests": result.get("requests"),
                "client": result.get("client"),
                "c8": {
                    key: record.get("c8_summary", {}).get(source)
                    for key, source in (
                        ("requests", "total_requests"),
                        ("output_tok_s", "output_token_throughput"),
                        ("average_ttft_ms", "average_ttft"),
                        ("p99_ttft_ms", "p99_ttft"),
                        ("average_latency_ms", "average_latency"),
                        ("p99_latency_ms", "p99_latency"),
                        ("cache_hit_rate", "cache_hit_rate"),
                    )
                },
                "cache": {
                    key: metrics.get(key)
                    for key in (
                        "sglang:kv_used_tokens",
                        "sglang:full_token_usage",
                        "sglang:num_running_reqs",
                        "sglang:num_queue_reqs",
                        "sglang:cache_hit_rate",
                        "sglang:hicache_host_used_tokens",
                        "sglang:hicache_backup_tokens_total",
                        "sglang:hicache_dropped_tokens_total",
                        "sglang:prefetched_tokens_total",
                        "sglang:storage_prefetch_hit_tokens_total",
                        "sglang:storage_prefetch_unfulfilled_tokens_total",
                        "sglang:evicted_tokens_total",
                    )
                },
            }
        )
    return rows


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def build_markdown(rows):
    by_label = {row["label"]: row for row in rows}
    blocks = []

    blocks.append("### Workload and GPU occupancy\n")
    table = []
    for row in rows:
        table.append(
            [
                row["label"],
                row["workload"],
                f"{row['wall_s']:.1f}",
                f"{row['throughput']:.1f}" if row["throughput"] else "-",
                row["forwards"],
                f"{row['gpu_busy_pct']:.1f}%",
                f"{row['batch']['decode_reqs'].get('mean')}",
                f"{row['batch']['decode_reqs'].get('max')}",
            ]
        )
    blocks.append(
        md_table(
            ["run", "load", "wall s", "out tok/s", "forwards", "GPU busy", "decode bs mean", "decode bs max"],
            table,
        )
    )

    blocks.append("\n### Phase budget (GPU time per forward)\n")
    table = []
    for row in rows:
        for name in ("extend", "micro", "mixed", "decode"):
            phase = row["phases"][name]
            if not phase["forwards"]:
                continue
            table.append(
                [
                    row["label"],
                    name,
                    phase["forwards"],
                    f"{phase['gpu_ms'] / 1000.0:.1f}",
                    f"{phase['share']:.1f}%",
                    phase["ms_per_forward"].get("mean"),
                    phase["ms_per_forward"].get("p90"),
                    phase["prefill_tokens_per_req"].get("mean"),
                    phase["decode_reqs"].get("mean"),
                ]
            )
    blocks.append(
        md_table(
            ["run", "phase", "forwards", "GPU s", "share", "ms/fwd mean", "ms/fwd p90",
             "prefill tok/req", "decode reqs"],
            table,
        )
    )

    blocks.append("\n### Decode batch distribution\n")
    table = []
    for row in rows:
        batch = row["batch"]
        top = sorted(batch["histogram"].items(), key=lambda kv: -kv[1])[:5]
        table.append(
            [
                row["label"],
                batch["decode_batches"],
                batch["decode_reqs"].get("mean"),
                batch["decode_reqs"].get("p50"),
                batch["decode_reqs"].get("max"),
                " ".join(f"{k}:{v}" for k, v in top),
                batch["queue"].get("max"),
            ]
        )
    blocks.append(
        md_table(
            ["run", "decode fwds", "bs mean", "bs p50", "bs max", "top buckets", "queue max"],
            table,
        )
    )

    blocks.append("\n### Shared-prefix A/B\n")
    table = []
    for name, base_label, shared_label, sort_label in PAIRS:
        base = by_label.get(base_label)
        if base is None:
            continue
        base_decode = base["phases"]["decode"]["ms_per_forward"].get("mean")
        cells = [name, base_decode, f"{base['throughput']:.1f}"]
        for label in (shared_label, sort_label):
            candidate = by_label.get(label)
            if candidate is None:
                cells.extend(["-", "-", "-", "-"])
                continue
            decode = candidate["phases"]["decode"]["ms_per_forward"].get("mean")
            cells.extend(
                [
                    decode,
                    f"{100.0 * (decode - base_decode) / base_decode:+.1f}%",
                    f"{candidate['throughput']:.1f}",
                    f"{100.0 * (candidate['throughput'] - base['throughput']) / base['throughput']:+.1f}%",
                ]
            )
        table.append(cells)
    blocks.append(
        md_table(
            ["case", "base decode ms", "base tok/s",
             "shared ms", "delta", "tok/s", "delta", "packed ms", "delta", "tok/s", "delta"],
            table,
        )
    )

    blocks.append("\n### Cache pressure\n")
    table = []
    for row in rows:
        cache = row["cache"]
        kv = cache.get("sglang:kv_used_tokens") or {}
        full = cache.get("sglang:full_token_usage") or {}
        backups = cache.get("sglang:hicache_backup_tokens_total") or {}
        prefetch = cache.get("sglang:prefetched_tokens_total") or {}
        unfulfilled = cache.get("sglang:storage_prefetch_unfulfilled_tokens_total") or {}
        evicted = cache.get("sglang:evicted_tokens_total") or {}
        hit = cache.get("sglang:cache_hit_rate") or {}
        table.append(
            [
                row["label"],
                kv.get("max"),
                full.get("max"),
                round(hit.get("mean") or 0, 3),
                backups.get("delta"),
                prefetch.get("delta"),
                unfulfilled.get("delta"),
                evicted.get("delta"),
            ]
        )
    blocks.append(
        md_table(
            ["run", "kv_used max", "full usage max", "cache hit", "hicache backup tok",
             "prefetch tok", "prefetch unfulfilled", "evicted tok"],
            table,
        )
    )
    return "\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(EVIDENCE, "report.md"))
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    rows = run_rows()
    markdown = build_markdown(rows)
    with open(args.out, "w") as stream:
        stream.write(markdown)
    if args.json:
        with open(args.json, "w") as stream:
            json.dump(rows, stream, indent=1)
    print(markdown)


if __name__ == "__main__":
    main()
