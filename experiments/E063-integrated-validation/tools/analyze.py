"""E063 report: batch distribution, phase budget, gaps, cache pressure, A/B.

    python analyze.py report evidence/h-shared-32k50.json
    python analyze.py compare evidence/h-base-32k50.json evidence/h-shared-32k50.json
"""

import argparse
import gzip
import json
import statistics

MICRO_EXTEND_TOKENS = 16


def load(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    with open(path) as stream:
        return json.load(stream)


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


def phases(spans):
    """Split forwards into prefill-only / mixed / decode-only, splitting micro-extends."""
    extend, micro, mixed, decode = [], [], [], []
    for span in spans:
        if span["decode_reqs"] == 0:
            per_req = span["prefill_tokens"] / max(span["prefill_reqs"], 1)
            if per_req > MICRO_EXTEND_TOKENS:
                extend.append(span)
            else:
                micro.append(span)
        elif span["prefill_reqs"] > 0:
            mixed.append(span)
        else:
            decode.append(span)
    return extend, micro, mixed, decode


def report(path):
    record = load(path)
    spans = record["spans"].get("raw")
    if spans is None:
        raise SystemExit(f"{path}: run with --keep-spans to analyze phases")
    extend, micro, mixed, decode = phases(spans)
    wall = record["wall_s"]
    gpu_total = sum(span["gpu_ms"] for span in spans)
    out = {
        "label": record["label"],
        "workload": record["workload"],
        "wall_s": wall,
        "forwards": len(spans),
        "gpu_ms_total": round(gpu_total, 1),
        "gpu_busy_pct_of_wall": round(100.0 * gpu_total / (wall * 1000.0), 2),
        "result": {
            key: record["result"].get(key)
            for key in ("output_tok_per_s", "generated_tokens", "requests",
                        "sessions", "truncated_sessions")
        },
        "phases": {},
        "batch": {},
        "metrics": record.get("metrics", {}),
    }
    if record["workload"] == "c8":
        summary = record.get("c8_summary") or {}
        out["result"].update({
            "c8_total_requests": summary.get("total_requests"),
            "c8_output_tok_s": summary.get("output_token_throughput"),
            "c8_average_ttft_ms": summary.get("average_ttft"),
            "c8_p99_ttft_ms": summary.get("p99_ttft"),
            "c8_average_latency_ms": summary.get("average_latency"),
            "c8_p99_latency_ms": summary.get("p99_latency"),
            "c8_cache_hit_rate": summary.get("cache_hit_rate"),
        })
        rows = record["result"].get("client_rows") or []
        ttft = [row.get("ttft") for row in rows if row.get("ttft") is not None]
        latency = [row.get("latency") for row in rows if row.get("latency") is not None]
        out["result"].update({
            "c8_requests": len(rows),
            "c8_ttft_ms": summarize(ttft),
            "c8_latency_ms": summarize(latency),
            "c8_output_tok": sum(row.get("output_len") or 0 for row in rows),
        })
    for name, group in (
        ("extend", extend),
        ("micro", micro),
        ("mixed", mixed),
        ("decode", decode),
    ):
        out["phases"][name] = {
            "forwards": len(group),
            "gpu_ms": round(sum(s["gpu_ms"] for s in group), 1),
            "gpu_share_pct": round(100.0 * sum(s["gpu_ms"] for s in group) / max(gpu_total, 1e-9), 2),
            "gpu_ms_per_forward": summarize([s["gpu_ms"] for s in group], 3),
            "prefill_reqs": summarize([s["prefill_reqs"] for s in group], 1),
            "prefill_tokens": summarize([s["prefill_tokens"] for s in group], 1),
            "decode_reqs": summarize([s["decode_reqs"] for s in group], 1),
        }
    decode_batches = [s["decode_reqs"] for s in decode if s["decode_reqs"] > 0]
    histogram = {}
    for value in decode_batches:
        bucket = value if value <= 32 else 32
        histogram[bucket] = histogram.get(bucket, 0) + 1
    out["batch"] = {
        "decode_only_forwards": len(decode_batches),
        "decode_reqs": summarize(decode_batches, 1),
        "decode_reqs_histogram": dict(sorted(histogram.items())),
        "mixed_decode_reqs": summarize([s["decode_reqs"] for s in mixed if s["decode_reqs"]], 1),
        "mixed_prefill_tokens_per_req": summarize(
            [
                s["prefill_tokens"] / max(s["prefill_reqs"], 1)
                for s in mixed
                if s["prefill_reqs"]
            ],
            1,
        ),
        "queue_depth": summarize([s["queued_prefill"] + s["queued_decode"] for s in spans], 1),
        "kv_tokens": summarize([s["decode_kv_tokens"] for s in decode if s["decode_kv_tokens"]], 1),
    }
    # scheduler gaps: forward GPU time not covering the wall clock
    out["gaps"] = {
        "gpu_ms_total": round(gpu_total, 1),
        "wall_ms": round(wall * 1000.0, 1),
        "not_gpu_ms": round(wall * 1000.0 - gpu_total, 1),
        "not_gpu_pct": round(100.0 * (wall * 1000.0 - gpu_total) / (wall * 1000.0), 2),
    }
    return out


def compare(path_a, path_b):
    a, b = report(path_a), report(path_b)
    out = {
        "a": a["label"],
        "b": b["label"],
        "a_wall_s": a["wall_s"],
        "b_wall_s": b["wall_s"],
        "throughput": {
            "a_tok_s": a["result"].get("output_tok_per_s"),
            "b_tok_s": b["result"].get("output_tok_per_s"),
            "speedup": round(
                (b["result"].get("output_tok_per_s") or 0)
                / max(a["result"].get("output_tok_per_s") or 1e-9, 1e-9), 3),
        },
        "phases": {
            name: {
                "a_gpu_ms": a["phases"][name]["gpu_ms"],
                "b_gpu_ms": b["phases"][name]["gpu_ms"],
                "delta_pct": round(
                    100.0 * (b["phases"][name]["gpu_ms"] - a["phases"][name]["gpu_ms"])
                    / max(a["phases"][name]["gpu_ms"], 1e-9), 2),
            }
            for name in a["phases"]
        },
        "batch": {"a": a["batch"], "b": b["batch"]},
        "gaps": {"a": a["gaps"], "b": b["gaps"]},
        "numerics": probe_compare(
            load(path_a)["result"].get("probe"), load(path_b)["result"].get("probe")
        ),
    }
    return out


def probe_compare(probe_a, probe_b):
    if not probe_a or not probe_b:
        return None
    rows_a = {(r["session"], r["turn"], r["segment"]): r for r in probe_a["fingerprint"]}
    rows_b = {(r["session"], r["turn"], r["segment"]): r for r in probe_b["fingerprint"]}
    flips = tokens = 0
    deltas = []
    for key in sorted(set(rows_a) & set(rows_b)):
        ids_a, ids_b = rows_a[key]["output_ids"], rows_b[key]["output_ids"]
        tokens += min(len(ids_a), len(ids_b))
        flips += sum(1 for x, y in zip(ids_a, ids_b) if x != y)
        lpa = rows_a[key].get("token_logprobs") or []
        lpb = rows_b[key].get("token_logprobs") or []
        deltas.extend(abs(x - y) for x, y in zip(lpa, lpb))
    return {
        "probes": len(set(rows_a) & set(rows_b)),
        "tokens": tokens,
        "greedy_flips": flips,
        "mean_abs_logprob_delta": round(statistics.fmean(deltas), 6) if deltas else None,
        "max_abs_logprob_delta": round(max(deltas), 6) if deltas else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["report", "compare"])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    if args.mode == "report":
        out = report(args.paths[0])
        print(json.dumps(out, indent=1) if args.json else text_report(out))
    else:
        out = compare(args.paths[0], args.paths[1])
        print(json.dumps(out, indent=1))
    if args.json:
        with open(args.json, "w") as stream:
            json.dump(out, stream, indent=1)


def text_report(out):
    lines = [
        f"{out['label']} ({out['workload']}) wall={out['wall_s']} s "
        f"forwards={out['forwards']} gpu_busy={out['gpu_busy_pct_of_wall']}%",
        f"  throughput={out['result'].get('output_tok_per_s')} tok/s "
        f"generated={out['result'].get('generated_tokens')} "
        f"requests={out['result'].get('requests')}",
    ]
    for name, phase in out["phases"].items():
        lines.append(
            f"  {name:7s} forwards={phase['forwards']:5d} gpu_ms={phase['gpu_ms']:9.1f} "
            f"share={phase['gpu_share_pct']:5.1f}% "
            f"ms/fwd={phase['gpu_ms_per_forward'].get('mean')} "
            f"prefill_tokens/req={_ratio(phase)} decode_reqs={phase['decode_reqs'].get('mean')}"
        )
    batch = out["batch"]
    lines.append(
        f"  decode batches={batch['decode_only_forwards']} "
        f"reqs mean={batch['decode_reqs'].get('mean')} p50={batch['decode_reqs'].get('p50')} "
        f"max={batch['decode_reqs'].get('max')} hist={batch['decode_reqs_histogram']}"
    )
    lines.append(f"  not-gpu={out['gaps']['not_gpu_ms']} ms ({out['gaps']['not_gpu_pct']}%)")
    return "\n".join(lines)


def _ratio(phase):
    tokens = phase["prefill_tokens"].get("mean")
    reqs = phase["prefill_reqs"].get("mean")
    if not tokens or not reqs:
        return None
    return round(tokens / reqs, 1)


if __name__ == "__main__":
    main()
