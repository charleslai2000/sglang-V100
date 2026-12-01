"""E064 ledgers: compute / token / capacity / time for one loop variant.

    python ledgers.py evidence/A-32k50-L1.json [evidence/B-...json ...]
    python ledgers.py --compare evidence/B-32k50-L1.json evidence/C-32k50-L1.json

Token ledgers come from the client (each request reports its own prompt, cached
and completion tokens), GPU time from the server's ForwardPassMetrics spans, and
capacity from the /metrics envelope. Nothing is inferred from a cache hit rate.
"""

import argparse
import gzip
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence"))


def load(path):
    if not os.path.isabs(path):
        for suffix in ("", ".json", ".json.gz"):
            candidate = os.path.join(EVIDENCE, path + suffix)
            if os.path.exists(candidate):
                path = candidate
                break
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
    out = {"extend": [], "micro": [], "mixed": [], "decode": []}
    for span in spans:
        if span["decode_reqs"] == 0:
            per_req = span["prefill_tokens"] / max(span["prefill_reqs"], 1)
            out["extend" if per_req > 16 else "micro"].append(span)
        elif span["prefill_reqs"] > 0:
            out["mixed"].append(span)
        else:
            out["decode"].append(span)
    return out


def ledger(record):
    result = record["result"]
    all_spans = record["spans"].get("raw") or []
    phase_t = result.get("phase_t") or {}
    # Only the loop under test counts as the run: the warm-up phase is billed
    # separately as knowledge loading (it is a different workload).
    if phase_t.get("reason_start") is not None:
        spans = [
            span for span in all_spans
            if phase_t["reason_start"] <= span["t"] <= phase_t["reason_end"]
        ]
        warm_spans = [span for span in all_spans if span["t"] < phase_t["warm_end"]]
        wall = result.get("reason_wall_s") or (record.get("wall_s") or result["wall_s"])
    else:
        spans, warm_spans = all_spans, []
        wall = record.get("wall_s") or result["wall_s"]
    buckets = phases(spans)
    gpu_total = sum(span["gpu_ms"] for span in spans)
    reason = result.get("reason_requests", 0)
    generated = result.get("reason_generated_tokens", 0)
    prompt = result.get("reason_prompt_tokens", 0)
    cached = result.get("reason_cached_tokens", 0)
    metrics = record.get("metrics") or {}
    kv = metrics.get("sglang:kv_used_tokens") or {}
    hit = metrics.get("sglang:cache_hit_rate") or {}

    def phase_ms(name):
        return round(sum(s["gpu_ms"] for s in buckets[name]), 1)

    # A session's first reasoning call re-sends the warmed history; every later
    # call is a continuation whose "new" input is the previous output. Whatever
    # of that tail is not cached is recomputation, and it is reported as its own
    # ledger instead of being folded into "prefill".
    detail = result.get("reason_requests_detail") or []
    first_calls = [item for item in detail if (item.get("segment") or 0) == 0]
    continuations = [item for item in detail if (item.get("segment") or 0) > 0]
    def new_prefill(items):
        return sum(
            (item.get("prompt_tokens") or 0) - (item.get("cached_tokens") or 0)
            for item in items
        )
    out = {
        "label": record["label"],
        "variant": record["variant"],
        "tier": record["tier"],
        "wall_s": wall,
        "reason": {
            "requests": reason,
            "generated_tokens": generated,
            "tok_per_s": result.get("reason_tok_per_s"),
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "new_prefill_tokens": prompt - cached,
            "new_prefill_pct_of_reason": round(100.0 * (prompt - cached) / max(generated, 1), 2),
            "cached_fraction": round(cached / max(prompt, 1), 4),
            "wall_ms": result.get("reason_wall_ms"),
        },
        "warm": {
            "requests": result.get("warm_requests"),
            "wall_ms": result.get("warm_wall_ms"),
            "gpu_ms": round(sum(span["gpu_ms"] for span in warm_spans), 1),
            "forwards": len(warm_spans),
            "new_prefill_tokens": sum(
                (item.get("prompt_tokens") or 0) - (item.get("cached_tokens") or 0)
                for item in result.get("warm_requests_detail") or []
            ),
        },
        "continuation": {
            "turns": len(continuations),
            "new_prefill_per_turn": summarize(
                [
                    (item.get("prompt_tokens") or 0) - (item.get("cached_tokens") or 0)
                    for item in continuations
                ],
                1,
            ),
            # A turn that inherited the whole previous context recomputes only the
            # single token whose logits it needs.
            "full_inherit_turns": sum(
                1
                for item in continuations
                if (item.get("cached_tokens") or 0) >= (item.get("prompt_tokens") or 1) - 1
            ),
            "sent_tokens_per_turn": summarize(
                [item.get("sent_tokens") or 0 for item in continuations], 1
            ),
        },
        "history_tail": {
            "continuations": len(continuations),
            "first_calls": len(first_calls),
            "first_call_new_prefill": new_prefill(first_calls),
            "continuation_new_prefill": new_prefill(continuations),
            "recompute_pct_of_reason": round(
                100.0 * new_prefill(continuations) / max(generated, 1), 2
            ),
        },
        "gpu": {
            "total_ms": round(gpu_total, 1),
            "duty_cycle_pct": round(100.0 * gpu_total / (wall * 1000.0), 2),
            "extend_ms": phase_ms("extend"),
            "micro_ms": phase_ms("micro"),
            "mixed_ms": phase_ms("mixed"),
            "decode_ms": phase_ms("decode"),
            "decode_forwards": len(buckets["decode"]),
            "decode_ms_per_forward": summarize(
                [s["gpu_ms"] for s in buckets["decode"]], 2
            ),
            "decode_batch": summarize(
                [s["decode_reqs"] for s in buckets["decode"] if s["decode_reqs"]], 1
            ),
            "extend_forwards": len(buckets["extend"]),
            "extend_tokens": sum(s["prefill_tokens"] for s in buckets["extend"]),
            "idle_ms": round(wall * 1000.0 - gpu_total, 1),
            "idle_pct": round(100.0 * (wall * 1000.0 - gpu_total) / (wall * 1000.0), 2),
        },
        "capacity": {
            "kv_used_max": kv.get("max"),
            "cache_hit_mean": hit.get("mean"),
            "evicted_tokens": (metrics.get("sglang:evicted_tokens_total") or {}).get("delta"),
            "host_used_max": (metrics.get("sglang:hicache_host_used_tokens") or {}).get("max"),
            "backup_tokens": (metrics.get("sglang:hicache_backup_tokens_total") or {}).get("delta"),
            "prefetch_hit_tokens": (
                metrics.get("sglang:storage_prefetch_hit_tokens_total") or {}
            ).get("delta"),
            "prefetch_unfulfilled": (
                metrics.get("sglang:storage_prefetch_unfulfilled_tokens_total") or {}
            ).get("delta"),
            "sessions_held_tokens": (
                metrics.get("sglang:streaming_session_held_tokens") or {}
            ).get("max"),
        },
        "errors": len(result.get("errors") or []),
    }
    if result.get("probe"):
        probe = result["probe"]
        out["probe"] = {
            "requests": probe["requests"],
            "tokens": probe["probe_tokens"],
            "wall_ms": probe["wall_ms"],
            "errors": len(probe.get("errors") or []),
        }
    if "stream_sent_new_tokens" in result:
        out["stream"] = {
            "sent_new_tokens": result["stream_sent_new_tokens"],
            "appended_by_server": max(prompt - result["stream_sent_new_tokens"], 0),
        }
    return out


def compare_streams(path_a, path_b):
    """Token/logprob agreement between two variants on identical sessions."""
    a, b = load(path_a), load(path_b)
    streams_a = {row["session"]: row for row in a["result"]["streams"]}
    streams_b = {row["session"]: row for row in b["result"]["streams"]}
    flips = tokens = 0
    deltas = []
    logprob_rows = {}
    for name, data in (("a", a), ("b", b)):
        logprob_rows[name] = {
            (item["session"], item.get("segment", 0)): item.get("token_logprobs") or []
            for item in data["result"]["reason_requests_detail"] or []
        } if data["result"].get("reason_requests_detail") else {}
    for key in sorted(set(streams_a) & set(streams_b)):
        ids_a, ids_b = streams_a[key]["output_ids"], streams_b[key]["output_ids"]
        tokens += min(len(ids_a), len(ids_b))
        flips += sum(1 for x, y in zip(ids_a, ids_b) if x != y)
    if logprob_rows["a"] and logprob_rows["b"]:
        for key in sorted(set(logprob_rows["a"]) & set(logprob_rows["b"])):
            deltas.extend(
                abs(x - y)
                for x, y in zip(logprob_rows["a"][key], logprob_rows["b"][key])
            )
    return {
        "a": a["label"],
        "b": b["label"],
        "sessions": len(set(streams_a) & set(streams_b)),
        "tokens": tokens,
        "greedy_flips": flips,
        "mean_abs_logprob_delta": round(statistics.fmean(deltas), 6) if deltas else None,
        "max_abs_logprob_delta": round(max(deltas), 6) if deltas else None,
    }


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    label TEXT PRIMARY KEY, variant TEXT, tier TEXT, wall_s REAL,
    reason_tokens INTEGER, reason_tok_per_s REAL, errors INTEGER
);
CREATE TABLE IF NOT EXISTS token_ledger (
    label TEXT, ledger TEXT, tokens INTEGER, pct_of_reason REAL
);
CREATE TABLE IF NOT EXISTS compute_ledger (
    label TEXT, phase TEXT, forwards INTEGER, gpu_ms REAL, tokens INTEGER
);
CREATE TABLE IF NOT EXISTS time_ledger (
    label TEXT, component TEXT, ms REAL, pct_of_wall REAL
);
CREATE TABLE IF NOT EXISTS capacity_ledger (
    label TEXT, metric TEXT, value REAL
);
"""


def write_sqlite(rows, path):
    """One database with the four ledgers, so runs can be joined and queried."""
    import sqlite3

    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    con.executescript(LEDGER_SCHEMA)
    for row in rows:
        wall_ms = row["wall_s"] * 1000.0
        con.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
            (row["label"], row["variant"], row["tier"], row["wall_s"],
             row["reason"]["generated_tokens"], row["reason"]["tok_per_s"],
             row["errors"]),
        )
        generated = max(row["reason"]["generated_tokens"], 1)
        tokens = [
            ("reason_output", row["reason"]["generated_tokens"]),
            ("new_prefill_total", row["reason"]["new_prefill_tokens"]),
            ("new_prefill_first_call", row["history_tail"]["first_call_new_prefill"]),
            ("history_tail_recompute", row["history_tail"]["continuation_new_prefill"]),
            ("warm_new_prefill", row["warm"]["new_prefill_tokens"]),
            ("probe", (row.get("probe") or {}).get("tokens", 0)),
        ]
        for ledger_name, value in tokens:
            con.execute(
                "INSERT INTO token_ledger VALUES (?,?,?,?)",
                (row["label"], ledger_name, value, round(100.0 * value / generated, 2)),
            )
        gpu = row["gpu"]
        compute = [
            ("extend", gpu["extend_forwards"], gpu["extend_ms"], gpu["extend_tokens"]),
            ("micro", 0, gpu["micro_ms"], 0),
            ("mixed", 0, gpu["mixed_ms"], 0),
            ("decode", gpu["decode_forwards"], gpu["decode_ms"], 0),
        ]
        for phase_name, forwards, gpu_ms, phase_tokens in compute:
            con.execute(
                "INSERT INTO compute_ledger VALUES (?,?,?,?,?)",
                (row["label"], phase_name, forwards, gpu_ms, phase_tokens),
            )
        components = [
            ("extend", gpu["extend_ms"]),
            ("decode", gpu["decode_ms"]),
            ("micro", gpu["micro_ms"]),
            ("mixed", gpu["mixed_ms"]),
            ("gpu_idle", gpu["idle_ms"]),
        ]
        for component, ms in components:
            con.execute(
                "INSERT INTO time_ledger VALUES (?,?,?,?)",
                (row["label"], component, ms, round(100.0 * ms / wall_ms, 2)),
            )
        for key, value in row["capacity"].items():
            if isinstance(value, (int, float)):
                con.execute(
                    "INSERT INTO capacity_ledger VALUES (?,?,?)",
                    (row["label"], key, float(value)),
                )
    con.commit()
    con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--compare", nargs=2, default=None)
    parser.add_argument("--sqlite", default="")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare_streams(*args.compare), indent=1))
        return
    rows = [ledger(load(path)) for path in args.paths]
    table = []
    for row in rows:
        gpu = row["gpu"]
        table.append(
            [
                row["label"],
                row["variant"],
                row["tier"],
                row["wall_s"],
                row["reason"]["tok_per_s"],
                row["reason"]["generated_tokens"],
                row["reason"]["new_prefill_tokens"],
                row["reason"]["new_prefill_pct_of_reason"],
                (row.get("probe") or {}).get("tokens", "-"),
                gpu["decode_ms"],
                gpu["extend_ms"],
                gpu["duty_cycle_pct"],
                gpu["idle_pct"],
                row["errors"],
            ]
        )
    print(
        md_table(
            ["run", "variant", "tier", "wall s", "reason tok/s", "reason tokens",
             "new prefill", "prefill/reason %", "probe tokens", "decode ms",
             "extend ms", "duty %", "idle %", "errors"],
            table,
        )
    )
    if args.json:
        with open(args.json, "w") as stream:
            json.dump(rows, stream, indent=1)
    if args.sqlite:
        write_sqlite(rows, args.sqlite)
        print(f"\nwrote {args.sqlite}")


if __name__ == "__main__":
    main()
