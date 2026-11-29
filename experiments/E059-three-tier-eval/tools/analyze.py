"""Aggregate the three-tier runs into the report tables."""

import glob
import json
import os
import statistics

OUT = os.environ.get("E059_OUT", "/var/tmp")
TIERS = ["L1", "L2", "L3"]


def load_c8(tier):
    path = f"{OUT}/e059_c8_{tier}.jsonl"
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        return None
    s = rows[-1].get("summary") or rows[-1]
    return {
        "output_tps": s.get("output_token_throughput"),
        "input_tps": s.get("input_token_throughput"),
        "req_tps": s.get("throughput"),
        "ttft_mean": s.get("mean_ttft"),
        "ttft_p99": s.get("p99_ttft"),
        "tpot_mean": s.get("mean_tpot"),
        "tpot_p99": s.get("p99_tpot"),
        "hit_rate": s.get("cache_hit_rate"),
    }


def load_t010(tier):
    path = f"{OUT}/e059_t010_{tier}_summary.json"
    if not os.path.exists(path):
        return None
    s = json.load(open(path))
    rows = [json.loads(l) for l in open(f"{OUT}/e059_t010_{tier}.jsonl")]
    prompt = sum(r.get("prompt_tokens") or 0 for r in rows)
    cached = sum(r.get("cached") or 0 for r in rows)
    s["prompt_tokens_total"] = prompt
    s["cached_tokens_total"] = cached
    s["recomputed_tokens"] = prompt - cached
    s["prefill_share"] = round((prompt - cached) / prompt, 4) if prompt else None
    s["full_prefix_misses"] = sum(1 for r in rows if (r.get("cached") or 0) == 0)
    return s


def main():
    report = {}
    for tier in TIERS:
        report[tier] = {"c8": load_c8(tier), "t010": load_t010(tier)}
    json.dump(report, open(f"{OUT}/e059_report.json", "w"), indent=1)

    print(f"{'tier':>4} | {'C-8 out tok/s':>13} {'C-8 TTFT med':>12} {'hit':>6} | "
          f"{'T010 out tok/s':>14} {'T010 TTFT med':>13} {'recomp%':>8} {'L2 tok':>9} {'L3 tok':>9}")
    for tier in TIERS:
        c, t = report[tier]["c8"], report[tier]["t010"]
        c = c or {}
        t = t or {}
        c8_ttft = c.get("ttft_mean")
        ttft = (t.get("ttft_ms") or {}).get("median")
        tiers = t.get("cached_tier_tokens") or {}
        print(
            f"{tier:>4} | {c.get('output_tps') or 0:>13.2f} "
            f"{c8_ttft if c8_ttft is not None else 0:>12.1f} "
            f"{c.get('hit_rate') or 0:>6.3f} | "
            f"{t.get('output_tps') or 0:>14.2f} {ttft or 0:>13.1f} "
            f"{100 * (t.get('prefill_share') or 0):>7.2f}% "
            f"{tiers.get('host') or 0:>9} {tiers.get('storage') or 0:>9}"
        )
    for tier in TIERS:
        t = report[tier]["t010"]
        if not t:
            continue
        print(f"\n{tier} T010: requests={t['requests_done']} wall={t['wall_s']}s "
              f"req/s={t['request_tps']} errors={t['errors']}")
        print("  matched_source:", t.get("matched_source"))
        print("  restore_source:", t.get("restore_source"))
        print("  ttft:", t.get("ttft_ms"))
        print("  prompt_tokens:", t.get("prompt_tokens_total"),
              "cached:", t.get("cached_tokens_total"),
              "recomputed:", t.get("recomputed_tokens"),
              "full misses:", t.get("full_prefix_misses"))


main()
