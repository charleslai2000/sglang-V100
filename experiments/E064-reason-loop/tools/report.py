"""E064 report: the four loop variants from the committed evidence.

    python report.py                     # every evidence/E06x json under evidence/
    python report.py A-32K50-L1 B-32K50-L1 C-32K50-L1 D-32K50-L1

Writes evidence/report.md (tables + measured statements) and evidence/report.json
(the same numbers, machine readable). Nothing here infers a number that was not
measured: every token count comes from a request record, every millisecond from a
ForwardPassMetrics span or a client wall clock.
"""

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ledgers import compare_streams, ledger, load, md_table  # noqa: E402

EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence"))


def compute(record):
    return ledger(record)


def pct(part, whole):
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def variant_table(rows):
    table = []
    for row in rows:
        gpu = row["gpu"]
        cont = row["continuation"]
        table.append(
            [
                row["label"],
                row["variant"],
                row["wall_s"],
                row["reason"]["tok_per_s"],
                row["reason"]["generated_tokens"],
                row["reason"]["new_prefill_tokens"],
                row["history_tail"]["continuation_new_prefill"],
                cont["new_prefill_per_turn"]["mean"] if cont["turns"] else "-",
                f'{cont["full_inherit_turns"]}/{cont["turns"]}' if cont["turns"] else "-",
                gpu["decode_ms"],
                gpu["extend_ms"],
                f'{gpu["duty_cycle_pct"]}%',
                row["errors"],
            ]
        )
    return md_table(
        ["run", "var", "wall s", "reason tok/s", "reason tok", "new prefill tok",
         "tail recompute tok", "recompute/turn", "full-inherit turns",
         "decode ms", "extend ms", "GPU duty", "errors"],
        table,
    )


def phase_table(rows):
    table = []
    for row in rows:
        gpu = row["gpu"]
        total = gpu["decode_ms"] + gpu["extend_ms"] + gpu["micro_ms"] + gpu["mixed_ms"]
        table.append(
            [
                row["label"],
                f'{gpu["extend_ms"]} ({pct(gpu["extend_ms"], total)})',
                f'{gpu["micro_ms"]} ({pct(gpu["micro_ms"], total)})',
                f'{gpu["mixed_ms"]} ({pct(gpu["mixed_ms"], total)})',
                f'{gpu["decode_ms"]} ({pct(gpu["decode_ms"], total)})',
                gpu["decode_forwards"],
                gpu["decode_ms_per_forward"]["mean"] if gpu["decode_forwards"] else "-",
                gpu["decode_batch"]["mean"] if gpu["decode_forwards"] else "-",
                gpu["extend_forwards"],
                gpu["extend_tokens"],
                f'{gpu["extend_ms"] / max(gpu["extend_forwards"], 1):.1f}'
                if gpu["extend_forwards"] else "-",
                f'{gpu["idle_ms"]} ({gpu["idle_pct"]}%)',
            ]
        )
    return md_table(
        ["run", "extend ms", "micro ms", "mixed ms", "decode ms", "decode fwd",
         "ms/decode fwd", "decode bs", "extend fwd", "extend tok", "ms/extend fwd",
         "GPU idle"],
        table,
    )


def warm_table(rows):
    table = []
    for row in rows:
        warm = row["warm"]
        wall = warm["wall_ms"] or {}
        table.append(
            [
                row["label"],
                warm["requests"],
                wall.get("mean", "-"),
                wall.get("max", "-"),
                warm["new_prefill_tokens"],
            ]
        )
    return md_table(
        ["run", "warm reqs", "warm mean ms", "warm max ms", "warm new prefill tok"],
        table,
    )


def probe_table(rows):
    table = []
    for row in rows:
        probe = row.get("probe")
        if not probe:
            continue
        wall = probe["wall_ms"] or {}
        table.append(
            [
                row["label"],
                probe["requests"],
                probe["tokens"],
                wall.get("mean", "-"),
                wall.get("p90", "-"),
                probe["errors"],
            ]
        )
    if not table:
        return "_(no probe runs in this set)_"
    return md_table(
        ["run", "probe reqs", "probe tok", "probe mean ms", "probe p90 ms", "errors"],
        table,
    )


def capacity_table(rows):
    table = []
    for row in rows:
        cap = row["capacity"]
        table.append(
            [
                row["label"],
                cap["kv_used_max"],
                cap["cache_hit_mean"],
                cap["evicted_tokens"],
                cap["host_used_max"],
                cap["backup_tokens"],
                cap["prefetch_hit_tokens"],
                cap["prefetch_unfulfilled"],
                cap["sessions_held_tokens"],
            ]
        )
    return md_table(
        ["run", "KV used max", "cache hit", "evicted tok", "host used max",
         "backup tok", "prefetch hit tok", "prefetch unfulfilled", "session held tok"],
        table,
    )


def pick(rows, variant, shape, exact=True):
    """Prefer the run whose label is `<variant>-<shape>-<tier>` (no sweep suffix)."""
    for row in rows:
        if row["variant"] != variant or shape not in row["label"]:
            continue
        tail = row["label"].split(f"{variant}-", 1)[1]
        if not exact or not tail.startswith(shape) or "-seg" not in tail:
            return row
    for row in rows:
        if row["variant"] == variant and shape in row["label"]:
            return row
    return None


def path_of(paths, label_prefix):
    for path in paths:
        name = os.path.basename(path)
        for suffix in (".json.gz", ".json"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        if name == label_prefix:
            return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", nargs="*")
    parser.add_argument("--tier", default="")
    parser.add_argument("--out", default=os.path.join(EVIDENCE, "report"))
    args = parser.parse_args()

    if args.labels:
        paths = [
            path if os.path.isabs(path) or os.path.exists(path)
            else os.path.join(EVIDENCE, label + ".json")
            for label, path in zip(args.labels, args.labels)
        ]
    else:
        paths = sorted(glob.glob(os.path.join(EVIDENCE, "*.json")))
        paths += sorted(glob.glob(os.path.join(EVIDENCE, "*.json.gz")))
        paths = [
            path for path in paths
            if not os.path.basename(path).startswith(
                ("report", "sharing", "verify", "sh", "trace", "ledgers")
            )
        ]
    if args.tier:
        paths = [path for path in paths if f"-{args.tier}." in path]

    records = [load(path) for path in paths]
    rows = [compute(record) for record in records]
    rows.sort(key=lambda row: (row["label"].split("-", 1)[1], row["variant"]))

    tier = args.tier or (rows[0]["tier"] if rows else "L1")
    sections = ["# E064 four loop variants\n",
                "Warmed history, 32 concurrent sessions, FP16 LFM3 on one V100, "
                "compute stack unchanged from E057-E063.\n"]
    sections.append("## Throughput and token ledgers\n")
    sections.append(variant_table(rows))
    sections.append("\n## GPU phase budget\n")
    sections.append(phase_table(rows))
    sections.append("\n## Normal knowledge loading (warm-up)\n")
    sections.append(warm_table(rows))
    sections.append("\n## Score-only probe (variant D)\n")
    sections.append(probe_table(rows))
    sections.append("\n## Capacity\n")
    sections.append(capacity_table(rows))

    findings = []
    for shape in ("32K50", "16K50", "32K75", "16K75"):
        a = pick(rows, "A", shape)
        b = pick(rows, "B", shape)
        c = pick(rows, "C", shape)
        d = pick(rows, "D", shape)
        if not (a and b and c):
            continue
        findings.append(
            f"### {shape}\n"
            f"- Continuous decode (A): {a['reason']['tok_per_s']} tok/s, "
            f"{a['reason']['generated_tokens']} reason tokens in {a['wall_s']} s; "
            f"tail recompute {a['history_tail']['continuation_new_prefill']} tokens.\n"
            f"- Re-submit per segment (B): {b['reason']['tok_per_s']} tok/s "
            f"({pct(b['reason']['tok_per_s'], a['reason']['tok_per_s'])} of A); "
            f"{b['reason']['new_prefill_tokens']} new-prefill tokens, of which "
            f"{b['history_tail']['continuation_new_prefill']} are history tail "
            f"recomputed on continuation ({b['history_tail']['recompute_pct_of_reason']}% "
            f"of the reason output).\n"
            f"- Streaming session (C): {c['reason']['tok_per_s']} tok/s "
            f"({pct(c['reason']['tok_per_s'], a['reason']['tok_per_s'])} of A); "
            f"sent {c.get('stream', {}).get('sent_new_tokens', 0)} new tokens, "
            f"tail recompute {c['history_tail']['continuation_new_prefill']} tokens, "
            f"{c['continuation']['full_inherit_turns']}/{c['continuation']['turns']} "
            f"continuations inherited the full context.\n"
            + (
                f"- Probe (D): {d['probe']['requests']} score requests, "
                f"{d['probe']['wall_ms']['mean']} ms each, "
                f"{d['reason']['tok_per_s']} tok/s reason throughput.\n"
                if d and d.get("probe") else ""
            )
        )
    if findings:
        sections.append("\n## Variant comparison\n")
        sections.append("\n".join(findings))

    # Per-turn overhead: the same loop with longer segments has fewer turns, so
    # the two C runs (and the two B runs) differ only in how often the loop
    # re-enters the server. That difference is the cost of a turn.
    derived = []
    for variant in ("B", "C"):
        short = pick(rows, variant, "32K50")
        long_ = next(
            (row for row in rows
             if row["variant"] == variant and "32K50" in row["label"]
             and "-seg" in row["label"]), None)
        if not (short and long_):
            continue
        turns_short = short["continuation"]["turns"]
        turns_long = long_["continuation"]["turns"]
        if turns_long == turns_short:
            continue
        per_turn = (short["wall_s"] - long_["wall_s"]) / (
            turns_short - turns_long
        )
        derived.append(
            f"- {variant}: {turns_short} turns at {short['wall_s']} s "
            f"({short['reason']['tok_per_s']} tok/s) vs {turns_long} turns at "
            f"{long_['wall_s']} s ({long_['reason']['tok_per_s']} tok/s); "
            f"**{1000 * per_turn:.0f} ms per extra turn**, "
            f"{short['history_tail']['continuation_new_prefill'] / max(turns_short, 1):.1f} "
            f"duplicate tokens per turn."
        )
    if derived:
        sections.append("\n## Turn cost and segment length\n")
        sections.append("\n".join(derived))

    # Continuation correctness: B (re-submit) and C (session borrow) must agree.
    correctness = []
    for shape in ("32K50", "16K50", "32K75", "16K75"):
        b = pick(rows, "B", shape)
        c = pick(rows, "C", shape)
        if not (b and c):
            continue
        path_b = path_of(paths, f"B-{shape}-{tier}") or next(
            (p for p in paths if os.path.basename(p).startswith("B-")
             and shape in p and "-seg" not in p), None)
        path_c = path_of(paths, f"C-{shape}-{tier}") or next(
            (p for p in paths if os.path.basename(p).startswith("C-")
             and shape in p and "-seg" not in p), None)
        if not (path_b and path_c):
            continue
        correctness.append(compare_streams(path_b, path_c))
    if correctness:
        sections.append("\n## Continuation correctness (B vs C)\n")
        sections.append(
            md_table(
                ["a", "b", "sessions", "tokens", "greedy flips",
                 "mean |dlogprob|", "max |dlogprob|"],
                [
                    [row["a"], row["b"], row["sessions"], row["tokens"],
                     row["greedy_flips"], row["mean_abs_logprob_delta"],
                     row["max_abs_logprob_delta"]]
                    for row in correctness
                ],
            )
        )

    with open(args.out + ".json", "w") as stream:
        json.dump({"rows": rows, "correctness": correctness}, stream, indent=1)
    with open(args.out + ".md", "w") as stream:
        stream.write("\n".join(sections) + "\n")
    print("\n".join(sections))


if __name__ == "__main__":
    main()
