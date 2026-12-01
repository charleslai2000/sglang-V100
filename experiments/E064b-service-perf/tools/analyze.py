"""E064-B: tables for the three service workloads and the A/B comparison.

    python analyze.py                       # every evidence/*.json
    python analyze.py --trace evidence/trace-rotate-32K50.json.gz

Workload tables come from the run evidence: the token ledger (context, cache
hit, real new input, history recompute, output), the ForwardPassMetrics budget
(extend / micro-extend / decode per forward) and the /metrics occupancy.
`--trace` additionally prints the per-component kernel budget of one Kineto
window: FULL attention, the rest of attention, GEMM, LM head, norm, conv,
elementwise, plus GPU idle and host dispatch inside the forward windows.
"""

import argparse
import glob
import gzip
import json
import os
import sqlite3
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence"))
sys.path.insert(0, os.path.join(HERE, "../../E064-reason-loop/tools"))

import trace_sqlite  # noqa: E402

WORKLOADS = ("decode", "warm", "rotate")


def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def run_rows(records):
    rows = []
    for record in records:
        args = record["args"]
        ctx = record["context"]
        for name in WORKLOADS:
            case = record["cases"].get(name)
            if not case:
                continue
            ledger = case["ledger"]
            budget = case["budget"]
            physical = case["physical"]
            # History the server had to recompute because the cache missed it.
            # A pure decode row still prefills its one fresh token; a streaming
            # turn prefills exactly what the client sent.
            expected = (
                ledger["requests"]
                if name == "decode"
                else ledger["sent_user_tokens"]
            )
            recompute = max(ledger["new_prefill_tokens"] - expected, 0)
            rows.append(
                {
                    "label": record["label"],
                    "workload": name,
                    "ctx": args["ctx"],
                    "shared_frac": args["shared_frac"],
                    "batch": args["batch"],
                    "actual_context": ledger["context_tokens"]["mean"],
                    "cached_frac": ledger["cached_fraction"],
                    "sent": ledger["sent_user_tokens"],
                    "new_prefill": ledger["new_prefill_tokens"],
                    "recompute": recompute,
                    "generated": ledger["generated_tokens"],
                    "wall_s": case["wall_s"],
                    "tok_per_s": case["tokens_per_s"],
                    "kv_used": physical["kv_used_max"],
                    "kv_over_nominal": physical["kv_over_nominal"],
                    "sharing": physical["sharing_ratio"],
                    "extend_ms": budget["extend_ms"],
                    "extend_fwd": budget["extend_forwards"],
                    "extend_ms_fwd": budget["extend_ms_per_forward"].get("mean", "-"),
                    "micro_ms": budget["micro_ms"],
                    "micro_fwd": budget["micro_forwards"],
                    "micro_ms_fwd": budget["micro_ms_per_forward"].get("mean", "-"),
                    "micro_batch": budget["micro_batch"].get("mean", "-"),
                    "decode_ms": budget["decode_ms"],
                    "decode_fwd": budget["decode_forwards"],
                    "decode_ms_fwd": budget["decode_ms_per_forward"].get("mean", "-"),
                    "duty": budget["duty_pct"],
                }
            )
    return rows


def workload_table(rows):
    table = []
    for row in rows:
        table.append(
            [
                row["label"], row["workload"],
                f'{row["ctx"] // 1024}K/{int(row["shared_frac"] * 100)}%',
                row["actual_context"], row["batch"], row["cached_frac"],
                row["sent"], row["new_prefill"], row["recompute"],
                row["generated"], row["wall_s"], row["tok_per_s"],
                row["extend_ms"], row["micro_ms"], row["decode_ms"],
                f'{row["duty"]}%',
            ]
        )
    return md(
        ["run", "workload", "shape", "context", "bs", "cached", "sent",
         "new prefill", "recompute", "out tok", "wall s", "tok/s",
         "extend ms", "micro ms", "decode ms", "duty"],
        table,
    )


def per_forward_table(rows):
    table = []
    for row in rows:
        table.append(
            [
                row["label"], row["workload"],
                row["extend_fwd"],
                row["extend_ms_fwd"] if row["extend_fwd"] else "-",
                f'{row["micro_fwd"]} x{row["micro_batch"] or "-"}',
                row["micro_ms_fwd"] if row["micro_fwd"] else "-",
                row["decode_fwd"],
                row["decode_ms_fwd"] if row["decode_fwd"] else "-",
            ]
        )
    return md(
        ["run", "workload", "extend fwd", "extend ms/fwd",
         "micro fwd (batch)", "micro ms/fwd", "decode fwd", "decode ms/fwd"],
        table,
    )


def physical_table(rows):
    table = []
    for row in rows:
        table.append(
            [row["label"], row["workload"], row["kv_used"],
             row["kv_over_nominal"], row["sharing"]]
        )
    return md(
        ["run", "workload", "KV used max", "KV / nominal", "sharing ratio"], table
    )


def ab_table(rows):
    """Legacy ctx builder vs the gathered one, matched by shape and workload."""
    legacy = {}
    opt = {}
    for row in rows:
        key = (row["ctx"], row["shared_frac"], row["workload"])
        if row["label"].startswith("legacy-"):
            legacy[key] = row
        elif row["label"].startswith("opt-"):
            opt[key] = row
    table = []
    for key in sorted(set(legacy) & set(opt)):
        a, b = legacy[key], opt[key]
        delta = 100.0 * (b["tok_per_s"] - a["tok_per_s"]) / max(a["tok_per_s"], 1e-9)
        micro = (
            f'{a["micro_ms"]} -> {b["micro_ms"]}'
            if a["micro_fwd"] else "-"
        )
        table.append(
            [
                f'{key[0] // 1024}K/{int(key[1] * 100)}%', key[2],
                a["tok_per_s"], b["tok_per_s"], f"{delta:+.1f}%",
                a["wall_s"], b["wall_s"], micro,
            ]
        )
    return md(
        ["shape", "workload", "legacy tok/s", "gathered tok/s", "delta",
         "legacy wall", "gathered wall", "micro ms"],
        table,
    )


# ---- Kernel budget from one Kineto window ------------------------------
# The same kernel name means different work in different phases: `main_kernel`
# is the TileLang prefill kernel inside an EXTEND window and the TileLang grouped
# decode kernel inside a DECODE window, so every kernel is attributed through the
# window that contains it.
DECODE_OWNERS = {
    "main_kernel": "attn.suffix",
    "shared_prefix_kernel": "attn.shared",
    "_fwd_grouped_kernel_stage1": "attn.swa",
    "_fwd_grouped_kernel_stage2": "attn.swa",
}
EXTEND_OWNERS = {
    "main_kernel": "attn.prefill",
    "shared_prefix_kernel": "attn.shared",
    "_fwd_kernel": "attn.prefill_triton",
    "_fwd_grouped_kernel_stage1": "attn.prefill_triton",
}


def _generic_owner(name):
    low = name.lower()
    if "cutlass" in low or "volta_fp16" in low or "gemm" in low:
        return "gemm"
    if "rmsnorm" in low or "layer_norm" in low or "norm" in low:
        return "norm"
    if "conv" in low:
        return "conv"
    if "elementwise" in low or "act_and_mul" in low or "catarray" in low or "copy" in low:
        return "elementwise"
    return "other"


def _owner(name, phase):
    table = DECODE_OWNERS if phase == "DECODE" else EXTEND_OWNERS
    if name in table:
        return table[name]
    return _generic_owner(name)


def _phase(window_name):
    if "DECODE" in window_name:
        return "DECODE"
    if "EXTEND" in window_name or "PREFILL" in window_name:
        return "EXTEND"
    return "OTHER"


def kernel_budget(trace_path, db_path=None):
    """Per-component GPU time, attributed inside the step windows."""
    db_path = db_path or "/var/tmp/e064b_trace.db"
    con, total, _ = trace_sqlite.build_db(trace_path, db_path)
    windows = con.execute(
        "SELECT name, ts, dur FROM events WHERE kind = 'gpu_user_annotation' "
        "AND name LIKE 'step[%' ORDER BY ts"
    ).fetchall()
    starts = [ts for _, ts, _ in windows]
    events = con.execute(
        "SELECT name, ts, dur FROM events WHERE is_cuda = 1 ORDER BY ts"
    ).fetchall()
    owners = {}
    per_window = {index: {} for index in range(len(windows))}
    cursor = 0
    import bisect

    for name, ts, dur in events:
        while cursor + 1 < len(windows) and ts >= windows[cursor + 1][1]:
            cursor += 1
        if not windows:
            continue
        index = cursor
        if ts < windows[0][1] or ts >= windows[index][1] + windows[index][2]:
            phase = "OTHER"
        else:
            phase = _phase(windows[index][0])
        owner = _owner(name, phase)
        entry = owners.setdefault(owner, {"kernels": 0, "ms": 0.0})
        entry["kernels"] += 1
        entry["ms"] += dur / 1000.0
        if phase != "OTHER":
            bucket = per_window[index]
            bucket[owner] = bucket.get(owner, 0.0) + dur / 1000.0

    report = []
    for index, (name, ts, dur) in enumerate(windows):
        kernel_ms = sum(per_window[index].values())
        host_ms = con.execute(
            "SELECT COALESCE(SUM(dur), 0) FROM events WHERE kind = 'user_annotation' "
            "AND name = ? AND ts BETWEEN ? AND ?",
            (name, ts, ts + dur),
        ).fetchone()[0]
        top = sorted(per_window[index].items(), key=lambda kv: -kv[1])[:4]
        report.append(
            {
                "name": name,
                "phase": _phase(name),
                "window_ms": round(dur / 1000.0, 2),
                "kernel_ms": round(kernel_ms, 2),
                "busy_pct": round(1000.0 * kernel_ms / max(dur, 1e-9), 1),
                "host_ms": round(host_ms / 1000.0, 2),
                "top": [(owner, round(ms, 2)) for owner, ms in top],
            }
        )
    con.close()
    total_kernel = sum(entry["ms"] for entry in owners.values())
    rows = [
        [owner, entry["kernels"], round(entry["ms"], 1),
         f'{100.0 * entry["ms"] / max(total_kernel, 1e-9):.1f}%']
        for owner, entry in sorted(owners.items(), key=lambda kv: -kv[1]["ms"])
    ]
    by_phase = {}
    for item in report:
        bucket = by_phase.setdefault(item["phase"], [0, 0.0, 0.0])
        bucket[0] += 1
        bucket[1] += item["window_ms"]
        bucket[2] += item["kernel_ms"]
    return {
        "events": total,
        "kernel_total_ms": round(total_kernel, 1),
        "owners": rows,
        "windows": report,
        "phases": {
            phase: {"windows": count, "window_ms": round(wall, 1),
                    "kernel_ms": round(kernels, 1),
                    "busy_pct": round(100.0 * kernels / max(wall, 1e-9), 1)}
            for phase, (count, wall, kernels) in by_phase.items()
        },
    }


def print_budget(trace_path):
    budget = kernel_budget(trace_path)
    print(f"\n## Kernel budget ({os.path.basename(trace_path)})\n")
    print(md(["phase", "windows", "window ms", "kernels ms", "busy"],
             [[phase, entry["windows"], entry["window_ms"], entry["kernel_ms"],
               f'{entry["busy_pct"]}%']
              for phase, entry in budget["phases"].items()]))
    print()
    print(md(["owner", "kernels", "ms", "share"], budget["owners"]))
    print("\nper window")
    rows = [w for w in budget["windows"] if w["phase"] != "DECODE"]
    rows += [w for w in budget["windows"] if w["phase"] == "DECODE"][:2]
    print(md(["window", "GPU window ms", "kernels ms", "busy", "host ms", "top"],
             [[w["name"][:34], w["window_ms"], w["kernel_ms"], f'{w["busy_pct"]}%',
               w["host_ms"], ", ".join(f"{o} {m}" for o, m in w["top"])]
              for w in rows]))
    return budget


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--trace", default="")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    paths = args.paths or sorted(glob.glob(os.path.join(EVIDENCE, "*.json")))
    records = [record for record in (load(path) for path in paths)
               if "cases" in record and "args" in record]
    rows = run_rows(records)
    out = {
        "workloads": workload_table(rows),
        "per_forward": per_forward_table(rows),
        "physical": physical_table(rows),
        "ab": ab_table(rows),
        "rows": rows,
    }
    print("## Workloads\n")
    print(out["workloads"])
    print("\n## Per-forward budget\n")
    print(out["per_forward"])
    print("\n## Physical sharing\n")
    print(out["physical"])
    if any(row["label"].startswith(("legacy-", "opt-")) for row in rows):
        print("\n## Context-builder A/B\n")
        print(out["ab"])
    if args.trace:
        out["kernel_budget"] = print_budget(args.trace)
    if args.json:
        with open(args.json, "w") as stream:
            json.dump(out, stream, indent=1)


if __name__ == "__main__":
    main()
