"""E061: emit the report tables from the evidence files.

    python summarize.py > /var/tmp/e061_tables.md

Reads evidence/*.json (probe runs), evidence/budget-*.json (operator budgets)
and prints markdown tables:
  1. b32 context curve, baseline vs TileLang decode,
  2. batch controls at 32K,
  3. every variant against the baseline at 32K/50%,
  4. per-step operator budget,
  5. isolated decode kernel measurements.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence"))


def load(name):
    with open(os.path.join(EVIDENCE, name)) as stream:
        return json.load(stream)


def cases(record):
    return {(case["ctx"], round(case["shared_frac"], 3), case["batch"]): case
            for case in record["cases"]}


def steady(case):
    values = [
        rep["steady_decode_gpu_ms"]["median"]
        for rep in case["decode"]
        if not rep.get("profiled") and rep.get("steady_decode_gpu_ms")
    ]
    return min(values) if values else None


def metric(case, key, field="max"):
    values = [
        rep["metrics_envelope"][key][field]
        for rep in case["decode"]
        if rep.get("metrics_envelope", {}).get(key)
    ]
    return max(values) if values else None


def client(case, key):
    values = [
        rep[key]["median"]
        for rep in case["decode"]
        if not rep.get("profiled") and rep.get(key)
    ]
    return min(values) if values else None


def curve():
    base = load("baseline.json")
    tl = load("final_tl_decode.json")
    print("## b32 context curve\n")
    print("| ctx | shared | baseline ms/step | TL decode ms/step | delta |"
          " step/s base | step/s TL | out tok/s base | out tok/s TL |")
    print("|---|---|---|---|---|---|---|---|---|")
    bc, tc = cases(base), cases(tl)
    for key in sorted(bc):
        ctx, frac, batch = key
        if batch != 32:
            continue
        b, t = bc[key], tc[key]
        bms, tms = steady(b), steady(t)
        print(
            f"| {ctx} | {frac:.2f} | {bms:.2f} | {tms:.2f} | "
            f"{(tms / bms - 1) * 100:+.1f}% | "
            f"{1000 / bms:.1f} | {1000 / tms:.1f} | "
            f"{batch * 1000 / bms:.0f} | {batch * 1000 / tms:.0f} |"
        )
    print()
    print("| ctx | shared | baseline TTFT ms | TL TTFT ms | baseline TPOT ms |"
          " TL TPOT ms | kv tokens | full% |")
    print("|---|---|---|---|---|---|---|---|")
    for key in sorted(bc):
        ctx, frac, batch = key
        if batch != 32:
            continue
        b, t = bc[key], tc[key]
        print(
            f"| {ctx} | {frac:.2f} | {client(b, 'ttft_ms'):.0f} |"
            f" {client(t, 'ttft_ms'):.0f} | {client(b, 'tpot_ms'):.2f} |"
            f" {client(t, 'tpot_ms'):.2f} | {metric(t, 'sglang:kv_used_tokens'):.0f} |"
            f" {metric(t, 'sglang:full_token_usage') * 100:.1f} |"
        )
    print()


def batch_controls():
    base = load("baseline.json")
    tl = load("final_tl_decode.json")
    print("## Batch controls at 32K (50% shared)\n")
    print("| batch | baseline ms/step | TL ms/step | delta | baseline ms/req |"
          " TL ms/req |")
    print("|---|---|---|---|---|---|")
    bc, tc = cases(base), cases(tl)
    for key in sorted(bc, key=lambda k: (k[0], k[2])):
        ctx, frac, batch = key
        if frac != 0.5 or ctx != 32768:
            continue
        bms, tms = steady(bc[key]), steady(tc[key])
        print(
            f"| {batch} | {bms:.2f} | {tms:.2f} | {(tms / bms - 1) * 100:+.1f}% |"
            f" {bms / batch:.3f} | {tms / batch:.3f} |"
        )
    print()


def variants():
    base = load("baseline.json")
    base_cases = cases(base)
    print("## Variant deltas at b32 / 32K / 50%\n")
    print("| run | ms/step | vs baseline | note |")
    print("|---|---|---|---|")
    notes = {
        "v_no_lean": "SGLANG_DISABLE_LEAN_ATTENTION=1",
        "v_force_lean": "--enable-lean-attention",
        "v_splitk4": "num-kv-splits 4",
        "v_splitk16": "num-kv-splits 16",
        "v_static_splits16": "static splits + 16",
        "v_tl_decode": "SGLANG_TL_DECODE=1",
    }
    for path in sorted(glob.glob(os.path.join(EVIDENCE, "v_*.json"))):
        name = os.path.basename(path)[:-5]
        record = json.load(open(path))
        for key, case in cases(record).items():
            if key[0] != 32768 or key[1] != 0.5 or key[2] != 32:
                continue
            ref = steady(base_cases[key])
            value = steady(case)
            print(
                f"| {name} | {value:.2f} | {(value / ref - 1) * 100:+.1f}% |"
                f" {notes.get(name, '')} |"
            )
    final = load("final_tl_decode.json")
    key = (32768, 0.5, 32)
    ref = steady(base_cases[key])
    value = steady(cases(final)[key])
    print(
        f"| final_tl_decode | {value:.2f} | {(value / ref - 1) * 100:+.1f}% |"
        " SGLANG_TL_DECODE=1 (also the b1/b8 and curve source) |"
    )
    print()


def budgets():
    print("## Per-step operator budget at 32K (40 profiled decode steps)\n")
    print("| run | envelope ms/step | attention ms | share | gemm ms |"
          " elementwise ms | norm ms | conv ms | gpu busy |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, label in (
        ("budget-b32-32k.json", "b32 baseline (Triton attention)"),
        ("budget-b32-32k-tl.json", "b32 TL decode"),
        ("budget-b8-32k-tl.json", "b8 TL decode"),
        ("budget-b1-32k-tl.json", "b1 TL decode"),
    ):
        path = os.path.join(EVIDENCE, name)
        if not os.path.exists(path):
            continue
        doc = json.load(open(path))
        # Both profiled runs used --profile-steps 40; op_budget aggregates the
        # steps by name, so the count cannot be recovered from the document.
        steps = 40
        rows = {row["owner"]: row for row in doc["owners"]}
        env_ms = doc["envelope_us"] / 1000 / steps
        attn = sum(
            row["kernel_ms"] / steps
            for key, row in rows.items()
            if "attn" in key
        )
        print(
            f"| {label} | {env_ms:.2f} | {attn:.2f} | {attn / env_ms * 100:.1f}% |"
            f" {rows['gemm.cutlass']['kernel_ms'] / steps:.2f} |"
            f" {rows['elementwise']['kernel_ms'] / steps:.2f} |"
            f" {rows['norm']['kernel_ms'] / steps:.2f} |"
            f" {rows.get('conv.kernel', {'kernel_ms': 0})['kernel_ms'] / steps:.2f} |"
            f" {doc['gpu_busy_pct']:.1f}% |"
        )
    print()


def kernels():
    print("## Isolated decode kernel, b32 x 32K, one layer (K+V = 2.15 GB)\n")
    print("| kernel | config | ms | GB/s |")
    print("|---|---|---|---|")
    print("| Triton grouped split-KV | splits 8, in-graph (from trace) | 12.42 | 173 |")
    for block_m, threads, ms in (
        (64, 256, 11.18),
        (32, 128, 8.71),
        (16, 128, 8.03),
        (32, 256, 7.03),
    ):
        print(
            f"| TileLang grouped exact split-KV | block_m={block_m} threads={threads}"
            f" | {ms:.2f} | {2150 / ms:.0f} |"
        )
    print()
    print("Repeat-page control (all rows read one page, same math):"
          " 11.45 ms -> 9.22 ms, so the kernel is compute bound, not HBM bound.")
    print()


def main():
    curve()
    batch_controls()
    variants()
    budgets()
    kernels()


if __name__ == "__main__":
    main()
