"""Report the E062 shared-prefix decode A/B from the probe evidence.

    python report.py                # every base-*.json / shared-*.json pair
    python report.py --json out.json
"""

import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.abspath(os.path.join(HERE, "../evidence"))

# evidence stem pair -> (label, baseline stem)
PAIRS = [
    ("32k-50", "base-32k50", "shared-32k-50"),
    ("32k-75", "base-32k75", "shared-32k75"),
    ("16k-50", "base-16k50", "shared-16k50"),
    ("16k-75", "base-16k75", "shared-16k75"),
    ("16k-noshare", None, "shared-16k-noshare"),
    ("32k-50-interleaved", None, "shared-32k50-interleaved"),
]


def load(stem):
    path = os.path.join(EVIDENCE, f"{stem}.json")
    if not os.path.exists(path):
        return None
    with open(path) as stream:
        data = json.load(stream)
    case = data["cases"][0]
    row = case["decode"][0]
    return {
        "ctx": case["ctx"],
        "shared_frac": case["shared_frac"],
        "shared_tokens": case.get("shared_tokens"),
        "steady_ms": row["steady_decode_gpu_ms"]["median"],
        "tpot_ms": row["tpot_ms"]["median"] if isinstance(row["tpot_ms"], dict) else row["tpot_ms"],
        "reqs": row["steady_decode_reqs"]["median"],
        "kv_tokens": row["steady_decode_kv_tokens"]["median"],
        "envelope_ms": row["metrics_envelope"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    table = []
    for label, base_stem, shared_stem in PAIRS:
        base = load(base_stem) if base_stem else None
        shared = load(shared_stem)
        if shared is None:
            continue
        entry = {
            "case": label,
            "shared_tokens": shared["shared_tokens"],
            "base_ms": base["steady_ms"] if base else None,
            "shared_ms": shared["steady_ms"],
            "gain": (
                base["steady_ms"] / shared["steady_ms"] if base else None
            ),
            "base_tpot_ms": base["tpot_ms"] if base else None,
            "shared_tpot_ms": shared["tpot_ms"],
            "reqs": shared["reqs"],
        }
        table.append(entry)
        base_text = f"{entry['base_ms']:.2f}" if entry["base_ms"] else "-"
        gain_text = f"{entry['gain']:.3f}x" if entry["gain"] else "-"
        print(
            f"{label:22s} shared_tok={str(entry['shared_tokens']):>7s} "
            f"base={base_text:>7s} ms  shared={entry['shared_ms']:7.2f} ms  "
            f"gain={gain_text:>7s}  tpot={entry['shared_tpot_ms']:.2f} ms"
        )
    if args.json:
        with open(args.json, "w") as stream:
            json.dump(table, stream, indent=1)


if __name__ == "__main__":
    main()
