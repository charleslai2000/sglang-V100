"""Extract the TLDECODE_SHARE samples from a server log into one record.

    python share_extract.py --log /var/tmp/e059_srv_E061_share32k50.log \
        --label 32k-50-g1 --ctx 32768 --frac 0.5 --groups 1 --out evidence/sharing.json

Keeps the last `--keep` samples (the measured decode phase is the tail of a
run) and writes a compact summary next to the raw samples.
"""
import argparse
import ast
import json
import os
import statistics


def samples(path):
    out = []
    with open(path, errors="replace") as stream:
        for line in stream:
            marker = "TLDECODE_SHARE "
            index = line.find(marker)
            if index < 0:
                continue
            payload = line[index + len(marker):].strip()
            try:
                out.append(ast.literal_eval(payload))
            except (ValueError, SyntaxError):
                continue
    return out


def _packed_fraction(sample):
    """Fraction of the batch's page reads the kernels actually shared."""
    packed = sample.get("packed_group_shared_tokens")
    logical = sample.get("logical_pages")
    rows = sample.get("rows")
    if not packed or not logical or not rows:
        return None
    group = sample.get("group_size", 8)
    total = 0.0
    for index, tokens in enumerate(packed):
        members = min(group, rows - index * group)
        total += (tokens / 256.0) * max(members - 1, 0)
    return round(total / logical, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--ctx", type=int, required=True)
    parser.add_argument("--frac", type=float, required=True)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--interleave", action="store_true")
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../evidence/sharing.json"))
    args = parser.parse_args()

    all_samples = samples(args.log)
    # The measured decode batch is the phase where the whole batch is resident;
    # earlier steps are still admitting requests and later ones have finished.
    if all_samples:
        widest = max(sample["rows"] for sample in all_samples)
        full = [sample for sample in all_samples if sample["rows"] == widest]
    else:
        full = []
    kept = full[-args.keep:]
    if not kept:
        raise SystemExit(f"no TLDECODE_SHARE samples in {args.log}")
    record = {
        "label": args.label,
        "ctx": args.ctx,
        "shared_frac": args.frac,
        "request_groups": args.groups,
        "interleave": args.interleave,
        "samples": len(all_samples),
        "full_batch_samples": len(full),
        "kept": len(kept),
        "rows": kept[-1]["rows"],
        "seq_tokens": kept[-1]["seq_tokens"],
        "logical_pages": kept[-1]["logical_pages"],
        "distinct_pages": kept[-1]["distinct_pages"],
        "page_reuse_ratio": kept[-1]["page_reuse_ratio"],
        "group_shared_tokens": kept[-1]["group_shared_tokens"],
        "group_coverage": kept[-1]["group_coverage"],
        "shared_page_fraction_of_reads": kept[-1][
            "shared_page_fraction_of_reads"
        ],
        # What the decode kernels actually grouped (E063 row packing): with
        # packing on, the achieved sharing differs from the fixed consecutive
        # rows above, so it is reported separately instead of being inferred.
        "packed_group_shared_tokens": kept[-1].get("packed_group_shared_tokens"),
        "packed_shared_page_fraction_of_reads": _packed_fraction(kept[-1]),
        "stable": len(
            {
                json.dumps(
                    [
                        sample["logical_pages"],
                        sample["distinct_pages"],
                        sample["group_shared_pages"],
                    ]
                )
                for sample in kept
            }
        )
        == 1,
        "raw": kept,
    }
    with open(args.out) as stream:
        existing = json.load(stream)
    existing = [item for item in existing if item["label"] != args.label]
    existing.append(record)
    with open(args.out, "w") as stream:
        json.dump(existing, stream, indent=2)
    print(json.dumps({key: value for key, value in record.items() if key != "raw"}))


if __name__ == "__main__":
    main()
