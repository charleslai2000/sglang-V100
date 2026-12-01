"""E064-B: compare two runs of the same workload request by request.

    python parity.py /var/tmp/parity_legacy.json /var/tmp/parity_new.json

The extend-context change is metadata only: the page table, the padding plan and
the in-place output write must not move a single logit. This compares, per
session and turn, the generated token ids and the output logprobs.
"""

import json
import statistics
import sys


def load(path):
    with open(path) as stream:
        return json.load(stream)


def turns_of(case):
    rows = case["rows"]
    out = []
    for row in rows:
        if row is None or "error" in row:
            continue
        if "turns" in row:
            for turn in row["turns"]:
                out.append((row["row"], turn.get("turn", 0), turn))
        else:
            out.append((row.get("row"), 0, row))
    return {(session, turn): row for session, turn, row in out}


def compare(path_a, path_b):
    a, b = load(path_a), load(path_b)
    results = []
    for name in sorted(set(a["cases"]) & set(b["cases"])):
        left, right = turns_of(a["cases"][name]), turns_of(b["cases"][name])
        keys = sorted(set(left) & set(right))
        flips = tokens = 0
        deltas = []
        for key in keys:
            ids_a = left[key].get("output_ids") or []
            ids_b = right[key].get("output_ids") or []
            tokens += min(len(ids_a), len(ids_b))
            flips += sum(1 for x, y in zip(ids_a, ids_b) if x != y)
            lpa = left[key].get("token_logprobs") or []
            lpb = right[key].get("token_logprobs") or []
            deltas.extend(abs(x - y) for x, y in zip(lpa, lpb))
        results.append(
            {
                "workload": name,
                "requests": len(keys),
                "tokens": tokens,
                "flips": flips,
                "mean_abs_dlogprob": round(statistics.fmean(deltas), 8) if deltas else None,
                "max_abs_dlogprob": round(max(deltas), 8) if deltas else None,
            }
        )
    return {"a": a["label"], "b": b["label"], "cases": results}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1))


if __name__ == "__main__":
    main()
