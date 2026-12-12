#!/usr/bin/env python3
"""Ordinary-inference regression check against the accepted v1.0 PoC reference."""
import argparse
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "experiments/M01-v100-v100-compat/evidence/sglang-greedy-reference.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:31700")
    p.add_argument("--reference", default=str(REFERENCE))
    p.add_argument("--output", default="/var/tmp/e068-native-regression.json")
    args = p.parse_args()
    ref = json.load(open(args.reference))
    rows = []
    ok = True
    for case in ref["cases"]:
        payload = {
            "input_ids": case["prompt_ids"],
            "sampling_params": {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                "max_new_tokens": 16,
            },
        }
        resp = requests.post(args.base_url + "/generate", json=payload, timeout=300)
        resp.raise_for_status()
        data = resp.json()
        got = [int(t) for t in data.get("output_ids") or []]
        expected = [int(t) for t in case["output_ids"]]
        match = got == expected
        ok &= match
        rows.append(
            {
                "prompt": case["prompt"],
                "prompt_ids": case["prompt_ids"],
                "expected_ids": expected,
                "output_ids": got,
                "match": match,
            }
        )
    report = {
        "reference": str(args.reference),
        "cases": rows,
        "all_match": ok,
    }
    Path(args.output).write_text(json.dumps(report, indent=2))
    for row in rows:
        print(f"{row['prompt']!r}: match={row['match']}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
