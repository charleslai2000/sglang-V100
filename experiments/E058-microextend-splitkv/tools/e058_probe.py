"""Model-level check of the micro-extend path: greedy ids, logprobs, scores."""

import json
import sys

sys.path.insert(0, "/var/tmp")
from e054_load import generate, prompt_of, req

LABEL = sys.argv[1]
PORT = int(sys.argv[2])
PREFIX = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
SUFFIX = [1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600]
CAND = [7, 13, 42, 271, 1000, 12345]


def main():
    ids = prompt_of(PREFIX, salt=500)
    generate(PORT, ids, max_new=4)
    out = {"label": LABEL, "prefix": PREFIX, "rows": []}
    for ext in (5, 8, 10):
        prompt = ids + SUFFIX[:ext]
        res = req(PORT, "/generate", {
            "input_ids": prompt,
            "sampling_params": {"max_new_tokens": 16, "temperature": 0.0},
            "return_logprob": True,
        })
        meta = res["meta_info"]
        lps = meta.get("output_token_logprobs") or []
        sc = req(PORT, "/v1/score", {
            "query": prompt, "items": CAND, "label_token_ids": CAND,
        })
        row = {
            "extend": ext,
            "ids": meta.get("output_ids", [])[:16],
            "logprobs": [round(x[0], 6) for x in lps[:16]],
            "cached": meta.get("cached_tokens"),
            "prompt_tokens": meta.get("prompt_tokens"),
            "score": sc,
        }
        out["rows"].append(row)
        print(json.dumps({k: row[k] for k in ("extend", "cached", "prompt_tokens")}), flush=True)
    json.dump(out, open(f"/var/tmp/e058_probe_{LABEL}.json", "w"), indent=1)


main()
