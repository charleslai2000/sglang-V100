"""Candidate-probability comparison for hot micro-extends (TL default vs Triton)."""

import json
import sys

sys.path.insert(0, "/var/tmp")
from e054_load import req, prompt_of
from transformers import AutoTokenizer

LABEL = sys.argv[1]
PORT = int(sys.argv[2])
tok = AutoTokenizer.from_pretrained("/var/tmp/lfm3", trust_remote_code=True)
CAND = [" Paris", " London", " Berlin", " Madrid", " Rome", " Tokyo"]
labels = [tok.encode(c, add_special_tokens=False)[0] for c in CAND]
SUFFIX = [1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600]


def main():
    ids = prompt_of(4096, salt=500)
    req(PORT, "/generate", {"input_ids": ids, "sampling_params": {"max_new_tokens": 4}})
    out = {"label": LABEL, "labels": labels, "cands": CAND, "rows": []}
    for ext in (5, 8, 10):
        r = req(PORT, "/v1/score", {
            "query": ids + SUFFIX[:ext], "items": [[7]], "label_token_ids": labels,
        })
        row = {"extend": ext, "scores": r.get("scores"), "err": r.get("http_error")}
        out["rows"].append(row)
        print(json.dumps({"extend": ext, "scores": row["scores"], "err": row["err"]}),
              flush=True)
    json.dump(out, open(f"/var/tmp/e058_score_{LABEL}.json", "w"), indent=1)


main()
