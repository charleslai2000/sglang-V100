"""E058 hot-prefix micro-extend matrix: prefix x extend x batch, per mode.

All prefixes are primed once and then kept resident in L1, so each cell
measures only the incremental compute of the appended tokens. Distinct suffix
tokens per extend length keep the appended tokens genuinely uncached, and the
response's cached_tokens must equal the prefix exactly.
"""

import json
import statistics
import sys
import threading
import time

sys.path.insert(0, "/var/tmp")
from e054_load import generate, prompt_of, req, flush

LABEL = sys.argv[1]
PORT = int(sys.argv[2])
PREFIXES = (4096, 16384, 32768)
EXTENDS = (5, 8, 10)
BATCHES = (1, 2, 4, 8)


def one(ids, ext, out, idx, suffix):
    r = generate(PORT, ids + [suffix] * ext, max_new=8, stream=True)
    out[idx] = {"ttft_ms": r["ttft_ms"], "tpot_ms": r.get("tpot_ms"), "cached": r.get("cached")}


def main():
    flush(PORT)
    primed = {p: [prompt_of(p, salt=500 + i) for i in range(max(BATCHES))] for p in PREFIXES}
    for p in PREFIXES:
        for ids in primed[p]:
            generate(PORT, ids, max_new=4)
    rows = []
    for prefix_len in PREFIXES:
        for bs in BATCHES:
            ids_list = primed[prefix_len][:bs]
            for ext in EXTENDS:
                suffix = 1000 + 100 * ext  # distinct per extend length
                for _ in range(2):
                    out = [None] * bs
                    th = [threading.Thread(target=one, args=(ids, ext, out, i, suffix))
                          for i, ids in enumerate(ids_list)]
                    t0 = time.perf_counter()
                    [t.start() for t in th]
                    [t.join() for t in th]
                    wall = (time.perf_counter() - t0) * 1000
                row = {
                    "prefix": prefix_len, "extend": ext, "batch": bs,
                    "ttft_ms": round(statistics.median(o["ttft_ms"] for o in out), 2),
                    "wall_ms": round(wall, 2),
                    "cached": out[0]["cached"],
                    "hit_ok": all(o["cached"] == prefix_len for o in out),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    # prompt accounting: cached must be the prefix, prompt the prefix + extend
    check = req(PORT, "/generate", {
        "input_ids": primed[4096][0] + [1300] * 10,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
    })["meta_info"]
    print(json.dumps({"accounting": {
        "prompt_tokens": check.get("prompt_tokens"),
        "cached_tokens": (check.get("cached_tokens_detail") or {}).get("device")
        or check.get("cached_tokens"),
        "expected": {"prompt_tokens": 4106, "cached": 4096},
    }}), flush=True)
    json.dump({"label": LABEL, "rows": rows}, open(f"/var/tmp/e058_hot_{LABEL}.json", "w"), indent=1)


main()
