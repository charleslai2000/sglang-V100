"""E055 paired numeric probe: greedy ids + per-token logprob drift vs a baseline."""
import json, math, os, sys
sys.path.insert(0, "/var/tmp")
from e054_load import flush, prompt_of, req

def run(port, lengths=(1024, 4096, 16384), max_new=16):
    out = {}
    for n in lengths:
        ids = prompt_of(n, salt=808)
        payload = {"input_ids": ids + [7] * 3,
                   "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0},
                   "return_logprob": True}
        mi = req(port, "/generate", payload)["meta_info"]
        entries = mi.get("output_token_logprobs") or []
        lp = [x[0] for x in entries]
        ids_out = [x[1] for x in entries]
        out[str(n)] = {"ids": ids_out, "logprobs": lp,
                       "prompt_tokens": mi.get("prompt_tokens"),
                       "cached": mi.get("cached_tokens")}
    return out

def compare(base, cur):
    rep = {}
    for n, b in base.items():
        c = cur.get(n, {})
        bid, cid = b["ids"], c.get("ids") or []
        flip = sum(1 for x, y in zip(bid, cid) if x != y)
        blp, clp = b["logprobs"], c.get("logprobs") or []
        drift = [abs(x - y) for x, y in zip(blp, clp)]
        rep[n] = {"tokens": len(bid), "answer_flip_rate": round(flip / max(len(bid), 1), 4),
                  "mean_abs_logprob_drift": round(sum(drift) / max(len(drift), 1), 6),
                  "max_abs_logprob_drift": round(max(drift), 6) if drift else None,
                  "first_token_logprob": [round(blp[0], 6) if blp else None,
                                          round(clp[0], 6) if clp else None]}
    return rep

if __name__ == "__main__":
    port, label = int(sys.argv[1]), sys.argv[2]
    flush(port)
    cur = run(port)
    path = f"/var/tmp/e055_probe_{label}.json"
    json.dump(cur, open(path, "w"), indent=1)
    base_path = "/var/tmp/e055_probe_A_fp16.json"
    if label != "A_fp16" and os.path.exists(base_path):
        base = json.load(open(base_path))
        print(label, json.dumps(compare(base, cur)))
    else:
        print(label, "recorded", {k: v["ids"][:6] for k, v in cur.items()})
