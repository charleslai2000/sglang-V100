"""Decode-path parity check: identical prompts, compare logprobs and tokens.

Boots one server with the given env/args, runs greedy requests with logprobs,
and records the first tokens plus their logprobs. Run it twice (flag off/on)
and compare the two JSONs; the comparison is what decides whether a decode
kernel change is numerically acceptable.

    python parity.py --label off --port 30660 --out evidence/parity_off.json
    python parity.py --label on --port 30660 --env=SGLANG_TL_DECODE=1 \
        --out evidence/parity_on.json
    python parity.py --compare evidence/parity_off.json evidence/parity_on.json
"""
import argparse
import json
import os
import random
import statistics
import sys

import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../E059-three-tier-eval/tools")))
import harness  # noqa: E402


def token_stream(count, seed):
    rng = random.Random(seed)
    return [rng.randrange(100, 60000) for _ in range(count)]


def generate(port, ids, max_new=8, top_logprobs=5, timeout=1800):
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0},
        "return_logprob": True,
        "top_logprobs_num": top_logprobs,
        "stream": False,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read())
    meta = body.get("meta_info", {})
    ids_out = (meta.get("output_ids") or body.get("output_ids") or [])[:max_new]
    token_logprobs = [item[0] for item in (meta.get("output_token_logprobs") or [])]
    top = []
    for entry in (meta.get("output_top_logprobs") or [])[:max_new]:
        top.append([(int(tok), round(float(lp), 6)) for tok, lp, *_ in entry])
    return {
        "output_ids": ids_out,
        "token_logprobs": [round(float(value), 6) for value in token_logprobs],
        "top_logprobs": top,
        "cached_tokens": (meta.get("cached_tokens_details") or {}).get(
            "cached_tokens", meta.get("cached_tokens")
        ),
    }


def run(args):
    env_extra = {}
    for item in args.env.split(";"):
        if "=" in item:
            key, _, value = item.partition("=")
            env_extra[key.strip()] = value.strip()
    boot = harness.boot(
        f"E061P_{args.label}",
        args.port,
        "L1",
        extra_args=args.server_args.split() if args.server_args else (),
        env_extra=env_extra,
    )
    record = {"label": args.label, "env": env_extra, "boot": boot, "cases": []}
    try:
        if not boot["ok"]:
            raise SystemExit(f"boot failed: {boot}")
        for ctx in [int(value) for value in args.contexts.split(",") if value]:
            prefix = token_stream(ctx // 2, seed=arg_seed(ctx))
            rows = []
            for index in range(args.batch):
                suffix = token_stream(ctx - len(prefix) + 32, seed=1000 + index)
                ids = prefix + suffix
                harness.req(  # warm the prefix so histories are resident
                    args.port,
                    "/generate",
                    {
                        "input_ids": ids[: ctx],
                        "sampling_params": {
                            "max_new_tokens": 1,
                            "temperature": 0.0,
                            "ignore_eos": True,
                        },
                    },
                )
                rows.append(generate(args.port, ids, max_new=args.max_new))
            diffs = [
                abs(a - b)
                for row in rows
                for a, b in zip(row["token_logprobs"], row["token_logprobs"])
            ]
            record["cases"].append(
                {
                    "ctx": ctx,
                    "batch": args.batch,
                    "rows": rows,
                    "max_token_logprob": max(
                        (max(r["token_logprobs"]) for r in rows if r["token_logprobs"]),
                        default=None,
                    ),
                }
            )
            print(f"ctx={ctx} rows={len(rows)} done", flush=True)
    finally:
        record["cleanup"] = harness.stop(args.port, root_pid=boot.get("pid"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps({"out": args.out, "cleanup": record["cleanup"]}))


def arg_seed(ctx):
    return 20261201 + ctx


def compare(path_a, path_b):
    with open(path_a) as stream:
        a = json.load(stream)
    with open(path_b) as stream:
        b = json.load(stream)
    out = {"a": a["label"], "b": b["label"], "cases": []}
    for case_a, case_b in zip(a["cases"], b["cases"]):
        assert case_a["ctx"] == case_b["ctx"]
        deltas, flips, tokens = [], 0, 0
        for row_a, row_b in zip(case_a["rows"], case_b["rows"]):
            assert len(row_a["output_ids"]) == len(row_b["output_ids"])
            for ta, tb in zip(row_a["output_ids"], row_b["output_ids"]):
                tokens += 1
                flips += int(ta != tb)
            for la, lb in zip(row_a["token_logprobs"], row_b["token_logprobs"]):
                deltas.append(abs(la - lb))
        out["cases"].append(
            {
                "ctx": case_a["ctx"],
                "tokens": tokens,
                "greedy_flips": flips,
                "max_abs_logprob_delta": round(max(deltas), 6) if deltas else None,
                "mean_abs_logprob_delta": round(statistics.fmean(deltas), 7)
                if deltas
                else None,
            }
        )
    print(json.dumps(out, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--port", type=int, default=30660)
    parser.add_argument("--contexts", default="8192,32768")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--env", default="")
    parser.add_argument("--server-args", default="")
    parser.add_argument("--out", default=os.path.join(HERE, "../evidence/parity.json"))
    parser.add_argument("--compare", nargs=2, default=None)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    run(args)


if __name__ == "__main__":
    main()
