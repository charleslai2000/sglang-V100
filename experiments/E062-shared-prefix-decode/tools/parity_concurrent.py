"""Concurrent decode parity for the E062 shared-prefix path.

The sequential parity harness runs one request at a time, so a whole-batch path
(grouped shared prefix, CUDA graph replay at bs=32) never executes. This drives
`--batch` requests at once over a shared prefix, records greedy tokens and
logprobs, and compares two runs (shared path off vs on).

    python parity_concurrent.py --label off --port 30760 --env=SGLANG_TL_DECODE=1 \
        --out evidence/parity_conc_off.json
    python parity_concurrent.py --label on --port 30761 \
        --env="SGLANG_TL_DECODE=1;SGLANG_TL_SHARED_DECODE=1" \
        --out evidence/parity_conc_on.json
    python parity_concurrent.py --compare evidence/parity_conc_off.json \
        evidence/parity_conc_on.json
"""

import argparse
import json
import os
import random
import sys
import threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../E059-three-tier-eval/tools")))
import harness  # noqa: E402


def token_stream(count, seed):
    rng = random.Random(seed)
    return [rng.randrange(100, 60000) for _ in range(count)]


def generate(port, ids, max_new, top_logprobs=5, timeout=3600):
    payload = {
        "input_ids": ids,
        "sampling_params": {
            "max_new_tokens": max_new,
            "temperature": 0.0,
            "ignore_eos": True,
        },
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
    ids_out = (
        meta.get("output_ids")
        or body.get("output_ids")
        or meta.get("output_token_ids")
        or []
    )
    return {
        "output_ids": list(ids_out)[:max_new],
        "token_logprobs": [
            round(float(item[0]), 6) for item in (meta.get("output_token_logprobs") or [])
        ],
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
        f"E062C_{args.label}",
        args.port,
        "L1",
        extra_args=args.server_args.split() if args.server_args else (),
        env_extra=env_extra,
    )
    record = {"label": args.label, "env": env_extra, "boot": boot, "cases": []}
    try:
        if not boot["ok"]:
            raise SystemExit(f"boot failed: {boot}")
        for case in [item for item in args.cases.split(",") if item]:
            ctx_text, _, frac_text = case.partition(":")
            ctx = int(ctx_text)
            frac = float(frac_text) if frac_text else 0.5
            shared = int(ctx * frac) // 256 * 256
            prefix = token_stream(shared, seed=20261201 + ctx)
            prompts = [
                prefix + token_stream(ctx - shared, seed=7000 + ctx + index)
                for index in range(args.batch)
            ]
            # Warm the shared prefix into the radix cache once, so the batch
            # decodes together instead of serialising on prefix prefill.
            generate(args.port, prompts[0], 1)
            results = [None] * args.batch
            errors = []

            def worker(index):
                try:
                    results[index] = generate(args.port, prompts[index], args.max_new)
                except Exception as exc:  # noqa: BLE001 - report, do not mask
                    errors.append(f"{index}: {exc}")

            threads = [
                threading.Thread(target=worker, args=(index,))
                for index in range(args.batch)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            record["cases"].append(
                {
                    "ctx": ctx,
                    "shared_tokens": shared,
                    "batch": args.batch,
                    "rows": results,
                    "errors": errors,
                }
            )
            print(f"ctx={ctx} shared={shared} rows={len(results)}", flush=True)
    finally:
        record["cleanup"] = harness.stop(args.port, root_pid=boot.get("pid"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps({"out": args.out, "cleanup": record["cleanup"]}))


def compare(path_a, path_b):
    with open(path_a) as stream:
        a = json.load(stream)
    with open(path_b) as stream:
        b = json.load(stream)
    report = {"a": a["label"], "b": b["label"], "cases": []}
    for case_a, case_b in zip(a["cases"], b["cases"]):
        flips = 0
        tokens = 0
        deltas = []
        for row_a, row_b in zip(case_a["rows"], case_b["rows"]):
            if row_a is None or row_b is None:
                continue
            ids_a, ids_b = row_a["output_ids"], row_b["output_ids"]
            tokens += min(len(ids_a), len(ids_b))
            flips += sum(1 for x, y in zip(ids_a, ids_b) if x != y)
            deltas.extend(
                abs(x - y)
                for x, y in zip(row_a["token_logprobs"], row_b["token_logprobs"])
            )
        report["cases"].append(
            {
                "ctx": case_a["ctx"],
                "shared_tokens": case_a["shared_tokens"],
                "batch": case_a["batch"],
                "tokens": tokens,
                "greedy_flips": flips,
                "max_abs_logprob_delta": max(deltas) if deltas else None,
                "mean_abs_logprob_delta": (
                    sum(deltas) / len(deltas) if deltas else None
                ),
                "errors_a": case_a.get("errors"),
                "errors_b": case_b.get("errors"),
            }
        )
    print(json.dumps(report, indent=1))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--port", type=int, default=30760)
    parser.add_argument("--cases", default="16384:0.5,32768:0.5")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-new", type=int, default=24)
    parser.add_argument("--env", default="")
    parser.add_argument("--server-args", default="")
    parser.add_argument("--out", default=os.path.join(HERE, "../evidence/parity_conc.json"))
    parser.add_argument("--compare", nargs=2, default=None)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
