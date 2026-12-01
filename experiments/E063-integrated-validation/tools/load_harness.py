"""E063 representative long-context session load: 40 logical sessions, 32 resident.

Sessions: each owns a long shared-prefix group (page aligned), a private body and
a growing history. A turn appends `--extend` fresh tokens (a normal extend) and
then generates `--turn-gen` tokens in segments of 32–84, so every segment after
the first is a micro-extend of the previous segment's output. Between segments a
5–10 token scoring probe is issued with `return_logprob`, which keeps a short
request in the batch and gives a token/logprob fingerprint for A/B comparison.

Everything goes through /generate with the plain HTTP API: no native scheduling
is assumed, and the client-side semaphore keeps at most `--concurrency` requests
in flight, so 40 logical sessions never means 40 resident GPU batches. What the
GPU actually ran is reported by the server's own forward-pass metrics, not by
the session count.
"""

import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "python"))

PAGE = 256


def token_stream(count, seed):
    rng = random.Random(seed)
    return [rng.randrange(100, 60000) for _ in range(count)]


def post(port, path, payload, timeout=3600):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def generate(port, ids, max_new, logprobs=False, top_logprobs=3, timeout=3600):
    payload = {
        "input_ids": ids,
        "sampling_params": {
            "max_new_tokens": max_new,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        "return_logprob": bool(logprobs),
        "top_logprobs_num": top_logprobs if logprobs else 0,
        "stream": False,
    }
    started = time.perf_counter()
    body = post(port, "/generate", payload, timeout=timeout)
    wall_ms = (time.perf_counter() - started) * 1000.0
    meta = body.get("meta_info", {})
    ids_out = meta.get("output_ids") or body.get("output_ids") or []
    record = {
        "wall_ms": wall_ms,
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens") or len(ids_out),
        "cached_tokens": (meta.get("cached_tokens_details") or {}).get(
            "cached_tokens", meta.get("cached_tokens")
        ),
        "output_ids": list(ids_out),
    }
    if logprobs:
        record["token_logprobs"] = [
            round(float(item[0]), 6)
            for item in (meta.get("output_token_logprobs") or [])
        ]
        record["top_logprobs"] = [
            [[int(tok), round(float(lp), 6)] for tok, lp, *_ in entry]
            for entry in (meta.get("output_top_logprobs") or [])
        ]
    return record


class Semaphore:
    """Bound the number of in-flight requests (never 40 resident)."""

    def __init__(self, width):
        self._sem = threading.Semaphore(width)

    def __enter__(self):
        self._sem.acquire()

    def __exit__(self, *exc):
        self._sem.release()


def shared_prefix_tokens(args):
    return int(args.ctx * args.shared_frac) // PAGE * PAGE


def build_plan(args):
    """Deterministic per-session plan, shared by every run of the same config."""
    shared_tokens = shared_prefix_tokens(args)
    prefix_groups = max(1, args.prefix_groups)
    plans = []
    for index in range(args.sessions):
        group = index % prefix_groups
        prefix = token_stream(shared_tokens, seed=90000 + group)
        body = token_stream(args.body_tokens, seed=20000 + index)
        rng = random.Random(50000 + index)
        turns = []
        for turn in range(args.turns):
            extend = rng.randrange(args.extend_min, args.extend_max + 1)
            budget = rng.randrange(args.turn_gen_min, args.turn_gen_max + 1)
            segments = []
            while budget > 0:
                size = min(budget, rng.randrange(args.segment_min, args.segment_max + 1))
                segments.append(size)
                budget -= size
            probe = rng.randrange(args.probe_min, args.probe_max + 1)
            turns.append({"extend": extend, "segments": segments, "probe": probe})
        plans.append(
            {
                "session": index,
                "group": group,
                "prefix_seed": 90000 + group,
                "body_seed": 20000 + index,
                "prefix": prefix,
                "history": prefix + body,
                "turns": turns,
                "seed": 50000 + index,
            }
        )
    return plans


def run_session(port, plan, args, sem, records, lock):
    history = list(plan["history"])
    local = {"session": plan["session"], "group": plan["group"],
             "turns": 0, "segments": [], "probes": []}
    for turn_index, turn in enumerate(plan["turns"]):
        if time.perf_counter() > args.deadline:
            local.setdefault("truncated", True)
            break
        fresh = token_stream(turn["extend"], seed=plan["seed"] * 97 + turn_index)
        history = history + fresh
        # Normal extend: the new user turn is the only new input of this call.
        first = True
        for segment_index, size in enumerate(turn["segments"]):
            if time.perf_counter() > args.deadline:
                local.setdefault("truncated", True)
                break
            with sem:
                result = generate(port, history, size)
            result["class"] = "extend" if first else "micro"
            result["session"] = plan["session"]
            result["turn"] = turn_index
            result["segment"] = segment_index
            local["segments"].append(result)
            history = history + result["output_ids"]
            first = False
            # Scoring probe: short request over the same shared prefix.
            # Scoring probe: a short tail under the session's own shared prefix,
            # so it is a cached micro-extend plus a 5-10 token decode.
            probe_ids = plan["prefix"] + token_stream(
                args.probe_len, seed=7000 + plan["session"] * 31 + turn_index
            )
            with sem:
                probe = generate(port, probe_ids, turn["probe"], logprobs=True)
            probe["class"] = "probe"
            probe["session"] = plan["session"]
            probe["turn"] = turn_index
            probe["segment"] = segment_index
            local["probes"].append(probe)
        local["turns"] += 1
    with lock:
        records.append(local)


def summarize(values, digits=2):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), digits),
        "p50": round(statistics.median(values), digits),
        "p90": round(values[int(0.9 * (len(values) - 1))], digits),
        "p99": round(values[int(0.99 * (len(values) - 1))], digits),
        "max": round(values[-1], digits),
    }


def run(port, args):
    plans = build_plan(args)
    sem = Semaphore(args.concurrency)
    args.deadline = time.perf_counter() + args.max_seconds
    records = []
    lock = threading.Lock()
    started = time.perf_counter()
    threads = [
        threading.Thread(target=run_session, args=(port, plan, args, sem, records, lock))
        for plan in plans
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started

    segments, probes = [], []
    for record in records:
        segments.extend(record["segments"])
        probes.extend(record["probes"])
    by_class = {}
    for item in segments:
        by_class.setdefault(item["class"], []).append(item)
    generated = sum(item["completion_tokens"] for item in segments + probes)
    return {
        "wall_s": round(wall, 2),
        "sessions": len(records),
        "requests": len(segments) + len(probes),
        "truncated_sessions": sum(1 for r in records if r.get("truncated")),
        "generated_tokens": generated,
        "output_tok_per_s": round(generated / wall, 1),
        "client": {
            name: {
                "requests": len(items),
                "wall_ms": summarize([i["wall_ms"] for i in items]),
                "completion_tokens": summarize([i["completion_tokens"] for i in items], 1),
                "cached_tokens": summarize([i["cached_tokens"] or 0 for i in items], 1),
                # 1 - cached/prompt is the fraction that had to be recomputed.
                "cached_fraction": round(
                    sum(i["cached_tokens"] or 0 for i in items)
                    / max(sum(i["prompt_tokens"] or 0 for i in items), 1),
                    4,
                ),
            }
            for name, items in sorted(by_class.items())
        },
        "probe": {
            "requests": len(probes),
            "wall_ms": summarize([i["wall_ms"] for i in probes]),
            "fingerprint": [
                {
                    "session": item["session"],
                    "turn": item["turn"],
                    "segment": item["segment"],
                    "output_ids": item["output_ids"],
                    "token_logprobs": item.get("token_logprobs"),
                }
                for item in sorted(
                    probes, key=lambda i: (i["session"], i["turn"], i["segment"])
                )
            ],
        },
        "sessions_detail": [
            {
                "session": record["session"],
                "group": record["group"],
                "turns": record["turns"],
                "segments": len(record["segments"]),
                "truncated": bool(record.get("truncated")),
            }
            for record in sorted(records, key=lambda r: r["session"])
        ],
    }
