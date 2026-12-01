"""E064: real reasoning-loop variants A/B/C/D on one warmed b32 batch.

All variants share the same sessions, the same warmed history and the same
reasoning budget; only *how the loop continues* differs:

  A  one continuous /generate per session (no probes, no re-submission)
  B  generation split every 32-84 tokens, each segment re-submits the whole
     history through /generate (the E063 harness pattern, probes removed)
  C  the same segmentation through the streaming-session API: turn 1 sends the
     history, later turns send only new tokens and the server appends its own
     previous output (append-only path; FULL/SWA/Conv state is borrowed)
  D  A's continuous generation, then a score-only probe: the complete prefix
     plus 5-10 fresh tokens scored through /v1/score (no generation)

Every request is recorded with its own prompt/cached/completion tokens and its
own logprobs, so the four ledgers (reason output, real new prefill, history-tail
recompute, probe) come from the client while the GPU/queue/capacity side comes
from the server's ForwardPassMetrics and /metrics.
"""

import argparse
import json
import os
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
    rng = __import__("random").Random(seed)
    return [rng.randrange(100, 60000) for _ in range(count)]


def post(port, path, payload, timeout=3600):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def generate(port, ids, max_new, logprobs=True, session_id=None, timeout=3600):
    """One /generate call; logprobs default on (the correctness comparison needs
    them), `--no-logprobs` measures what collecting them costs."""
    payload = {
        "input_ids": ids,
        "sampling_params": {
            "max_new_tokens": max_new,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        "return_logprob": bool(logprobs),
        "top_logprobs_num": 0,
        "stream": False,
    }
    if session_id is not None:
        payload["session_params"] = {"id": session_id}
    started = time.perf_counter()
    body = post(port, "/generate", payload, timeout=timeout)
    wall_ms = (time.perf_counter() - started) * 1000.0
    meta = body.get("meta_info", {})
    ids_out = meta.get("output_ids") or body.get("output_ids") or []
    return {
        "wall_ms": round(wall_ms, 2),
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens") or len(ids_out),
        "cached_tokens": (meta.get("cached_tokens_details") or {}).get(
            "cached_tokens", meta.get("cached_tokens")
        ),
        "output_ids": list(ids_out),
        "token_logprobs": [
            round(float(item[0]), 6)
            for item in (meta.get("output_token_logprobs") or [])
        ],
        "error": body.get("error") if isinstance(body, dict) else None,
    }


def score(port, query_ids, item_ids, timeout=3600):
    """Score-only probe: no generation, the probe tokens are scored as labels.

    The CausalLM path needs `label_token_ids`; it appends the item to the query
    and reads the label logprobs at the final position, so the probe costs the
    item tokens on top of a prefix that should be a full cache hit. `scores` are
    probabilities (apply_softmax is off and the server exponentiates), the log
    probabilities come back separately via `return_token_logprobs`.
    """
    payload = {
        "query": query_ids,
        "items": [item_ids],
        "label_token_ids": item_ids,
        "return_token_logprobs": True,
    }
    started = time.perf_counter()
    body = post(port, "/v1/score", payload, timeout=timeout)
    wall_ms = (time.perf_counter() - started) * 1000.0
    usage = body.get("usage") or {}
    meta = body.get("meta_info") or {}
    token_logprobs = body.get("token_logprobs") or []
    return {
        "wall_ms": round(wall_ms, 2),
        "scores": (body.get("scores") or [[]])[0],
        "token_logprobs": (token_logprobs[0] if token_logprobs else []),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": meta.get("cached_tokens"),
        "error": body.get("error") if isinstance(body, dict) else None,
    }


def open_session(port, capacity, timeout=600):
    body = post(
        port, "/open_session",
        {"capacity_of_str_len": int(capacity), "streaming": True},
        timeout=timeout,
    )
    return body if isinstance(body, str) else body.get("session_id")


def close_session(port, session_id):
    try:
        post(port, "/close_session", {"session_id": session_id}, timeout=120)
    except Exception:  # noqa: BLE001 - closing is best effort
        pass


def shared_tokens(args):
    return int(args.ctx * args.shared_frac) // PAGE * PAGE


def plan(args):
    shared = shared_tokens(args)
    plans = []
    for index in range(args.sessions):
        group = index % max(1, args.prefix_groups)
        prefix = token_stream(shared, seed=91000 + group)
        body = token_stream(args.body_tokens, seed=31000 + index)
        rng = __import__("random").Random(61000 + index)
        segments = []
        budget = args.gen
        while budget > 0:
            size = min(budget, rng.randrange(args.seg_min, args.seg_max + 1))
            segments.append(size)
            budget -= size
        plans.append(
            {
                "session": index,
                "group": group,
                "prefix": prefix,
                "history": prefix + body,
                "segments": segments,
            }
        )
    return plans


def warm_one(port, args, plan_row, results):
    """Phase 1: put the session's full history in KV through the plain path.

    Every variant warms identically, so the first reasoning turn starts from the
    same context and the warm-up is billed to "knowledge loading", not to the
    loop under test.
    """
    try:
        warm = generate(port, plan_row["history"], 1, logprobs=False)
        warm["class"] = "warm"
        warm["session"] = plan_row["session"]
        results["warm"].append(warm)
    except Exception as exc:  # noqa: BLE001 - record, never mask
        results["errors"].append(
            {"session": plan_row["session"], "phase": "warm", "error": repr(exc)[:300]}
        )


def reason_one(port, args, plan_row, results):
    """Phase 2: the variant's continuation pattern over the warmed history."""
    session_id = None
    history = list(plan_row["history"])
    reason = []
    sent_new = 0
    try:
        want_logprobs = not getattr(args, "no_logprobs", False)
        if args.variant in ("A", "D"):
            out = generate(port, history, args.gen, logprobs=want_logprobs)
            out["class"] = "reason"
            out["session"] = plan_row["session"]
            results["reason"].append(out)
            reason.extend(out["output_ids"])
            history = history + out["output_ids"]
        elif args.variant == "B":
            for segment_index, size in enumerate(plan_row["segments"]):
                out = generate(port, history, size, logprobs=want_logprobs)
                out["class"] = "segment"
                out["session"] = plan_row["session"]
                out["segment"] = segment_index
                results["reason"].append(out)
                reason.extend(out["output_ids"])
                history = history + out["output_ids"]
        elif args.variant == "C":
            # Turn 0 sends the whole history (like B's first segment); every
            # later turn sends no tokens and continues from the server-appended
            # previous output, i.e. the append-only streaming path.
            session_id = open_session(port, 4 * (len(history) + args.gen + 512))
            if session_id is None:
                raise RuntimeError("open_session returned no id")
            for segment_index, size in enumerate(plan_row["segments"]):
                ids = plan_row["history"] if segment_index == 0 else []
                out = generate(port, ids, size, session_id=session_id,
                               logprobs=want_logprobs)
                out["class"] = "stream"
                out["session"] = plan_row["session"]
                out["segment"] = segment_index
                out["sent_tokens"] = len(ids)
                results["reason"].append(out)
                reason.extend(out["output_ids"])
                sent_new += len(ids)
        if args.variant == "D":
            probe_ids = token_stream(args.probe_len, seed=77000 + plan_row["session"])
            probe = score(port, history, probe_ids)
            probe["class"] = "probe"
            probe["session"] = plan_row["session"]
            probe["probe_tokens"] = len(probe_ids)
            results["probe"].append(probe)
        results["streams"].append(
            {
                "session": plan_row["session"],
                "output_ids": reason,
                "segments": len(plan_row["segments"]),
                "sent_new_tokens": sent_new,
            }
        )
    except Exception as exc:  # noqa: BLE001 - record, never mask
        results["errors"].append(
            {"session": plan_row["session"], "phase": "reason",
             "error": repr(exc)[:300]}
        )
    finally:
        if session_id is not None:
            close_session(port, session_id)


def _phase(port, plans, worker, args, results):
    lock = threading.Lock()

    def guarded(plan_row):
        local = {"warm": [], "reason": [], "probe": [], "streams": [], "errors": []}
        # A crash inside a worker thread must land in the evidence, not vanish.
        try:
            worker(port, args, plan_row, local)
        except Exception as exc:  # noqa: BLE001
            local["errors"].append(
                {"session": plan_row["session"], "error": repr(exc)[:300]}
            )
        with lock:
            for key in local:
                results[key].extend(local[key])

    started = time.perf_counter()
    wall_start = time.monotonic()
    threads = [threading.Thread(target=guarded, args=(row,)) for row in plans]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return time.perf_counter() - started, wall_start, time.monotonic()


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
    plans = plan(args)
    results = {"warm": [], "reason": [], "probe": [], "streams": [], "errors": []}

    # Knowledge loading and the loop under test are timed (and reported)
    # separately: a warm-up that prefills 32K of history must not be charged to
    # the continuation pattern being compared.
    warm_wall, warm_start, warm_end = _phase(port, plans, warm_one, args, results)
    if getattr(args, "on_reason_start", None) is not None:
        args.on_reason_start()
    reason_wall, reason_start, reason_end = _phase(port, plans, reason_one, args, results)

    reason = results["reason"]
    generated = sum(item["completion_tokens"] or 0 for item in reason)
    prompt_tokens = sum(item["prompt_tokens"] or 0 for item in reason)
    cached_tokens = sum(item["cached_tokens"] or 0 for item in reason)
    out = {
        "wall_s": round(warm_wall + reason_wall, 2),
        "warm_wall_s": round(warm_wall, 2),
        "reason_wall_s": round(reason_wall, 2),
        # monotonic phase boundaries, so the server's per-forward spans can be
        # attributed to the warm-up or to the loop under test
        "phase_t": {
            "warm_start": warm_start,
            "warm_end": warm_end,
            "reason_start": reason_start,
            "reason_end": reason_end,
        },
        "variant": args.variant,
        "sessions": len(plans),
        "reason_requests": len(reason),
        "reason_generated_tokens": generated,
        "reason_tok_per_s": round(generated / reason_wall, 1) if reason_wall else None,
        "reason_prompt_tokens": prompt_tokens,
        "reason_cached_tokens": cached_tokens,
        "reason_new_prefill_tokens": prompt_tokens - cached_tokens,
        "reason_wall_ms": summarize([item["wall_ms"] for item in reason], 1),
        "warm_requests": len(results["warm"]),
        "warm_wall_ms": summarize([item["wall_ms"] for item in results["warm"]], 1),
        "errors": results["errors"],
        "streams": results["streams"],
        # Per-request detail: the ledgers split first call vs continuation and
        # the correctness comparison needs the per-token logprobs.
        "reason_requests_detail": [
            {
                "session": item.get("session"),
                "segment": item.get("segment"),
                "class": item["class"],
                "prompt_tokens": item.get("prompt_tokens"),
                "cached_tokens": item.get("cached_tokens"),
                "completion_tokens": item.get("completion_tokens"),
                "wall_ms": item.get("wall_ms"),
                "sent_tokens": item.get("sent_tokens"),
                "token_logprobs": item.get("token_logprobs"),
            }
            for item in sorted(
                reason,
                key=lambda i: (i.get("session") or 0, i.get("segment") or 0),
            )
        ],
        "warm_requests_detail": [
            {
                "session": item.get("session"),
                "prompt_tokens": item.get("prompt_tokens"),
                "cached_tokens": item.get("cached_tokens"),
                "wall_ms": item.get("wall_ms"),
            }
            for item in results["warm"]
        ],
    }
    if args.variant == "D":
        probes = results["probe"]
        out["probe"] = {
            "requests": len(probes),
            "probe_tokens": sum(item["probe_tokens"] for item in probes),
            "wall_ms": summarize([item["wall_ms"] for item in probes], 1),
            "logprob_sample": (
                [round(x, 4) for x in probes[0]["token_logprobs"]] if probes else None
            ),
            "prompt_tokens": sum(item["prompt_tokens"] or 0 for item in probes),
            "cached_tokens": sum(item["cached_tokens"] or 0 for item in probes),
            "errors": [item["error"] for item in probes if item.get("error")][:3],
        }
    if args.variant == "C":
        out["stream_sent_new_tokens"] = sum(
            item.get("sent_tokens") or 0 for item in reason
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["A", "B", "C", "D"], required=True)
    parser.add_argument("--port", type=int, default=30900)
    parser.add_argument("--sessions", type=int, default=32)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--shared-frac", type=float, default=0.5)
    parser.add_argument("--prefix-groups", type=int, default=1)
    parser.add_argument("--body-tokens", type=int, default=512)
    parser.add_argument("--gen", type=int, default=480)
    parser.add_argument("--seg-min", type=int, default=32)
    parser.add_argument("--seg-max", type=int, default=84)
    parser.add_argument("--probe-len", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = run(args.port, args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as stream:
        json.dump(result, stream, indent=1)
    print(json.dumps({
        "variant": result["variant"],
        "wall_s": result["wall_s"],
        "tok_per_s": result["reason_tok_per_s"],
        "new_prefill_tokens": result["reason_new_prefill_tokens"],
        "errors": len(result["errors"]),
    }))


if __name__ == "__main__":
    main()
