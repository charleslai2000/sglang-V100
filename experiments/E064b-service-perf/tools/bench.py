"""E064-B: corrected long-context service benchmarks on real warmed contexts.

Construction follows E061 (`experiments/E061-longctx-decode/tools/probe.py`), the
method that was verified there to produce real, physically shared long contexts:

1. ``shared``: prefill the ``ctx * shared_frac`` common prefix once, so later
   requests hit it in the device radix cache.
2. ``history``: ``batch`` requests of the full context length, each the common
   prefix plus a unique suffix; only the suffix is new, and every request's
   ``cached_tokens`` must equal the prefix.
3. measured phases, three workloads here:

   * ``decode``      b32 pure decode: prompt = history + <=1 fresh token, then
                     ``--decode-tokens`` generated tokens (E061's measured case).
     ``warm``        c32 fully warm service: streaming sessions, each turn sends
                     no new input, so every turn is `cached = prompt - 1`.
     ``rotate``      c32 steady rotation: streaming sessions, each turn appends
                     ``--new-min``..``--new-max`` fresh tokens (256-1024).

Per request we record ``prompt_tokens``/``cached_tokens``/``completion_tokens``
and the number of user tokens sent, so the token ledger separates history
recomputation, real new input and effective output instead of inferring them
from a cache hit rate.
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


def token_stream(count, seed):
    """Deterministic, non-cyclic token ids (disjoint segments never alias)."""
    rng = random.Random(seed)
    return [rng.randrange(100, 60000) for _ in range(count)]


_session_trace_lock = threading.Lock()


def _session_trace(event, **fields):
    path = os.environ.get("SGLANG_SESSION_TRACE_FILE")
    if not path:
        return
    record = {"time": time.time(), "event": event, **fields}
    encoded = json.dumps(record, separators=(",", ":")) + "\n"
    with _session_trace_lock, open(path, "a") as output:
        output.write(encoded)
        output.flush()


def post(port, path, payload, timeout=3600):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    session_id = (payload.get("session_params") or {}).get("id")
    trace = path == "/generate" and session_id is not None
    started = time.time()
    if trace:
        _session_trace("http_submit", session_id=session_id, endpoint=path,
                       input_tokens=len(payload.get("input_ids") or []),
                       started=started)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            headers_at = time.time()
            if trace:
                _session_trace("http_headers", session_id=session_id,
                               status=status, elapsed_s=headers_at - started)
            raw = response.read()
            body_at = time.time()
            if trace:
                _session_trace("http_body", session_id=session_id,
                               bytes=len(raw), elapsed_s=body_at - started)
        if not raw:
            if path == "/close_session":
                return None
            raise ValueError(f"empty HTTP response body for {path}")
        try:
            result = json.loads(raw)
        except BaseException as exc:
            if trace:
                _session_trace("json_parse_error", session_id=session_id,
                               error=repr(exc), elapsed_s=time.time() - started)
            raise
        if trace:
            meta = result.get("meta_info", {}) if isinstance(result, dict) else {}
            _session_trace("json_parsed", session_id=session_id,
                           rid=meta.get("id", meta.get("rid")),
                           elapsed_s=time.time() - started)
        return result
    except BaseException as exc:
        if trace:
            _session_trace("http_error", session_id=session_id,
                           error=repr(exc), elapsed_s=time.time() - started)
        raise


def generate(port, ids, max_new, logprobs=False, input_logprobs=False, top_logprobs_num=0, session_id=None, timeout=3600):
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0,
                            "ignore_eos": True},
        "return_logprob": bool(logprobs or input_logprobs),
        "logprob_start_len": 0 if input_logprobs else -1,
        "top_logprobs_num": top_logprobs_num,
        "stream": False,
    }
    if session_id is not None:
        payload["session_params"] = {"id": session_id}
    started = time.perf_counter()
    body = post(port, "/generate", payload, timeout=timeout)
    wall_ms = (time.perf_counter() - started) * 1000.0
    meta = body.get("meta_info", {})
    ids_out = meta.get("output_ids") or body.get("output_ids") or []
    out_logprobs = None
    input_logprob_values = None
    input_top_logprobs = None
    output_top_logprobs = None
    if payload["return_logprob"]:
        out_logprobs = [
            round(float(item[0]), 6)
            for item in (meta.get("output_token_logprobs") or [])
        ]
        if input_logprobs:
            input_logprob_values = [
                None if item is None else round(float(item[0]), 6)
                for item in (meta.get("input_token_logprobs") or [])
            ]
        if payload["top_logprobs_num"]:
            input_top_logprobs = meta.get("input_top_logprobs")
            output_top_logprobs = meta.get("output_top_logprobs")
    return {
        "wall_ms": round(wall_ms, 2),
        "token_logprobs": out_logprobs,
        "input_token_logprobs": input_logprob_values,
        "input_top_logprobs": input_top_logprobs,
        "output_top_logprobs": output_top_logprobs,
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens") or len(ids_out),
        "cached_tokens": (meta.get("cached_tokens_details") or {}).get(
            "cached_tokens", meta.get("cached_tokens")
        ),
        "sent_tokens": len(ids),
        "output_ids": list(ids_out),
    }


def open_session(port, capacity, timeout=600):
    body = post(port, "/open_session",
                {"capacity_of_str_len": int(capacity), "streaming": True},
                timeout=timeout)
    return body if isinstance(body, str) else body.get("session_id")


def close_session(port, session_id):
    _session_trace("close_submit", session_id=session_id)
    try:
        post(port, "/close_session", {"session_id": session_id}, timeout=120)
        _session_trace("close_complete", session_id=session_id)
    except Exception as exc:  # noqa: BLE001 - best effort
        _session_trace("close_error", session_id=session_id, error=repr(exc))
        raise


def summarize(values, digits=2):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), digits),
        "p50": round(statistics.median(values), digits),
        "p90": round(values[int(0.9 * (len(values) - 1))], digits),
        "max": round(values[-1], digits),
    }


def build_contexts(args):
    """E061's construction: one shared prefix per group, unique suffix per row."""
    shared_len = int(args.ctx * args.shared_frac) // args.page * args.page
    unique_len = args.ctx - shared_len
    groups = args.prefix_groups
    per_group = -(-args.batch // groups)
    prefixes = [
        token_stream(shared_len, seed=args.seed + args.ctx * 7 + 1 + g)
        for g in range(groups)
    ]
    suffixes = [
        token_stream(unique_len, seed=args.seed + args.ctx * 7 + 100 + i)
        for i in range(args.batch)
    ]
    row_group = [(i // per_group) if not args.interleave else (i % groups)
                 for i in range(args.batch)]
    return {
        "shared_len": shared_len,
        "unique_len": unique_len,
        "prefixes": prefixes,
        "suffixes": suffixes,
        "row_group": row_group,
        "history": [prefixes[row_group[i]] + suffixes[i] for i in range(args.batch)],
    }


def parallel(fn, count, lock_guard):
    """Run fn(i) for every i concurrently; results are collected by fn."""
    threads = [threading.Thread(target=lock_guard, args=(fn, i)) for i in range(count)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return time.perf_counter() - started


def _guarded(worker, index):
    worker(index)


def warm_shared(port, args, contexts):
    """Prefill each group's common prefix once (the radix hit source)."""
    rows = []
    for group, prefix in enumerate(contexts["prefixes"]):
        tail = token_stream(8, seed=args.seed + 5 + group)
        rows.append(generate(port, prefix + tail, 1))
    return {
        "requests": len(rows),
        "prompt_tokens": sum(row["prompt_tokens"] or 0 for row in rows),
        "wall_ms": summarize([row["wall_ms"] for row in rows]),
    }


def warm_history(port, args, contexts):
    """Prefill every row's history, in waves of `warm_concurrency`.

    The whole batch at once is fine while the pooled prefixes plus one chunk per
    in-flight row stay inside the KV pool. At 32K/50% they do not: the transient
    pushes the pool to the point where published private suffixes are evicted, and
    the measured "pure decode" phase then re-prefills ~11 rows out of 32. Warming
    in waves keeps the transient small, so the steady state under test (32 rows,
    history resident) is actually reached. `--warm-concurrency 0` = one wave.
    """
    rows = [None] * args.batch
    lock = threading.Lock()
    wave = getattr(args, "warm_concurrency", 0) or args.batch
    passes = getattr(args, "warm_passes", 1)
    # A pass is only "settled" once a row's history comes back as a cache hit, so
    # the first pass always reports 0; later passes measure re-submission.
    hit = [False] * args.batch

    def one(index):
        row = generate(
            port,
            contexts["history"][index],
            getattr(args, "history_new_tokens", 1),
            logprobs=getattr(args, "logprobs", False),
            input_logprobs=getattr(args, "input_logprobs", False),
        )
        with lock:
            rows[index] = row
            hit[index] = bool(
                row["cached_tokens"]
                and row["cached_tokens"] >= (row["prompt_tokens"] or 0) - 1
            )

    wall = 0.0
    for attempt in range(passes):
        for start in range(0, args.batch, wave):
            stop = min(start + wave, args.batch)
            indices = list(range(start, stop))
            wall += parallel(
                lambda k: one(indices[k]), len(indices), _guarded
            )
        if all(hit):
            break
    return {
        "requests": args.batch,
        "warm_concurrency": wave,
        "warm_passes_used": attempt + 1,
        "rows_resident": sum(1 for value in hit if value),
        "wall_s": round(wall, 2),
        "prompt_tokens": sum(row["prompt_tokens"] or 0 for row in rows),
        "cached_tokens": sum(row["cached_tokens"] or 0 for row in rows),
        "new_prefill_tokens": sum(
            (row["prompt_tokens"] or 0) - (row["cached_tokens"] or 0) for row in rows
        ),
        "wall_ms": summarize([row["wall_ms"] for row in rows]),
    }


def workload_decode(port, args, contexts):
    """b32 pure decode: one <=1-token extension per row, then decode only."""
    fresh = [
        token_stream(args.decode_fresh, seed=args.seed + args.ctx * 7 + 1000 + i)
        for i in range(args.batch)
    ]
    rows = [None] * args.batch
    lock = threading.Lock()

    def one(index):
        prompt = contexts["history"][index] + fresh[index]
        row = generate(port, prompt, args.decode_tokens,
                       logprobs=getattr(args, "logprobs", False),
                       input_logprobs=getattr(args, "input_logprobs", False),
                       top_logprobs_num=getattr(args, "top_logprobs_num", 0))
        row["row"] = index
        with lock:
            rows[index] = row

    wall = parallel(one, args.batch, _guarded)
    return {"wall_s": round(wall, 2), "rows": rows,
            "fresh_tokens": [len(f) for f in fresh]}


def workload_stream(port, args, contexts, new_tokens_per_turn):
    """c32 service: streaming sessions, one turn per round.

    ``new_tokens_per_turn == 0`` is the fully warm service (every turn inherits
    the whole context and only recomputes the logit token); otherwise each turn
    appends fresh user tokens (steady rotation).
    """
    rows = [None] * args.batch
    lock = threading.Lock()
    turns_per_session = args.turns

    def one(index):
        session_id = open_session(
            port, 4 * (args.ctx + turns_per_session * args.new_max + 1024)
        )
        if session_id is None:
            with lock:
                rows[index] = {"error": "open_session failed"}
            return
        _session_trace("session_opened", session_id=session_id, row=index,
                       turns=turns_per_session, mode=("warm" if new_tokens_per_turn == 0 else "rotate"))
        record = {"row": index, "session_id": session_id, "turns": []}
        rng = random.Random(args.seed + 9000 + index)
        try:
            # A turn that repeats the warmed length exactly makes the server
            # re-run the last chunk (measured: cached 6144 of 8192, not 8192);
            # production turns always carry new user tokens, so turn 0 does too.
            first = contexts["history"][index] + token_stream(
                args.first_turn_tokens, seed=args.seed + 7000 + index
            )
            for turn in range(turns_per_session):
                if turn == 0:
                    ids = first
                elif new_tokens_per_turn == 0:
                    ids = []
                else:
                    count = rng.randrange(args.new_min, args.new_max + 1)
                    ids = token_stream(count, seed=args.seed + index * 1000 + turn)
                _session_trace("turn_submit", session_id=session_id, row=index,
                               turn=turn, input_tokens=len(ids))
                out = generate(port, ids, args.tokens_per_turn,
                               session_id=session_id,
                               logprobs=getattr(args, "logprobs", False))
                out["turn"] = turn
                record["turns"].append(out)
                _session_trace("turn_complete", session_id=session_id, row=index,
                               turn=turn, prompt_tokens=out.get("prompt_tokens"),
                               cached_tokens=out.get("cached_tokens"),
                               completion_tokens=out.get("completion_tokens"))
        except BaseException as exc:
            _session_trace("session_error", session_id=session_id, row=index,
                           completed_turns=len(record["turns"]), error=repr(exc))
            raise
        finally:
            close_session(port, session_id)
        with lock:
            rows[index] = record

    wall = parallel(one, args.batch, _guarded)
    return {"wall_s": round(wall, 2), "rows": rows}


def ledger(rows, expected_fresh=None):
    """Split every request into history recompute / real input / output."""
    turns = []
    for row in rows:
        if row is None or "error" in row:
            continue
        if "turns" in row:
            turns.extend(row["turns"])
        else:
            turns.append(row)
    generated = sum(turn["completion_tokens"] or 0 for turn in turns)
    prompt = sum(turn["prompt_tokens"] or 0 for turn in turns)
    cached = sum(turn["cached_tokens"] or 0 for turn in turns)
    sent = sum(turn["sent_tokens"] for turn in turns)
    # Real new user input is what the client actually sent; everything else that
    # was not cached is history recomputed by the server.
    new_prefill = prompt - cached
    # New input that a correctly cached request still has to prefill: for a
    # streaming turn that is exactly what the client sent; for a pure decode row
    # the client re-sends the whole prompt, so only its fresh tokens count.
    expected = sent if expected_fresh is None else expected_fresh * len(turns)
    recompute = max(new_prefill - expected, 0)
    return {
        "requests": len(turns),
        "generated_tokens": generated,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "cached_fraction": round(cached / max(prompt, 1), 4),
        "sent_user_tokens": sent,
        "new_prefill_tokens": new_prefill,
        "history_recompute_tokens": recompute,
        "context_tokens": summarize([turn["prompt_tokens"] or 0 for turn in turns], 1),
        "completion_tokens": summarize(
            [turn["completion_tokens"] or 0 for turn in turns], 1
        ),
        "wall_ms": summarize([turn["wall_ms"] for turn in turns], 1),
    }


def verify_physical(metrics, args, contexts):
    """Check that the shared prefix is one physical copy, not ``batch`` copies."""
    kv = (metrics.get("sglang:kv_used_tokens") or {}).get("max")
    full = (metrics.get("sglang:full_token_usage") or {}).get("max")
    nominal = args.batch * args.ctx
    shared = contexts["shared_len"]
    physical_if_shared = shared + args.batch * (args.ctx - shared)
    return {
        "kv_used_max": kv,
        "full_usage_max": full,
        "nominal_tokens": nominal,
        "expected_if_shared": physical_if_shared,
        "kv_over_nominal": round(kv / nominal, 3) if kv else None,
        "sharing_ratio": round(1 - (kv or 0) / nominal, 3) if kv else None,
    }
