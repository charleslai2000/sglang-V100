#!/usr/bin/env python3
"""E068 independent oracle for the cognitive execution chain.

Two checks per recorded decision:

1. Span teacher forcing: a native full prefill of the committed prefix must
   assign the transaction's recorded causal token logprobs to the same tokens.
2. Continuation equivalence: a native full prefill of the committed prefix must
   greedily produce the same continuation the cognitive request produced, so
   the committed KV and recurrent state match a standard prefill.
"""
import argparse
import json
import sys
from pathlib import Path

import requests

SPAN_TOL = 2e-2


def native_generate(
    base_url,
    input_ids,
    max_new_tokens,
    return_logprob=True,
    logprob_start_len=0,
    repetition_penalty=None,
):
    sampling = {
        "max_new_tokens": int(max_new_tokens),
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
    }
    if repetition_penalty is not None:
        sampling["repetition_penalty"] = float(repetition_penalty)
    payload = {
        "input_ids": [int(t) for t in input_ids],
        "sampling_params": sampling,
        "return_logprob": bool(return_logprob),
        "logprob_start_len": int(logprob_start_len),
        "top_logprobs_num": 2,
    }
    resp = requests.post(base_url.rsplit("/v1", 1)[0] + "/generate", json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json()


def align_input_logprobs(prompt, entries, preferred_offset=None):
    """Map prompt position -> (logprob, top1, top2) from the native response."""
    if not entries:
        return {}
    ids = [int(e[1]) for e in entries]
    offset = None
    if preferred_offset is not None and prompt[
        preferred_offset : preferred_offset + len(ids)
    ] == ids:
        # The request pinned logprob_start_len, so a repeated token run earlier in
        # a long prompt cannot be mistaken for the reported span.
        offset = preferred_offset
    for candidate in ([] if offset is not None else range(0, max(1, len(prompt) - len(ids) + 1))):
        if prompt[candidate : candidate + len(ids)] == ids:
            offset = candidate
            break
    if offset is None:
        raise RuntimeError(
            "native input logprobs do not align with the prompt: "
            f"entries={ids[:8]}... prompt={prompt[:8]}..."
        )
    out = {}
    for i, entry in enumerate(entries):
        if entry[0] is None:
            continue
        out[offset + i] = float(entry[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:31700/v1")
    p.add_argument("--result", required=True)
    p.add_argument("--evidence", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-continuation", type=int, default=64)
    p.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="align the native control with the request's actual sampling policy",
    )
    args = p.parse_args()

    result = json.load(open(args.result))
    ids = list(result.get("ids") or result.get("response_token_ids") or [])
    if not ids:
        raise SystemExit("result has no ids")
    rows = [json.loads(line) for line in open(args.evidence) if line.strip()]
    rows = [r for r in rows if r.get("rid") == result["rid"]]
    if not rows:
        raise SystemExit("no evidence rows for rid")

    # Origin tokens are the context before the first generated token; the
    # evidence holds origin + outputs at capture time.
    commit_rows = [r for r in rows if r["decision"] in ("commit", "discard")]
    first = commit_rows[0] if commit_rows else rows[0]
    formal_at_first = list(first["input_token_ids"])
    # input_token_ids at decision time = origin + current output_ids.
    origin_len = len(formal_at_first) - int(first["req_output_ids_len"])
    origin = formal_at_first[:origin_len]
    run_seq = origin + ids
    if formal_at_first != run_seq[: len(formal_at_first)]:
        raise SystemExit(
            "evidence prefix does not match the run's token sequence"
        )

    report = {
        "rid": result["rid"],
        "run_ids": ids,
        "origin_len": origin_len,
        "span_checks": [],
        "continuation_checks": [],
        "errors": [],
    }

    seen = set()
    # A decision's expected continuation runs from its committed KV length to
    # the next decision's pending token (inclusive). Appended tokens live
    # inside a span, so they never enter the expected native decode stream.
    segment_end = {}
    for i, row in enumerate(commit_rows):
        if i + 1 < len(commit_rows):
            segment_end[(row["operation_id"], tuple(row["forward_span"]))] = (
                int(commit_rows[i + 1]["forward_span"][0]) + 1
            )
        else:
            segment_end[(row["operation_id"], tuple(row["forward_span"]))] = len(run_seq)
    for row in commit_rows:
        op = row["operation_id"]
        start, stop = row["forward_span"]
        key = (op, tuple(row["forward_span"]))
        if key in seen:
            continue
        seen.add(key)
        # A discarded Probe/Score forward covers tokens the request never
        # commits; teacher-force the candidate sequence it actually ran.
        oracle_seq = list(row["input_token_ids"])
        if row["decision"] != "commit":
            oracle_seq += [int(t) for t in row.get("append_token_ids") or ()]
        prefix_prompt = oracle_seq[:stop]
        if len(prefix_prompt) != stop:
            report["errors"].append(
                {"operation_id": op, "where": "span", "error": "short candidate sequence"}
            )
            continue
        try:
            native = native_generate(
                args.base_url, prefix_prompt, 0, logprob_start_len=start
            )
            lps = align_input_logprobs(
                prefix_prompt,
                (native.get("meta_info") or {}).get("input_token_logprobs"),
                preferred_offset=start,
            )
            recorded = row.get("span_input_logprobs")
            per_token = []
            if recorded:
                for j, value in enumerate(recorded[:-1]):
                    pos = start + j + 1
                    ref = lps.get(pos)
                    per_token.append(
                        {
                            "token_id": int(prefix_prompt[pos]),
                            "position": pos,
                            "transaction_logprob": float(value),
                            "native_logprob": None if ref is None else float(ref),
                            "delta": None if ref is None else abs(float(value) - float(ref)),
                        }
                    )
            deltas = [t["delta"] for t in per_token if t["delta"] is not None]
            report["span_checks"].append(
                {
                    "operation_id": op,
                    "mode": row["mode"],
                    "span": [start, stop],
                    "tokens": per_token,
                    "max_abs_delta": max(deltas) if deltas else None,
                    "mean_abs_delta": (sum(deltas) / len(deltas)) if deltas else None,
                    "pass": bool(deltas) and max(deltas) <= SPAN_TOL,
                }
            )
        except Exception as exc:  # noqa: BLE001
            report["errors"].append({"operation_id": op, "where": "span", "error": repr(exc)})

        # Continuation from the post-decision committed length.
        committed = int(row["req_kv_committed_len"])
        end = min(segment_end[key], len(run_seq))
        expected = run_seq[committed:end][: args.max_continuation]
        if not expected:
            continue
        try:
            native = native_generate(
                args.base_url,
                run_seq[:committed],
                len(expected),
                return_logprob=True,
                logprob_start_len=max(0, committed - 1),
                repetition_penalty=args.repetition_penalty,
            )
            native_ids = [int(t) for t in native.get("output_ids") or []]
            match = native_ids[: len(expected)] == expected
            details = None
            if not match:
                meta = native.get("meta_info") or {}
                mismatch = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(native_ids, expected))
                        if a != b
                    ),
                    min(len(native_ids), len(expected)),
                )
                details = {
                    "native_ids": native_ids,
                    "expected_ids": expected,
                    "mismatch_index": mismatch,
                    "native_output_logprobs": meta.get("output_token_logprobs"),
                    "native_output_top_logprobs": meta.get("output_top_logprobs"),
                }
            report["continuation_checks"].append(
                {
                    "operation_id": op,
                    "decision": row["decision"],
                    "committed_len": committed,
                    "segment_end": end,
                    "n": len(expected),
                    "match": match,
                    "details": details,
                }
            )
        except Exception as exc:  # noqa: BLE001
            report["errors"].append(
                {"operation_id": op, "where": "continuation", "error": repr(exc)}
            )

    span_ok = all(c["pass"] for c in report["span_checks"]) and bool(report["span_checks"])
    cont_ok = all(c["match"] for c in report["continuation_checks"]) and bool(
        report["continuation_checks"]
    )
    report["span_ok"] = span_ok
    report["continuation_ok"] = cont_ok
    report["verdict"] = "PASS" if span_ok and cont_ok and not report["errors"] else "FAIL"
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in (
        "rid", "verdict", "span_ok", "continuation_ok",
    )}, indent=1))
    for c in report["span_checks"]:
        print(
            f"span {c['operation_id']}: max|d|={c['max_abs_delta']} "
            f"mean|d|={c['mean_abs_delta']} pass={c['pass']}"
        )
    for c in report["continuation_checks"]:
        print(
            f"cont {c['operation_id']} ({c['decision']}): from {c['committed_len']} "
            f"n={c['n']} match={c['match']}"
        )
    if report["errors"]:
        print("errors:", json.dumps(report["errors"], indent=1))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
