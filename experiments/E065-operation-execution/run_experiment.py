#!/usr/bin/env python3
"""Run frozen E065 input through ordinary, grammar, and grammar+schema chat paths."""
import argparse
import concurrent.futures
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
from sglang.srt.entrypoints.operation_protocol import (  # noqa: E402
    OperationExecuteRequest, build_grammar, parse_and_validate,
)

SYSTEM_PATH = ROOT / "experiments/prompts/system-01.md"
USER_PATH = ROOT / "experiments/prompts/user-01.md"


def post(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status, body = response.status, response.read()
    except urllib.error.HTTPError as e:
        status, body = e.code, e.read()
    wall = (time.perf_counter() - started) * 1000
    try:
        data = json.loads(body)
    except Exception:
        data = {"raw_body": body.decode(errors="replace")}
    return status, data, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--concurrency", type=int, choices=[1, 32], default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", default=str(EXP / "runs.jsonl"))
    args = ap.parse_args()
    system, user = SYSTEM_PATH.read_text(encoding="utf-8"), USER_PATH.read_text(encoding="utf-8")
    prompt_hashes = {"system": hashlib.sha256(system.encode()).hexdigest(), "user": hashlib.sha256(user.encode()).hexdigest()}
    sample = json.loads((EXP / "operations.json").read_text())[0]
    refs = sorted(set(__import__("re").findall(r"FR-[1-9][0-9]*", user)))
    frame_types = {"FR-212": "CognitiveTask", "FR-224": "CognitiveOperation", "FR-225": "CognitiveOperation", "FR-226": "CognitiveOperation", "FR-227": "CognitiveOperation", "FR-228": "CognitiveOperation", "FR-213": "Observation"}
    disclosed_frames = [{"ref": ref, "type": frame_types.get(ref, "Frame"), "elements": {}} for ref in refs]
    req = OperationExecuteRequest(operation_id="frozen-user-01", context={}, output_type=sample["output_type"], root_frame_type=sample["output_type"], frames=disclosed_frames, candidate_frames=refs, allowed_frame_types=sample["allowed_frame_types"])
    basic, schema = build_grammar(req), build_grammar(req, include_schema_constraints=True)
    modes = {"A_ordinary": None, "B_xgrammar_basic": basic, "C_xgrammar_schema": schema}
    outfile = Path(args.out)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for mode, grammar in modes.items():
        def one(index):
            payload = {
                "model": "default", "rid": f"e065-{args.concurrency}-{mode}-{index}",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0, "top_p": 1, "max_completion_tokens": args.max_tokens,
                "repetition_penalty": 1.0,
                "seed": 6500 + index, "n": 1, "tool_choice": "none", "reasoning_effort": "none",
                "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
                "logprobs": True, "top_logprobs": 0, "return_meta_info": True, "return_token_ids": True,
                "return_flat_raw_output_top_logprobs": True, "return_flat_raw_top_logprobs_b64": False,
            }
            if grammar is not None:
                payload["ebnf"] = grammar
            status, response, wall = post(f"http://127.0.0.1:{args.port}/v1/chat/completions", payload, args.timeout)
            choice = (response.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            parse_result = parse_error = None
            try:
                parse_result = parse_and_validate(text, req)
            except Exception as e:
                parse_error = f"{type(e).__name__}: {e}"
            return {"mode": mode, "index": index, "rid": payload["rid"], "status": status,
                    "wall_ms": wall, "finish_reason": choice.get("finish_reason"), "raw_output": text,
                    "output_token_ids": choice.get("response_token_ids"), "token_ids_available": choice.get("response_token_ids") is not None,
                    "logprobs": choice.get("logprobs"), "usage": response.get("usage"),
                    "returned_meta_info": choice.get("meta_info"), "parse_result": parse_result,
                    "parse_error": parse_error, "response": response}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            batch = list(pool.map(one, range(args.runs)))
        for row in batch:
            row.update({"prompt_hashes": prompt_hashes, "grammar_sha256": hashlib.sha256(grammar.encode()).hexdigest() if grammar else None,
                        "grammar_chars": len(grammar) if grammar else 0, "requested_concurrency": args.concurrency})
            records.append(row)
            print(json.dumps({k: row[k] for k in ("mode", "index", "status", "wall_ms", "finish_reason", "parse_error")}, ensure_ascii=False), flush=True)
    with outfile.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {mode: {"n": len(rows := [x for x in records if x["mode"] == mode]),
                      "http_200": sum(x["status"] == 200 for x in rows),
                      "parsed": sum(x["parse_result"] is not None for x in rows),
                      "mean_wall_ms": statistics.fmean(x["wall_ms"] for x in rows) if rows else None}
               for mode in modes}
    print(json.dumps({"summary": summary, "prompt_hashes": prompt_hashes, "out": str(outfile)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
