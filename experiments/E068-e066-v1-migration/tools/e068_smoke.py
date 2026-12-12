#!/usr/bin/env python3
"""E068 smoke: one chat request with a deterministic cognitive plan."""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import requests
from openai import OpenAI


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:31700/v1")
    p.add_argument("--output", default="/var/tmp/e068-smoke.json")
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--final", type=int, default=24)
    p.add_argument("--plan", default=None)
    p.add_argument("--prompt", choices=("minimal", "files"), default="minimal")
    args = p.parse_args()

    rid = f"e068-smoke-{uuid.uuid4().hex}"
    plan = json.loads(args.plan) if args.plan else [
        {"after_output_tokens": 2, "mode": "append", "token_ids": [101, 102], "operation_id": "append-1"},
        {"after_output_tokens": 4, "mode": "transient_probe", "token_ids": [103], "candidate_token_ids": [104, 105], "operation_id": "probe-1"},
        {"after_output_tokens": 6, "mode": "sequence_score", "score_kind": "candidate", "token_ids": [108, 109], "candidate_token_ids": [104, 105], "operation_id": "candidate-score-1"},
        {"after_output_tokens": 8, "mode": "sequence_score", "token_ids": [106, 107], "score_positions": [0, 1], "operation_id": "sequence-score-1"},
        {"after_output_tokens": 10, "mode": "append", "token_ids": [110, 111], "operation_id": "append-2"},
    ]
    if args.prompt == "files":
        root = Path(__file__).resolve().parents[3]
        system = (root / "experiments/prompts/system-01.md").read_text()
        user = (root / "experiments/prompts/user-01.md").read_text()
    else:
        system, user = "", "x"
    contract = {
        "operation_id": f"e068-plan-{uuid.uuid4().hex}",
        "output_type": "CognitiveReasoning",
        "output_protocol": "CognitiveOutput",
        "constraint_level": "basic",
        "max_new_tokens": max(128, args.max_tokens),
        "context": {
            "runtime_test_plan": plan,
            "final_after_output_tokens": args.final,
        },
    }
    client = OpenAI(base_url=args.base_url, api_key="not-required", timeout=300, max_retries=0)
    started = time.monotonic()
    try:
        resp = client.chat.completions.create(
            model="lfm3",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=args.max_tokens,
            temperature=0,
            extra_body={
                "return_token_ids": True,
                "return_prompt_token_ids": True,
                "return_meta_info": True,
                "rid": rid,
                "cognitive_operation": contract,
            },
        )
    except Exception as exc:  # noqa: BLE001
        payload = {"rid": rid, "error": repr(exc)}
        Path(args.output).write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return 2
    elapsed = time.monotonic() - started
    ids = resp.choices[0].response_token_ids or []
    results = getattr(resp.choices[0], "cognitive_operation_results", None)
    payload = {
        "rid": rid,
        "elapsed_s": round(elapsed, 3),
        "finish_reason": resp.choices[0].finish_reason,
        "ids": ids,
        "id_count": len(ids),
        "text": resp.choices[0].message.content,
        "usage": resp.usage.model_dump() if resp.usage else None,
        "results": results,
        "meta_choices": resp.choices[0].model_dump().get("meta_info", {}) if hasattr(resp.choices[0], "model_dump") else None,
        "sglext_output_ids": (
            getattr(resp, "sglext", None).get("output_ids") if getattr(resp, "sglext", None) else None
        ),
    }
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
