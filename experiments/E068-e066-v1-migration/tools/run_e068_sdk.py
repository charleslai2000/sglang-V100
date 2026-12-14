#!/usr/bin/env python3
"""Exercise the E066 cognitive chain on v1.0 through one Chat Completions Req.

Adapted from experiments/E066/tools/run_cognitive_runtime_sdk.py: v1.0 returns
SglExt as a pydantic model and exposes unknown choice fields via model_extra.
"""
import argparse
import json
import threading
import time
import uuid
from pathlib import Path

import requests
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[3]


def _choice_extra(choice, name):
    value = getattr(choice, name, None)
    if value is not None:
        return value
    extra = getattr(choice, "model_extra", None) or {}
    return extra.get(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--output", default="/tmp/e066_cognitive_sdk_result.json")
    parser.add_argument("--rid", help="Use a caller-supplied scheduler RID for targeted same-Req probes")
    parser.add_argument("--scenario", choices=("success", "stream", "cancel", "error", "failure", "cancel_phase"), default="success")
    parser.add_argument("--plan-json", help="JSON Cognitive runtime plan override for bounded E066 acceptance cases")
    parser.add_argument("--final-after-output-tokens", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--minimal-prompt", action="store_true", help="Use short deterministic messages for SWA boundary tests")
    parser.add_argument("--user-text", help="Override user message for controlled prompt-length boundary cases")
    parser.add_argument("--rid-file", help="Write the scheduler RID early for an external abort controller")
    parser.add_argument("--barrier-file", help="Wait for a test barrier before submitting concurrent requests")
    parser.add_argument("--ready-file", help="Write this request's readiness marker after reaching the barrier")
    parser.add_argument("--hold-pending-ms", type=int, default=0, help="Keep a real transaction reservation pending for an external Abort")
    parser.add_argument("--admin-api-key", default="m01-local-profiler", help="v1.0 guards /abort_request as an admin control")
    parser.add_argument("--pending-double-abort", action="store_true", help="Abort twice only after this RID owns a live pending transaction")
    parser.add_argument("--abort-after-pending", action="store_true", help="Abort after the first live pending transaction (once or twice)")
    parser.add_argument(
        "--cancel-at",
        choices=("decode", "paused", "prepare", "forward_in_flight", "readout", "commit", "discard", "resume"),
        default="decode",
    )
    parser.add_argument(
        "--failure-point",
        choices=("prepare", "forward", "score_readout", "append_commit", "probe_discard", "decode_resume"),
        default="prepare",
    )
    args = parser.parse_args()
    if args.hold_pending_ms:
        import os

        os.environ["SGLANG_E066_HOLD_PENDING_MS"] = str(args.hold_pending_ms)
    rid = args.rid or f"e066-controller-{uuid.uuid4().hex}"
    if args.rid_file:
        Path(args.rid_file).write_text(rid)
    operation_id = f"e066-plan-{uuid.uuid4().hex}"
    context = {
        "source_system_file": "experiments/prompts/system-01.md",
        "source_user_file": "experiments/prompts/user-01.md",
        "runtime_test_plan": [
            {"after_output_tokens": 2, "mode": "append", "token_ids": [101, 102], "operation_id": "append-1"},
            {"after_output_tokens": 4, "mode": "transient_probe", "token_ids": [103], "candidate_token_ids": [104, 105], "operation_id": "probe-1"},
            {"after_output_tokens": 6, "mode": "sequence_score", "score_kind": "candidate", "token_ids": [108, 109], "candidate_token_ids": [104, 105], "operation_id": "candidate-score-1"},
            {"after_output_tokens": 8, "mode": "sequence_score", "token_ids": [106, 107], "score_positions": [0, 1], "operation_id": "sequence-score-1"},
            {"after_output_tokens": 10, "mode": "append", "token_ids": [110, 111], "operation_id": "append-2"},
        ],
        "final_after_output_tokens": args.final_after_output_tokens,
    }
    if args.plan_json:
        context["runtime_test_plan"] = json.loads(args.plan_json)
    if args.scenario == "error":
        context["runtime_test_plan"][0]["inject_error"] = True
    if args.scenario == "failure":
        step = context["runtime_test_plan"][1 if args.failure_point == "probe_discard" else 0]
        if args.failure_point == "probe_discard":
            step["failure_point"] = args.failure_point
        else:
            step["mode"] = "transient_probe" if args.failure_point == "score_readout" else step["mode"]
            step["failure_point"] = args.failure_point
    if args.scenario == "cancel_phase":
        step = context["runtime_test_plan"][1 if args.cancel_at == "discard" else 0]
        step["cancel_at"] = args.cancel_at
        if args.cancel_at == "discard":
            step["mode"] = "transient_probe"
        if args.cancel_at == "readout":
            step["mode"] = "transient_probe"
        if args.cancel_at == "forward_in_flight":
            step["cancel_after_ms"] = 1
    # Preserve source prompt contents; deterministic system prefill is added by
    # the test-only serving path before the scheduler creates its single Req.
    if args.minimal_prompt:
        system = ""
        user = args.user_text if args.user_text is not None else "x"
    elif args.user_text is not None:
        system = (ROOT / "experiments/prompts/system-01.md").read_text()
        user = args.user_text
    else:
        system = (ROOT / "experiments/prompts/system-01.md").read_text()
        user = (ROOT / "experiments/prompts/user-01.md").read_text()
    if args.barrier_file:
        barrier = Path(args.barrier_file)
        ready = Path(args.ready_file) if args.ready_file else None
        if ready:
            ready.write_text(rid)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline and not barrier.exists():
            time.sleep(0.01)
        if not barrier.exists():
            raise TimeoutError(f"concurrent request barrier timed out for {rid}")
    client = OpenAI(base_url=args.base_url, api_key="not-required", timeout=args.timeout, max_retries=0)
    request_kwargs = dict(
        model="lfm3",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=args.max_tokens,
        temperature=0,
        stream=args.scenario == "stream",
        extra_body={
            **({} if args.scenario == "stream" else {"return_token_ids": True}),
            **({"return_prompt_token_ids": True} if args.plan_json else {}),
            "rid": rid,
            "cognitive_operation": {
                "operation_id": operation_id,
                "output_type": "CognitiveReasoning",
                "output_protocol": "CognitiveOutput",
                "constraint_level": "basic",
                "max_new_tokens": max(128, args.max_tokens),
                "context": context,
            },
        },
    )
    cancellation = None
    if args.scenario in {"cancel", "stream"} or args.pending_double_abort or args.abort_after_pending:
        def cancel_request():
            try:
                if args.pending_double_abort or args.abort_after_pending:
                    tx_path = Path(__import__("os").environ.get("SGLANG_E066_TX_EVIDENCE_FILE", "/tmp/e066_tx_evidence.jsonl"))
                    deadline = time.monotonic() + args.timeout
                    while time.monotonic() < deadline:
                        if tx_path.exists() and any(
                            json.loads(line).get("rid") == rid
                            and json.loads(line).get("decision") == "pending"
                            for line in tx_path.read_text().splitlines()
                            if line.strip()
                        ):
                            break
                        time.sleep(0.02)
                    else:
                        return
                    time.sleep(0.1)
                else:
                    time.sleep(12 if args.scenario == "cancel" else 90)
                abort_url = args.base_url.rsplit("/v1", 1)[0] + "/abort_request"
                abort_headers = {"Authorization": f"Bearer {args.admin_api_key}"}
                requests.post(abort_url, json={"rid": rid}, headers=abort_headers, timeout=10)
                if args.scenario == "cancel" or args.pending_double_abort:
                    time.sleep(0.05)
                    requests.post(abort_url, json={"rid": rid}, headers=abort_headers, timeout=10)
            except Exception:
                pass

        cancellation = threading.Thread(target=cancel_request, daemon=True)
        cancellation.start()
    try:
        response = client.chat.completions.create(**request_kwargs)
    except Exception as exc:
        payload = {"rid": rid, "operation_id": operation_id, "scenario": args.scenario, "error": repr(exc)}
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    sglext_ids = None
    if args.scenario == "cancel":
        cancellation.join(timeout=15)
    elif cancellation is not None:
        cancellation.join(timeout=args.timeout)
    if args.scenario == "stream":
        chunks = list(response)
        content_parts = []
        operation_results = []
        for chunk in chunks:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                content_parts.append(delta)
            results = _choice_extra(chunk.choices[0], "cognitive_operation_results")
            if results:
                operation_results.extend(results)
        payload = {
            "rid": rid,
            "operation_id": operation_id,
            "finish_reason": next((c.choices[0].finish_reason for c in reversed(chunks) if c.choices), None),
            "text": "".join(content_parts),
            "response_count": 1,
            "chunk_count": len(chunks),
            "runtime_test_plan": context["runtime_test_plan"],
            "cognitive_operation_results": operation_results,
        }
        if len(operation_results) != 5:
            raise RuntimeError(f"expected terminal SSE operation results once, got {operation_results!r}")
        if any(token in payload["text"] for token in ("103", "104", "105", "106", "107")):
            raise RuntimeError("internal Probe/Score inputs leaked into SSE content")
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if args.scenario == "success" and not args.plan_json:
        ids = response.choices[0].response_token_ids or []
        sglext = getattr(response, "sglext", None)
        sglext_ids = None
        if sglext is not None:
            output_ids = (
                sglext.get("output_ids")
                if isinstance(sglext, dict)
                else getattr(sglext, "output_ids", None)
            )
            if output_ids:
                sglext_ids = output_ids[0]
        if sglext_ids is None:
            raise RuntimeError("success scenario requires sglext output token IDs")
        if list(ids) != list(sglext_ids):
            raise RuntimeError("response_token_ids diverge from sglext output token IDs")
        usage = response.usage.model_dump() if response.usage else None
        expected_max_tokens = min(
            context["final_after_output_tokens"],
            request_kwargs["max_tokens"],
        )
        usage_consistent = (
            usage is not None
            and usage.get("completion_tokens") == len(ids)
            and len(ids) <= expected_max_tokens
        )
        append_sequences = [
            [101, 102],
            [110, 111],
        ]
        append_positions = []
        for sequence in append_sequences:
            positions = [
                index
                for index in range(len(ids) - len(sequence) + 1)
                if ids[index : index + len(sequence)] == sequence
            ]
            if len(positions) != 1:
                raise RuntimeError(
                    f"expected Append sequence {sequence} exactly once, got {positions}; "
                    f"id_count={len(ids)}"
                )
            append_positions.append(positions[0])
        if append_positions != sorted(append_positions):
            raise RuntimeError(f"Append sequences are out of order: {append_positions}")
        operation_results = _choice_extra(response.choices[0], "cognitive_operation_results")
        expected_results = len(context["runtime_test_plan"])
        if not operation_results or len(operation_results) != expected_results:
            raise RuntimeError(
                f"expected {expected_results} operation results in the final response, "
                f"got {operation_results!r}"
            )
        scored = {item["operation_id"]: item for item in operation_results if item["mode"] in {"transient_probe", "sequence_score"}}
        for operation_id in ("probe-1", "candidate-score-1", "sequence-score-1"):
            item = scored.get(operation_id)
            if item is None or not isinstance(item.get("result"), list) or not item["result"]:
                raise RuntimeError(f"{operation_id} returned no scores: {operation_results!r}")
            if any(not isinstance(value, (int, float)) for value in item["result"]):
                raise RuntimeError(f"{operation_id} returned a non-numeric score: {item!r}")
    if args.scenario in {"error", "failure", "cancel_phase"} and response.choices[0].finish_reason != "abort":
        raise RuntimeError(f"expected operation failure/abort, got {response.choices[0].finish_reason}")
    payload = {
        "rid": rid,
        "operation_id": operation_id,
        "response_id": response.id,
        "finish_reason": response.choices[0].finish_reason,
        "text": response.choices[0].message.content,
        "response_token_ids": response.choices[0].response_token_ids,
        "sglext_output_token_ids": sglext_ids,
        "cognitive_operation_results": _choice_extra(response.choices[0], "cognitive_operation_results"),
        "usage": response.usage.model_dump() if response.usage else None,
        "usage_consistent_with_response_token_ids": (
            response.usage is not None
            and response.usage.completion_tokens == len(response.choices[0].response_token_ids or [])
            and len(response.choices[0].response_token_ids or [])
            <= min(context["final_after_output_tokens"], request_kwargs["max_tokens"])
        ),
        "response_count": 1,
        "runtime_test_plan": context["runtime_test_plan"],
        "final_after_output_tokens": context["final_after_output_tokens"],
        "plan_override": bool(args.plan_json),
        "minimal_prompt": args.minimal_prompt,
        "prompt_token_ids": response.choices[0].prompt_token_ids,
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.scenario == "success" and not payload["usage_consistent_with_response_token_ids"]:
        raise RuntimeError(
            f"response_token_ids length {len(payload['response_token_ids'] or [])} "
            f"disagrees with completion Usage {payload['usage']['completion_tokens'] if payload['usage'] else None} "
            f"or exceeds the effective completion budget "
            f"{min(context['final_after_output_tokens'], request_kwargs['max_tokens'])}"
        )


if __name__ == "__main__":
    main()
