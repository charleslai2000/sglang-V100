#!/usr/bin/env python3
"""Run request-level Micro-Extend against a live c1 SGLang service.

The control route targets an active /generate rid and exercises the same
scheduler-owned request/allocator/model worker objects as normal Decode.
"""
import argparse
import json
import time
import uuid
import threading

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="lfm3")
    parser.add_argument("--prompt", default="Write a short greeting.")
    parser.add_argument("--operations", default="append,transient_probe,sequence_score,append")
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    session = requests.Session()
    health = session.get(base + "/health", timeout=10)
    health.raise_for_status()
    # Start an intentionally long generation so the same resident Req remains
    # available for several transactional operations.
    stream = session.post(
        base + "/generate",
        json={"text": args.prompt, "sampling_params": {"temperature": 0, "min_new_tokens": 8000, "max_new_tokens": 8000, "ignore_eos": True}, "stream": True},
        stream=True,
        timeout=30,
    )
    stream.raise_for_status()
    rid = None
    try:
        for line in stream.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            meta = payload.get("meta_info", {})
            rid = meta.get("id") or meta.get("rid")
            if rid:
                if meta.get("finish_reason") is not None:
                    raise RuntimeError(f"generation finished before Micro-Extend: {meta}")
                # The first streamed chunk can be an empty prefill/status event
                # before the Req has entered the scheduler's live Decode set.
                time.sleep(args.settle_seconds)
                break
        if not rid:
            raise RuntimeError("stream did not expose its request id")
        # Keep the streaming response drained while control operations run; a
        # back-pressured HTTP stream must not influence request lifecycle tests.
        drain = threading.Thread(target=lambda: list(stream.iter_lines(decode_unicode=True)), daemon=True)
        drain.start()
        def op(mode, **kwargs):
            response = session.post(
                base + "/micro-extend",
                json={"rid": rid, "operation_id": uuid.uuid4().hex, "mode": mode, **kwargs},
                timeout=180,
            )
            if response.status_code >= 400:
                try:
                    response_payload = response.json()
                    message = response_payload.get("detail", response_payload.get("message", response_payload))
                except ValueError:
                    message = response.text
                raise RuntimeError(f"{mode}: HTTP {response.status_code}: {message}")
            return response.json()
        payloads = {
            "append": {"token_ids": [11, 12, 13]},
            "transient_probe": {"token_ids": [14, 15]},
            "sequence_score": {"token_ids": [16, 17], "score_positions": [0, 1]},
        }
        results = []
        for mode in args.operations.split(","):
            results.append(op(mode, **payloads[mode]))
        print(json.dumps({"rid": rid, "operations": results}, indent=2))
    finally:
        stream.close()
        if "drain" in locals():
            drain.join(timeout=2)
        try:
            session.post(base + "/abort_request", json={"rid": rid}, timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    main()
