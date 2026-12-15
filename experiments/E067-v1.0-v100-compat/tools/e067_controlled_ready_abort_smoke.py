#!/usr/bin/env python3
"""Abort a request while it is Ready and verify the Decode peer continues."""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import httpx
import requests
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
RUNNER = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SERVER = TOOLS / "run_paged_server.sh"
sys.path.insert(0, str(TOOLS))
from e067_dynamic_ab import _gpu_is_idle, _stop_server, _wait_ready  # noqa: E402


def _paused_requests(session, port):
    response = session.get(f"http://127.0.0.1:{port}/metrics", timeout=2)
    response.raise_for_status()
    for line in response.text.splitlines():
        if line.startswith("sglang:num_paused_reqs"):
            return int(float(line.rsplit(" ", 1)[-1]))
    raise RuntimeError("sglang:num_paused_reqs metric missing")


def main() -> int:
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-readyabort-" + uuid.uuid4().hex[:8]
    out = ROOT / "experiments/E067-v1.0-v100-compat/evidence/candidate-correctness" / run_id
    out.mkdir(parents=True, exist_ok=False)
    port = 31771
    target_rid, peer_rid = f"{run_id}-target", f"{run_id}-decode-peer"
    target_op = f"{target_rid}-probe"
    tx, log_path = out / "transactions.jsonl", out / "server.log"
    env = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update({
        "E067_PORT": str(port), "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64", "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8", "E067_MAX_WAIT_STEPS": "16",
        "SGLANG_E066_HOLD_PENDING_MS": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(tx),
        "SGLANG_E068_SCORE_INPUTS_FILE": "/dev/null",
        "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "1",
    })
    session = requests.Session()
    session.trust_env = False
    proc = None
    abort_sent_at = None
    paused_before_abort = None
    try:
        _gpu_is_idle()
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                [str(SERVER)], cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            _wait_ready(proc, port, log_path, 600)
            base_url = f"http://127.0.0.1:{port}/v1"
            client = OpenAI(
                base_url=base_url, api_key="not-required", timeout=300,
                max_retries=0, http_client=httpx.Client(trust_env=False, timeout=300),
            )
            gate = threading.Event()

            def request(rid, *, cognitive):
                gate.wait()
                extra = {"rid": rid, "return_token_ids": True, "return_prompt_token_ids": True}
                if cognitive:
                    plan = [{
                        "after_output_tokens": 2, "mode": "transient_probe",
                        "token_ids": [103], "candidate_token_ids": [104, 105],
                        "operation_id": target_op,
                    }]
                    extra["cognitive_operation"] = {
                        "operation_id": f"{target_rid}-runtime",
                        "output_type": "CognitiveReasoning",
                        "output_protocol": "CognitiveOutput",
                        "constraint_level": "basic", "max_new_tokens": 32,
                        "context": {
                            "source_system_file": "experiments/prompts/system-01.md",
                            "source_user_file": "experiments/prompts/user-01.md",
                            "runtime_test_plan": plan, "final_after_output_tokens": 32,
                        },
                    }
                response = client.chat.completions.create(
                    model="lfm3",
                    messages=[{"role": "system", "content": ""},
                              {"role": "user", "content": f"ready abort {rid}"}],
                    max_tokens=32, temperature=0, stream=False, extra_body=extra,
                )
                choice = response.choices[0]
                return {
                    "rid": rid, "finish_reason": choice.finish_reason,
                    "output_token_ids": list(choice.response_token_ids or []),
                    "operation_results": getattr(choice, "cognitive_operation_results", None)
                    or (getattr(choice, "model_extra", None) or {}).get("cognitive_operation_results"),
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(request, target_rid, cognitive=True),
                    pool.submit(request, peer_rid, cognitive=False),
                ]
                gate.set()
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    events = [json.loads(x) for x in tx.read_text().splitlines()] if tx.exists() else []
                    if any(e.get("rid") == target_rid and e.get("decision") == "pending" for e in events):
                        raise RuntimeError("target reached Pending before the Ready Abort was issued")
                    paused = _paused_requests(session, port)
                    if paused >= 1:
                        paused_before_abort = paused
                        result = session.post(
                            f"http://127.0.0.1:{port}/abort_request",
                            headers={"Authorization": "Bearer m01-local-profiler"},
                            json={"rid": target_rid}, timeout=10,
                        )
                        result.raise_for_status()
                        abort_sent_at = time.monotonic()
                        break
                    time.sleep(0.01)
                if abort_sent_at is None:
                    raise RuntimeError("did not observe a paused Ready request before timeout")
                results = [future.result(timeout=300) for future in futures]
            metric_names = (
                "sglang:token_usage{", "sglang:full_token_usage{",
                "sglang:window_token_usage{", "sglang:swa_token_usage{",
                "sglang:mamba_usage{",
            )
            idle_metrics = {}
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                metrics = session.get(f"http://127.0.0.1:{port}/metrics", timeout=5).text
                idle_metrics = {
                    line.split("{", 1)[0] + "{": float(line.rsplit(" ", 1)[-1]) == 0.0
                    for line in metrics.splitlines()
                    if line.startswith(metric_names)
                }
                if len(idle_metrics) >= len(metric_names) and all(idle_metrics.values()):
                    break
                time.sleep(0.2)
            (out / "responses.json").write_text(json.dumps(results, indent=2))
            client.close()
    except BaseException as exc:
        (out / "invalid.json").write_text(json.dumps({"run_id": run_id, "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        raise
    finally:
        if proc is not None:
            _stop_server(proc)
        _gpu_is_idle()
        session.close()

    by_rid = {row["rid"]: row for row in results}
    events = [json.loads(x) for x in tx.read_text().splitlines()] if tx.exists() else []
    target_events = [e for e in events if e.get("rid") == target_rid]
    passed = (
        paused_before_abort is not None
        and by_rid[target_rid]["finish_reason"] == "abort"
        and not by_rid[target_rid]["output_token_ids"]
        and not target_events
        and by_rid[peer_rid]["finish_reason"] == "length"
        and len(by_rid[peer_rid]["output_token_ids"]) == 32
        and len(idle_metrics) >= 5
        and all(idle_metrics.values())
    )
    report = {
        "run_id": run_id, "paused_requests_before_abort": paused_before_abort,
        "abort_sent_monotonic": abort_sent_at, "target_rid": target_rid,
        "peer_rid": peer_rid, "target_transaction_events": target_events,
        "responses": results, "strict_idle_metrics_zero": idle_metrics,
        "passed": passed,
        "server_log": str(log_path), "transactions": str(tx),
    }
    (out / "ready-abort-check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
