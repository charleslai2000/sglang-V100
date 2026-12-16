#!/usr/bin/env python3
"""Exercise the real Scheduler/TPWorker/Attention path at SWA boundaries."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
RUNNER = ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"
SERVER = TOOLS / "run_paged_server.sh"
sys.path.insert(0, str(TOOLS))
from e067_dynamic_ab import _gpu_is_idle, _stop_server, _wait_ready  # noqa: E402

TARGET_PREFIXES = [254, 255, 256, 257, 4095, 4096, 4097, 510]
AFTER_OUTPUT = 10


def _user_for_prompt_length(tokenizer, wanted: int) -> str:
    # LFM3 tokenizes each whitespace-separated `a` as one token. Search and
    # verify the exact chat-template length instead of assuming a fixed prefix.
    count = max(1, wanted - 10)
    while True:
        user = " ".join(["a"] * count)
        ids = tokenizer.apply_chat_template(
            [{"role": "system", "content": ""}, {"role": "user", "content": user}],
            tokenize=True,
            add_generation_prompt=True,
        )["input_ids"]
        if len(ids) == wanted:
            return user
        count += 1 if len(ids) < wanted else -1
        if count < 1:
            raise RuntimeError(f"cannot construct prompt length {wanted}")


def main() -> int:
    import argparse
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments/E067-v1.0-v100-compat/evidence/p03-tilelang/r1-boundary")
    parser.add_argument("--port", type=int, default=31769)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-boundary-" + uuid.uuid4().hex[:8]
    out = args.output_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    rids = [f"{run_id}-rid-{i:02d}" for i in range(8)]
    tokenizer = AutoTokenizer.from_pretrained("/var/tmp/lfm3", trust_remote_code=True)
    users = {
        # At the operation boundary the final generated token is still the
        # pending token, so the transaction's prefix ends one token earlier.
        rid: _user_for_prompt_length(tokenizer, prefix - AFTER_OUTPUT + 1)
        for rid, prefix in zip(rids, TARGET_PREFIXES)
    }
    plans = {
        rid: [{
            "after_output_tokens": AFTER_OUTPUT,
            "mode": "sequence_score",
            "token_ids": [101 + i],
            "score_positions": [0],
            "operation_id": f"{rid}-score",
        }]
        for i, rid in enumerate(rids)
    }
    targets = out / "targets.txt"
    targets.write_text("\n".join(rids) + "\n")
    arm = out / "observer-arm"
    arm.touch()
    env = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update({
        "E067_PORT": str(args.port),
        "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64",
        "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8",
        "E067_MAX_WAIT_STEPS": "16",
        "SGLANG_E066_HOLD_PENDING_MS": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E067_LIGHTWEIGHT_EVIDENCE": "0",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(out / "transactions.jsonl"),
        "SGLANG_E067_STAGE_TIMING_FILE": str(out / "micro-extend-stages.jsonl"),
        "SGLANG_E067_TL_DISPATCH_FILE": str(out / "tilelang-dispatch.jsonl"),
        "SGLANG_E067_TL_MAPPING_CHECK": "1",
        "SGLANG_TL_PREFILL": "1",
        "SGLANG_TL_SWA_EXTEND": "1",
        "SGLANG_TL_PREFILL_MICRO_EXTEND_ONLY": "1",
        "SGLANG_TL_DECODE": "0",
        "SGLANG_TL_SHARED_DECODE": "0",
        "E067_BATCH_FORWARD_ARM_FILE": str(arm),
        "E067_BATCH_FORWARD_CAPTURE_FILE": str(out / "batch-forwards.jsonl"),
        "E067_BATCH_FORWARD_TARGET_RIDS_FILE": str(targets),
    })
    proc = None
    clients = []
    try:
        _gpu_is_idle()
        with (out / "server.log").open("w") as log:
            proc = subprocess.Popen(
                [str(SERVER)], cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            _wait_ready(proc, args.port, out / "server.log", 600)
            barrier = out / "submit.barrier"
            for i, rid in enumerate(rids):
                ready = out / f"client-{i:02d}.ready"
                cmd = [
                    str(RUNNER), str(ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"),
                    "--base-url", f"http://127.0.0.1:{args.port}/v1",
                    "--timeout", str(args.timeout), "--output", str(out / f"{rid}.json"),
                    "--scenario", "success", "--plan-json", json.dumps(plans[rid]),
                    "--max-tokens", "12", "--final-after-output-tokens", "12",
                    "--minimal-prompt", "--user-text", users[rid], "--rid", rid,
                    "--barrier-file", str(barrier), "--ready-file", str(ready),
                ]
                log = (out / f"{rid}.client.log").open("w")
                clients.append((rid, ready, subprocess.Popen(
                    cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                ), log))
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline and not all(row[1].exists() for row in clients):
                if any(row[2].poll() is not None for row in clients):
                    raise RuntimeError("a boundary client exited before the barrier")
                time.sleep(0.02)
            if not all(row[1].exists() for row in clients):
                raise TimeoutError("boundary clients did not reach submission barrier")
            barrier.touch()
            for rid, _, child, log in clients:
                code = child.wait(timeout=args.timeout + 60)
                log.close()
                if code:
                    raise RuntimeError(f"boundary client failed: {rid} exit={code}")
    finally:
        for _, _, child, log in clients:
            if child.poll() is None:
                child.terminate()
            if not log.closed:
                log.close()
        if proc is not None:
            _stop_server(proc)
        _gpu_is_idle()

    sdk = {rid: json.loads((out / f"{rid}.json").read_text()) for rid in rids}
    prompt_lengths = {rid: len(row.get("prompt_token_ids") or []) for rid, row in sdk.items()}
    observed = []
    for line in (out / "tilelang-dispatch.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("path") == "tilelang_swa" and event.get("extend_lens") == [2] * 8:
            observed.append(event)
    stages = [json.loads(line) for line in (out / "micro-extend-stages.jsonl").read_text().splitlines() if line.strip()]
    target_stages = [row for row in stages if row.get("batch_size") == 8 and len(row.get("members", [])) == 8]
    found_prefixes = sorted({int(p) for row in observed for p in (row.get("prefix_lens") or [])})
    result = {
        "run_id": run_id,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "output_dir": str(out),
        "fixed_config": {"C": 32, "T": 8, "B": 8, "W": 16, "page_size": 256, "dtype": "float16", "hold_pending_ms": 0},
        "target_prefixes": TARGET_PREFIXES,
        "prompt_lengths": prompt_lengths,
        "prompt_lengths_match_plan": prompt_lengths == {rid: prefix - AFTER_OUTPUT + 1 for rid, prefix in zip(rids, TARGET_PREFIXES)},
        "all_sdk_operations_returned": all(len(row.get("cognitive_operation_results") or []) == 1 for row in sdk.values()),
        "batch8_q_len2_swa_dispatch_events": len(observed),
        "observed_prefixes": found_prefixes,
        "batch8_stage_records": len(target_stages),
        "physical_mapping_checks_passed": sum(event.get("mapping_matches_expected") is True for event in observed),
        "physical_mapping_checks_failed": sum(event.get("mapping_matches_expected") is False for event in observed),
        "passed": (
            prompt_lengths == {rid: prefix - AFTER_OUTPUT + 1 for rid, prefix in zip(rids, TARGET_PREFIXES)}
            and all(len(row.get("cognitive_operation_results") or []) == 1 for row in sdk.values())
            and bool(observed)
            and set(TARGET_PREFIXES).issubset(set(found_prefixes))
            and all(event.get("mapping_matches_expected") is True for event in observed)
            and any(row.get("batch_size") == 8 for row in target_stages)
        ),
    }
    (out / "boundary-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
