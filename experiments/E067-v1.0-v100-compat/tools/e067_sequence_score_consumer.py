#!/usr/bin/env python3
"""Run the reviewed eight-row Probe shape through real SDK SequenceScore."""
from __future__ import annotations

import hashlib
import argparse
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
SOURCE = ROOT / "experiments/E067-v1.0-v100-compat/evidence/candidate-correctness/20261215T203345Z-correct-f1434f91"
sys.path.insert(0, str(TOOLS))
from e067_dynamic_ab import _gpu_is_idle, _stop_server, _wait_ready  # noqa: E402


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--single-row-indices",
        default="0,1,2,3,4,5,6,7",
        help="Original RID indices to replay through singleton SGLang",
    )
    args = parser.parse_args()
    single_row_indices = [int(value) for value in args.single_row_indices.split(",") if value]
    if any(index < 0 or index >= 8 for index in single_row_indices):
        parser.error("single-row indices must be between 0 and 7")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-sequence-score-" + uuid.uuid4().hex[:8]
    out_root = Path(os.environ.get(
        "E067_SEQUENCE_SCORE_OUTPUT_ROOT",
        ROOT / "experiments/E067-v1.0-v100-compat/evidence/sequence-score-consumer",
    ))
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    original_plans_path = SOURCE / "plans.json"
    original_plans = json.loads(original_plans_path.read_text())
    original_clients = {
        path.stem: json.loads(path.read_text())
        for path in sorted((SOURCE / "clients").glob("e067-rand-797366825-*.json"))
    }
    original_rids = list(original_plans)
    if len(original_rids) != 8 or set(original_rids) != set(original_clients):
        raise RuntimeError("reviewed eight-RID source inputs are incomplete or duplicated")
    converted_plans = {}
    for rid in original_rids:
        probe_steps = [step for step in original_plans[rid] if step["mode"] == "transient_probe"]
        if len(probe_steps) != 1:
            raise RuntimeError(f"expected one original Probe per RID, got {rid}: {probe_steps}")
        step = dict(probe_steps[0])
        step["mode"] = "sequence_score"
        step["score_positions"] = [0]
        step.pop("candidate_token_ids", None)
        converted_plans[rid] = [step]
    plans_path = out / "sequence-score-plans.json"
    plans_path.write_text(json.dumps(converted_plans, indent=2) + "\n")
    targets = out / "target-rids.txt"
    targets.write_text("\n".join(original_rids) + "\n")
    arm = out / "observer-armed"
    arm.touch()
    tx = out / "transactions.jsonl"
    kv_prefix_trace = out / "kv-prefix-map.jsonl"
    forwards = out / "forwards.jsonl"
    mamba_state_trace = out / "mamba-state-copy.jsonl"
    mamba_state_tensors = out / "mamba-state-copy-tensors.pt"
    batch_logprob_tensors = out / "batch-logprob-tensors.jsonl"
    batch_layer_tensors = out / "batch-layer-tensors.jsonl"
    batch_prefill_layer_tensors = out / "batch-prefill-layer-tensors.jsonl"
    batch_formal_state_dir = out / "formal-state-batch"
    pool = out / "pool-snapshot.json"
    server_log = out / "server.log"
    seed = 797366825
    port = 31771
    env = dict(os.environ)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    env.update({
        "E067_RUN_ID": run_id,
        "E067_PORT": str(port),
        "E067_MAX_RUNNING_REQUESTS": "32",
        "E067_MAX_MAMBA_CACHE_SIZE": "64",
        "E067_TRANSACTION_CAPACITY": "8",
        "E067_MAX_BATCH_SIZE": "8",
        "E067_MAX_WAIT_STEPS": "16",
        "SGLANG_E066_HOLD_PENDING_MS": "0",
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "1",
        "SGLANG_E066_TX_EVIDENCE_FILE": str(tx),
        "SGLANG_E067_TRACE_KV_PREFIX_FILE": str(kv_prefix_trace),
        "SGLANG_E067_TRACE_KV_TENSORS_FILE": str(out / "batch-formal-kv.pt"),
        "SGLANG_E067_TRACE_KV_LAYER_IDS": "2,4,6,8,10,12,14,16,18,20,22",
        "SGLANG_E067_TRACE_KV_SWA_LAYER_IDS": "4,8,12,16,20",
        "E067_CAPTURE_KV_LAYER_IDS": "2,4,6,8,10,12,14,16,18,20,22",
        "E067_CAPTURE_KV_SWA_LAYER_IDS": "4,8,12,16,20",
        "SGLANG_E068_SCORE_INPUTS_FILE": "/dev/null",
        "E067_BATCH_FORWARD_ARM_FILE": str(arm),
        "E067_BATCH_FORWARD_CAPTURE_FILE": str(forwards),
        "E067_BATCH_FORWARD_TARGET_RIDS_FILE": str(targets),
        "E067_BATCH_FORMAL_STATE_TRACE_DIR": str(batch_formal_state_dir),
        "E067_FORMAL_STATE_TRACE_BOUNDARIES_FILE": str(plans_path),
        "E067_POOL_SNAPSHOT_FILE": str(pool),
        "M01_SESSION_BOUNDARY_TRACE": str(mamba_state_trace),
        "M01_SESSION_BOUNDARY_STATE_TENSORS": str(mamba_state_tensors),
        "E067_CAPTURE_LOGPROB_TENSORS_FILE": str(batch_logprob_tensors),
        "E067_CAPTURE_LAYER_TENSORS_FILE": str(batch_layer_tensors),
        "E067_CAPTURE_PREFILL_LAYER_TENSORS_FILE": str(batch_prefill_layer_tensors),
        "E067_LAYER_TRACE_PREFILL": "1",
    })
    proc = None
    try:
        _gpu_is_idle()
        with server_log.open("w") as log:
            proc = subprocess.Popen(
                [str(SERVER)], cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            _wait_ready(proc, port, server_log, 600)
            client = subprocess.run([
                str(RUNNER), str(TOOLS / "e067_random_probe_load.py"),
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--output-dir", str(out / "clients"), "--requests", "8",
                "--tokens", "32", "--seed", str(seed), "--plans-file", str(plans_path),
                "--timeout", "300",
            ], cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=600)
            (out / "client-run.log").write_text(client.stdout)
            if client.returncode:
                raise RuntimeError(f"SequenceScore SDK clients failed: {client.stdout[-4000:]}")
    except BaseException as exc:
        (out / "invalid.json").write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2) + "\n")
        raise
    finally:
        if proc is not None:
            _stop_server(proc)
        _gpu_is_idle()

    sdk_paths = sorted((out / "clients").glob("e067-rand-*.json"))
    if len(sdk_paths) != 8 or not tx.exists() or not forwards.exists() or not kv_prefix_trace.exists():
        raise RuntimeError("missing current-run SequenceScore SDK, transaction, or Forward evidence")
    sdk_by_rid = {json.loads(path.read_text())["rid"]: json.loads(path.read_text()) for path in sdk_paths}
    client_identity = {}
    for rid in original_rids:
        current = sdk_by_rid[rid]
        old = original_clients[rid]
        old_step = converted_plans[rid][0]
        current_step = next(x for x in current["runtime_test_plan"] if x["operation_id"] == old_step.get("operation_id", f"{rid}-probe-0"))
        current_op = [x for x in current["cognitive_operation_results"] if x["operation_id"] == current_step["operation_id"]]
        client_identity[rid] = {
            "prompt_ids_match": current["prompt_token_ids"] == old["prompt_token_ids"],
            "formal_output_prefix_match": current["response_token_ids"][: int(old_step["after_output_tokens"])]
            == old["response_token_ids"][: int(old_step["after_output_tokens"])],
            "operation_boundary_match": current_step["after_output_tokens"] == old_step["after_output_tokens"],
            "transaction_tokens_match": current_step["token_ids"] == old_step["token_ids"],
            "transaction_length_match": len(current_step["token_ids"]) == len(old_step["token_ids"]),
            "sdk_operation_result": current_op[0] if len(current_op) == 1 else None,
        }

    pending = [row for row in read_jsonl(tx) if row.get("decision") == "pending"]
    transaction_forwards = [row for row in read_jsonl(forwards) if row.get("forward_kind") == "transaction"]
    batch_matches = []
    for forward in transaction_forwards:
        rids = [
            row.get("rid") for row in forward.get("row_slices", [])
            if row.get("rid") in original_rids
        ]
        batch_id = next(
            (row.get("forward_batch_id") for row in pending
             if row.get("rid") in rids),
            None,
        )
        members = [
            (row.get("rid"), row.get("operation_id"))
            for row in pending if row.get("forward_batch_id") == batch_id
        ]
        if len(rids) == 8:
            batch_matches.append({"batch_size": forward["batch_size"], "captured_rids": rids, "members": members, "capture": forward})
    expected_members = {(rid, f"{rid}-probe-0") for rid in original_rids}
    batch_pass = (
        len(batch_matches) == 1
        and batch_matches[0]["batch_size"] == 8
        and set(batch_matches[0]["captured_rids"]) == set(original_rids)
        and set(batch_matches[0]["members"]) == expected_members
    )
    transaction_pass = (
        len(pending) == 8
        and {(row["rid"], row["operation_id"]) for row in pending} == expected_members
        and all(row.get("mode") == "sequence_score" for row in pending)
        and all(len(row.get("candidate_token_ids", [])) == 0 for row in pending)
    )
    kv_prefix_rows = read_jsonl(kv_prefix_trace)
    kv_prefix_pass = (
        len(kv_prefix_rows) == 8
        and {row.get("rid") for row in kv_prefix_rows} == set(original_rids)
        and all(row.get("prefix_mapping_identical") for row in kv_prefix_rows)
    )
    (out / "identity-and-forward-check.json").write_text(json.dumps({
        "run_id": run_id,
        "source_run": str(SOURCE),
        "source_plans_sha256": hashlib.sha256(original_plans_path.read_bytes()).hexdigest(),
        "all_prompt_history_boundary_and_span_identities_match": all(
            all(value[k] for k in ("prompt_ids_match", "formal_output_prefix_match", "operation_boundary_match", "transaction_tokens_match", "transaction_length_match"))
            for value in client_identity.values()
        ),
        "per_rid": client_identity,
        "actual_batch8_sequence_score_forward": batch_pass,
        "actual_sequence_score_transactions": transaction_pass,
        "transaction_prefix_kv_mapping_identical_to_live_req": kv_prefix_pass,
        "kv_prefix_mapping_by_rid": kv_prefix_rows,
        "transaction_forward_batch": batch_matches[0] if batch_matches else None,
        "forward_count": len(transaction_forwards),
    }, indent=2) + "\n")

    oracle = subprocess.run([
        str(RUNNER), str(TOOLS / "e067_streaming_hf_oracle.py"),
        "--capture", str(forwards), "--tx", str(tx),
        "--sdk-results", *map(str, sdk_paths),
        "--model", "/var/tmp/lfm3", "--tolerance", "0.02",
        "--output", str(out / "streaming-hf-oracle.json"),
    ], cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=1800)
    (out / "streaming-hf-oracle.log").write_text(oracle.stdout)

    native_rows = []
    for index in single_row_indices:
        rid = original_rids[index]
        operation_id = f"{rid}-probe-0"
        native_path = out / f"single-row-{index:02d}.json"
        result = subprocess.run([
            str(RUNNER), str(TOOLS / "e067_sglang_stream_oracle.py"),
            "--capture", str(forwards), "--tx", str(tx),
            "--sdk", str(out / "clients" / f"{rid}.json"),
            "--operation-id", operation_id,
            "--runner-port", str(29880 + index), "--tolerance", "0.02",
            "--output", str(native_path),
        ], cwd=ROOT, env={
            **env,
            "E067_CAPTURE_LOGPROB_TENSORS_FILE": str(native_path.with_suffix(".logprobs.jsonl")),
            "E067_CAPTURE_LAYER_TENSORS_FILE": str(native_path.with_suffix(".layers.jsonl")),
            "E067_CAPTURE_PREFILL_LAYER_TENSORS_FILE": str(native_path.with_suffix(".prefill-layers.jsonl")),
            "E067_LAYER_TRACE_PREFILL": "1",
            "E067_LAYER_TRACE_SINGLETON": "1",
            "E067_CAPTURE_SINGLETON_STATE_FILE": str(native_path.with_suffix(".mamba-state.pt")),
            "E067_SINGLETON_FORMAL_STATE_TRACE_DIR": str(
                out / "formal-state-singleton" / rid
            ),
        }, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=900)
        (out / f"single-row-{index:02d}.log").write_text(result.stdout)
        if native_path.exists():
            native_rows.append(json.loads(native_path.read_text()))

    summary = {
        "run_id": run_id,
        "identity_and_forward": str(out / "identity-and-forward-check.json"),
        "identity_pass": all(
            all(value[k] for k in ("prompt_ids_match", "formal_output_prefix_match", "operation_boundary_match", "transaction_tokens_match", "transaction_length_match"))
            for value in client_identity.values()
        ),
        "batch8_sequence_score_pass": batch_pass and transaction_pass,
        "hf_oracle_exit_code": oracle.returncode,
        "hf_oracle": str(out / "streaming-hf-oracle.json"),
        "single_row_result_count": len(native_rows),
        "single_row_indices": single_row_indices,
        "single_row_results": [str(out / f"single-row-{i:02d}.json") for i in single_row_indices],
        "single_row_pass_count": sum(bool(row.get("pass")) for row in native_rows),
        "batch_logprob_tensors": str(batch_logprob_tensors),
        "mamba_state_copy_trace": str(mamba_state_trace),
        "mamba_state_tensors": str(mamba_state_tensors),
        "batch_layer_tensors": str(batch_layer_tensors),
        "kv_prefix_trace": str(kv_prefix_trace),
        "evidence": {"clients": str(out / "clients"), "transactions": str(tx), "forwards": str(forwards), "kv_prefix_map": str(kv_prefix_trace), "server_log": str(server_log)},
    }
    (out / "sequence-score-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if (
        summary["identity_pass"]
        and summary["batch8_sequence_score_pass"]
        and oracle.returncode == 0
        and summary["single_row_result_count"] == len(single_row_indices)
        and summary["single_row_pass_count"] == len(single_row_indices)
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
