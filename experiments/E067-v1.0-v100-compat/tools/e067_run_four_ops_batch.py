#!/usr/bin/env python3
"""Run two identical four-operation plans concurrently and verify one result per RID/operation."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SDK = ROOT / "experiments/E068-e066-v1-migration/tools/run_e068_sdk.py"
OUTPUT = Path(os.environ.get("E067_OUTPUT_DIR", "/data/tmp/e067-four-ops"))
OUTPUT.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("E067_PORT", "31777"))
BARRIER = OUTPUT / "submit.barrier"
BARRIER.unlink(missing_ok=True)
TARGETS = Path(os.environ.get("E067_BATCH_FORWARD_TARGET_RIDS_FILE", "/var/tmp/e067-batch-target-rids.txt"))
ARM = Path(os.environ.get("E067_BATCH_FORWARD_ARM_FILE", "/var/tmp/e067-arm"))
CAPTURE = Path(os.environ.get("E067_BATCH_FORWARD_CAPTURE_FILE", "/var/tmp/e067-batch-forward.jsonl"))
DECODE_DIR = Path(os.environ.get("E067_BATCH_DECODE_CAPTURE_DIR", "/var/tmp/e067-batch-decodes"))
RID2_USER_TEXT = "hello"


def start(index, *, plan=None, max_tokens=20, final_tokens=20, scenario="success", extra_args=()):
    rid_name = f"rid{index}"
    plan = plan if plan is not None else [
        {"after_output_tokens": 2, "mode": "append", "token_ids": [101, 102], "operation_id": f"{rid_name}-append"},
        {"after_output_tokens": 4, "mode": "transient_probe", "token_ids": [103], "candidate_token_ids": [104, 105], "operation_id": f"{rid_name}-probe"},
        {"after_output_tokens": 6, "mode": "sequence_score", "score_kind": "candidate", "token_ids": [108, 109], "candidate_token_ids": [104, 105], "operation_id": f"{rid_name}-candidate"},
        {"after_output_tokens": 8, "mode": "sequence_score", "token_ids": [106, 107], "score_positions": [0, 1], "operation_id": f"{rid_name}-sequence"},
    ]
    result = OUTPUT / f"{rid_name}.json"
    cmd = [str(ROOT / "experiments/M01-v100-v100-compat/tools/run_isolated.sh"), str(SDK),
           "--base-url", f"http://127.0.0.1:{PORT}/v1", "--timeout", "300",
           "--output", str(result), "--scenario", "success", "--plan-json", json.dumps(plan),
           "--max-tokens", str(max_tokens), "--final-after-output-tokens", str(final_tokens),
           "--minimal-prompt", "--barrier-file", str(BARRIER),
           "--ready-file", str(OUTPUT / f"{rid_name}.ready"), *extra_args]
    if index == 2:
        cmd += ["--user-text", RID2_USER_TEXT]
    if os.environ.get("E067_PENDING_HOLD_MS"):
        cmd += ["--hold-pending-ms", os.environ["E067_PENDING_HOLD_MS"]]
    return subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


PLANS = {
    1: [
        {"after_output_tokens": 2, "mode": "append", "token_ids": [101, 102], "operation_id": "rid1-append"},
        {"after_output_tokens": 4, "mode": "transient_probe", "token_ids": [103], "candidate_token_ids": [104, 105], "operation_id": "rid1-probe"},
        {"after_output_tokens": 6, "mode": "sequence_score", "score_kind": "candidate", "token_ids": [108, 109], "candidate_token_ids": [104, 105], "operation_id": "rid1-candidate"},
        {"after_output_tokens": 8, "mode": "sequence_score", "token_ids": [106, 107], "score_positions": [0, 1], "operation_id": "rid1-sequence"},
    ],
    2: [
        {"after_output_tokens": 2, "mode": "append", "token_ids": [201, 202, 203], "operation_id": "rid2-append"},
        {"after_output_tokens": 4, "mode": "transient_probe", "token_ids": [211, 212], "candidate_token_ids": [221, 222], "operation_id": "rid2-probe"},
        {"after_output_tokens": 6, "mode": "sequence_score", "score_kind": "candidate", "token_ids": [231, 232, 233], "candidate_token_ids": [241, 242], "operation_id": "rid2-candidate"},
        {"after_output_tokens": 8, "mode": "sequence_score", "token_ids": [251, 252, 253], "score_positions": [0, 1], "operation_id": "rid2-sequence"},
    ],
}

# Validate and summarize the already-existing run2 responses by the composite identity
# rather than response index. The live rerun below uses one shared plan, therefore
# unique operation IDs must be scoped by RID as the SDK does.

plan_mode = os.environ.get("E067_PLAN_MODE", "four_ops")
phase1 = int(os.environ.get("E067_RID1_PHASE", "8"))
phase2 = int(os.environ.get("E067_RID2_PHASE", "24"))
final_tokens = int(os.environ.get("E067_FINAL_TOKENS", "64"))
max_tokens = int(os.environ.get("E067_MAX_TOKENS", "64"))
procs = []
for i in (1, 2):
    if plan_mode == "staggered_probe":
        phase = phase1 if i == 1 else phase2
        rid_plan = [
            {"after_output_tokens": boundary, "mode": "transient_probe", "token_ids": [103],
             "candidate_token_ids": [104, 105], "operation_id": f"rid{i}-probe-{boundary}"}
            for boundary in range(phase, final_tokens, 32)
        ]
    elif plan_mode in {"batch_failure", "batch_abort"}:
        template = PLANS[i][1]
        rid_plan = [{
            "after_output_tokens": int(os.environ.get("E067_FAIL_TRIGGER", "2")),
            "mode": "transient_probe",
            "token_ids": list(template["token_ids"]) if i == 2 else [103],
            "candidate_token_ids": [221, 222] if i == 2 else [104, 105],
            "operation_id": f"rid{i}-probe",
            **({"failure_point": "score_readout"} if plan_mode == "batch_failure" and i == int(os.environ.get("E067_FAIL_RID", "1")) else {}),
        }]
    else:
        rid_plan = [dict(step) for step in PLANS[i]]
    abort_args = ("--abort-after-pending",) if plan_mode == "batch_abort" and i == int(os.environ.get("E067_FAIL_RID", "1")) else ()
    is_injected_failure = (
        plan_mode == "batch_failure"
        and i == int(os.environ.get("E067_FAIL_RID", "1"))
    )
    failure_args = ("--failure-point", "score_readout") if is_injected_failure else ()
    procs.append(start(
        i,
        plan=rid_plan,
        final_tokens=final_tokens,
        max_tokens=max_tokens,
        scenario="failure" if is_injected_failure else "success",
        extra_args=(*failure_args, *abort_args),
    ))
deadline = time.monotonic() + 120
ready_files = [OUTPUT / f"rid{i}.ready" for i in (1, 2)]
while time.monotonic() < deadline and not all(p.exists() for p in ready_files):
    if any(p.poll() is not None for p in procs):
        break
    time.sleep(.05)
ready = all(p.exists() for p in ready_files)
if not ready:
    BARRIER.write_text("release")
    for p in procs:
        out, _ = p.communicate(timeout=360)
        print(out, flush=True)
    raise RuntimeError("both concurrent SDK RIDs did not reach the barrier")
time.sleep(.25)
rids = [p.read_text().strip() for p in ready_files]
TARGETS.parent.mkdir(parents=True, exist_ok=True)
TARGETS.write_text("\n".join(rids) + "\n")
CAPTURE.unlink(missing_ok=True)
DECODE_DIR.mkdir(parents=True, exist_ok=True)
for rid in rids:
    (DECODE_DIR / f"{rid}.json").unlink(missing_ok=True)
    (DECODE_DIR / f"{rid}.logits.pt").unlink(missing_ok=True)
if plan_mode == "batch_failure":
    for rid_file in (OUTPUT / "rid1.json", OUTPUT / "rid2.json"):
        rid_file.unlink(missing_ok=True)
ARM.touch()
BARRIER.write_text("release")
for p in procs:
    out, _ = p.communicate(timeout=360)
    print(out, flush=True)
if any(p.returncode for p in procs):
    raise SystemExit(1)
plan_mode = os.environ.get("E067_PLAN_MODE", "four_ops")
if plan_mode in {"batch_failure", "batch_abort"}:
    failure_index = int(os.environ.get("E067_FAIL_RID", "1"))
    failed_index = failure_index - 1
    peer_index = 2 - failure_index
    results = [json.loads((OUTPUT / f"rid{i}.json").read_text()) for i in (1, 2)]
    failed = results[failed_index]
    peer = results[peer_index]
    if failed.get("finish_reason") != "abort" or peer.get("finish_reason") != "length":
        raise RuntimeError(f"batch failure isolation failed: {results}")
    if failed.get("response_token_ids") or failed.get("cognitive_operation_results"):
        raise RuntimeError(f"failed RID continued or produced results: {failed}")
    if [x.get("operation_id") for x in peer.get("cognitive_operation_results", [])] != [f"rid{peer_index + 1}-probe"]:
        raise RuntimeError(f"unfailed peer operation result mismatch: {peer}")
    capture_rows = [json.loads(line) for line in CAPTURE.read_text().splitlines() if line.strip()]
    grouped_rows = [
        row for row in capture_rows
        if row.get("forward_kind") == "transaction"
        and row.get("batch_size") == 2
        and set(row.get("rids", ())) == set(rids)
    ]
    if not grouped_rows:
        raise RuntimeError(f"injected failure test did not exercise one batch forward: {capture_rows}")
    peer_capture_path = DECODE_DIR / f"{rids[peer_index]}.json"
    failed_capture_path = DECODE_DIR / f"{rids[failed_index]}.json"
    if not peer_capture_path.exists() or failed_capture_path.exists():
        raise RuntimeError(
            f"decode capture isolation failed: peer={peer_capture_path.exists()} failed={failed_capture_path.exists()}"
        )
    peer_capture = json.loads(peer_capture_path.read_text())
    if (
        not peer_capture.get("is_decode")
        or peer_capture.get("runtime_phase_at_observer") != "DECODE"
        or int(peer_capture.get("operation_seq_at_observer", 0)) < 1
        or peer_capture.get("pending_token_id") != int(peer_capture.get("output_ids", [])[-1])
    ):
        raise RuntimeError(f"peer resumed Decode capture is invalid: {peer_capture}")
    report = {
        "plan_mode": plan_mode,
        "failed_rid": failed["rid"],
        "peer_rid": peer["rid"],
        "failed_finish": failed.get("finish_reason"),
        "failed_response_token_ids": failed.get("response_token_ids"),
        "failed_operation_results": failed.get("cognitive_operation_results"),
        "peer_finish": peer.get("finish_reason"),
        "peer_response_token_count": len(peer.get("response_token_ids") or []),
        "peer_operation_results": peer.get("cognitive_operation_results"),
        "grouped_forward_count": len(grouped_rows),
        "capture": str(CAPTURE),
        "decode_capture_dir": str(DECODE_DIR),
        "failed_decode_capture_exists": failed_capture_path.exists(),
        "peer_decode_capture": str(peer_capture_path),
        "peer_decode_runtime_phase": peer_capture.get("runtime_phase_at_observer"),
        "peer_decode_operation_seq": peer_capture.get("operation_seq_at_observer"),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(0)
expected_suffixes = ("append", "probe", "candidate", "sequence")
summary = []
results_by_index = {}
for i in (1, 2):
    item = json.loads((OUTPUT / f"rid{i}.json").read_text())
    results_by_index[i] = item
    if item.get("finish_reason") != "length" or not item.get("usage_consistent_with_response_token_ids"):
        raise RuntimeError(f"invalid SDK response for RID {i}: {item}")
    ops = item.get("cognitive_operation_results") or []
    expected = [f"rid{i}-{suffix}" for suffix in expected_suffixes]
    observed = [op.get("operation_id") for op in ops]
    if observed != expected or len(set(observed)) != len(expected):
        raise RuntimeError(f"(RID, operation_id) result mapping invalid for RID {i}: {ops}")
    by_id = {op["operation_id"]: op for op in ops}
    if by_id[f"rid{i}-append"].get("result") is not None:
        raise RuntimeError(f"Append must not return score payload: {ops}")
    for suffix in expected_suffixes[1:]:
        scores = by_id[f"rid{i}-{suffix}"].get("result")
        if not isinstance(scores, list) or len(scores) != 2 or not all(isinstance(x, (int, float)) for x in scores):
            raise RuntimeError(f"score operation {suffix} returned malformed result: {ops}")
    capture_path = DECODE_DIR / f"{item['rid']}.json"
    if not capture_path.exists():
        raise RuntimeError(f"missing resumed Decode capture for {item['rid']}: {capture_path}")
    capture = json.loads(capture_path.read_text())
    capture_output_ids = [int(x) for x in capture.get("output_ids", [])]
    if (
        not capture.get("is_decode")
        or capture.get("runtime_phase_at_observer") != "DECODE"
        or int(capture.get("operation_seq_at_observer", 0)) != 1
        or capture.get("forward_input_ids") != [capture.get("pending_token_id")]
        or capture.get("pending_token_id") != (capture_output_ids[-1] if capture_output_ids else None)
        or capture_output_ids
        != [int(x) for x in item["response_token_ids"][: len(capture_output_ids)]]
    ):
        raise RuntimeError(f"resumed Decode capture invalid for RID {i}: {capture}")
    summary.append({"rid": item["rid"], "operation_ids": observed,
                    "response_token_ids": item["response_token_ids"],
                    "prompt_token_ids": item["prompt_token_ids"],
                    "prompt_token_count": len(item["prompt_token_ids"]),
                    "finish_reason": item["finish_reason"], "usage_consistent": True,
                    "scores": {op["operation_id"]: op["result"] for op in ops if op["mode"] != "append"},
                    "decode_capture": str(capture_path),
                    "decode_capture_operation_seq": capture.get("operation_seq_at_observer")})
if results_by_index[1]["prompt_token_ids"] == results_by_index[2]["prompt_token_ids"]:
    raise RuntimeError("two RIDs must use distinct input histories")
capture_rows = [json.loads(line) for line in CAPTURE.read_text().splitlines() if line.strip()]
transaction_rows = [
    row for row in capture_rows
    if row.get("forward_kind") == "transaction"
    and set(row.get("rids", ())).intersection(rids)
]
if len(transaction_rows) != 4 or any(
    row.get("batch_size") != 2 or set(row.get("rids", ())) != set(rids)
    for row in transaction_rows
):
    raise RuntimeError(f"expected four grouped transaction forwards: {transaction_rows}")
report = {
    "ready": ready,
    "rids": rids,
    "distinct_prompt_histories": True,
    "prompt_token_counts": [len(results_by_index[i]["prompt_token_ids"]) for i in (1, 2)],
    "transaction_forward_count": len(transaction_rows),
    "transaction_forward_batch_sizes": [row.get("batch_size") for row in transaction_rows],
    "transaction_forward_token_spans": [
        [row.get("input_token_ids", [])[s:e] for s, e in zip(
            row.get("extend_start_loc", []),
            [s + l for s, l in zip(row.get("extend_start_loc", []), row.get("extend_seq_lens", []))],
        )]
        for row in transaction_rows
    ],
    "decode_capture_dir": str(DECODE_DIR),
    "results": summary,
}
(OUTPUT / "summary.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
