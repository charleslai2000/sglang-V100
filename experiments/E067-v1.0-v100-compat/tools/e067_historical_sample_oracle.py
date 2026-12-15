#!/usr/bin/env python3
"""Recompute the two architect-identified archived B/C samples independently."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "experiments/E067-v1.0-v100-compat/evidence/dynamic-ab-c32-t8-2026-12-15"
sys.path.insert(0, str(ROOT / "experiments/E068-e066-v1-migration/tools"))


def main() -> int:
    from e068_teacher_forcing import load_runner, teacher_force

    samples = [
        ("e067-rand-6732401-000", "e067-rand-6732401-000-probe-1", 61),
        ("e067-rand-6732401-003", "e067-rand-6732401-003-probe-9", 225),
    ]
    rows = []
    runner = config = None
    try:
        runner, config = load_runner(29877)
        cache = {}
        for rid, operation_id, after_tokens in samples:
            condition_data = {}
            reference_sequence = None
            for condition in ("B", "C"):
                path = EVIDENCE / f"{condition}-r0/requests/{rid}.json"
                data = json.loads(path.read_text())
                if len(data["response_token_ids"]) != 256:
                    raise RuntimeError(f"{path}: response token count changed")
                plan = data["runtime_test_plan"]
                step = next((x for x in plan if x.get("operation_id") == operation_id), None)
                if step is None or int(step["after_output_tokens"]) != after_tokens:
                    raise RuntimeError(f"{path}: missing/mismatched {operation_id}")
                sequence = (
                    [int(x) for x in data["prompt_token_ids"]]
                    + [int(x) for x in data["response_token_ids"][:after_tokens]]
                    + [int(x) for x in step["token_ids"]]
                )
                if reference_sequence is not None and sequence != reference_sequence:
                    raise RuntimeError(f"B/C history or Probe input mismatch for {rid}")
                reference_sequence = sequence
                if tuple(sequence) not in cache:
                    cache[tuple(sequence)] = teacher_force(
                        runner, config, sequence, rid=f"e067-archive-oracle-{len(cache)}",
                        chunk_size=256,
                    )
                oracle = cache[tuple(sequence)].log_probs[0]
                op_result = next(
                    x for x in data["cognitive_operation_results"]
                    if x["operation_id"] == operation_id
                )
                candidate_ids = [int(x) for x in step["candidate_token_ids"]]
                oracle_scores = [float(oracle[token]) for token in candidate_ids]
                observed_scores = [float(x) for x in op_result["result"]]
                if len(observed_scores) != len(oracle_scores):
                    raise RuntimeError(f"score count mismatch for {condition}/{operation_id}")
                deltas = [abs(a - b) for a, b in zip(observed_scores, oracle_scores)]
                condition_data[condition] = {
                    "archived_scores": observed_scores,
                    "independent_oracle_scores": oracle_scores,
                    "candidate_token_ids": candidate_ids,
                    "absolute_deltas": deltas,
                    "pass_0_02": all(math.isfinite(d) and d <= 0.02 for d in deltas),
                }
            rows.append({"rid": rid, "operation_id": operation_id,
                         "after_output_tokens": after_tokens,
                         "oracle_input_token_ids": reference_sequence,
                         "conditions": condition_data})
    finally:
        if runner is not None:
            runner.token_to_kv_pool_allocator = None
            runner.req_to_token_pool = None
            runner.model = None
            del runner
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    output = ROOT / "experiments/E067-v1.0-v100-compat/evidence/e067-historical-sample-oracle.json"
    output.write_text(json.dumps({"source_scope": "historical diagnostic samples only; archived performance runs remain invalid",
                                  "tolerance": 0.02, "rows": rows}, indent=2))
    print(output.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
