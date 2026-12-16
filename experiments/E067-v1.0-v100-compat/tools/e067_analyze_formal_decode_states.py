#!/usr/bin/env python3
"""Locate the first prefill/Decode state boundary that differs by batch shape."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def delta(left: torch.Tensor, right: torch.Tensor) -> dict:
    diff = (left.float() - right.float()).abs()
    return {
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "rms": float(diff.square().mean().sqrt()) if diff.numel() else 0.0,
        "different_elements": int((diff != 0).sum()),
        "elements": diff.numel(),
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_state_pair(root: Path, rid: str, phase: str):
    batch_path = root / "formal-state-batch" / f"{rid}-{phase}.pt"
    single_path = root / "formal-state-singleton" / rid / f"{rid}-{phase}.pt"
    if not batch_path.exists() or not single_path.exists():
        return None
    bm = json.loads(batch_path.with_suffix(".pt.json").read_text())
    sm = json.loads(single_path.with_suffix(".pt.json").read_text())
    bt = torch.load(batch_path, map_location="cpu", weights_only=False)
    st = torch.load(single_path, map_location="cpu", weights_only=False)
    common = sorted(set(bt) & set(st))
    metrics = {
        key: {"equal": torch.equal(bt[key], st[key]), **delta(bt[key], st[key])}
        for key in common
    }
    logits_batch = torch.load(bm["next_token_logits_file"], map_location="cpu", weights_only=False).float()
    logits_single = torch.load(sm["next_token_logits_file"], map_location="cpu", weights_only=False).float()
    history_equal = bm["request_history_token_ids"] == sm["request_history_token_ids"]
    # A batched prompt prefill processes every prompt position in one forward,
    # while a singleton stream replay captures only the final position at the
    # same boundary. Compare the boundary and actual input, not representation.
    batch_positions = bm["processed_positions"]
    single_positions = sm["processed_positions"]
    position_equal = (
        bm["prefix_len"] == sm["prefix_len"]
        and bool(batch_positions)
        and bool(single_positions)
        and batch_positions[-1] == single_positions[-1] == bm["prefix_len"] - 1
        and bm["forward_input_token_ids"] == sm["forward_input_token_ids"]
    )
    return {
        "batch_metadata": bm,
        "singleton_metadata": sm,
        "history_equal": history_equal,
        "position_and_input_equal": position_equal,
        "prefix_len_equal": bm["prefix_len"] == sm["prefix_len"],
        "batch_shape": {
            "forward_batch_size": bm["forward_batch_size"],
            "forward_batch_rids": bm["forward_batch_rids"],
            "can_run_graph": bm["can_run_graph"],
        },
        "state_components": metrics,
        "unequal_state_component_count": sum(not row["equal"] for row in metrics.values()),
        "first_unequal_state_components": [
            key for key in sorted(metrics) if not metrics[key]["equal"]
        ][:8],
        "next_token_logits": {
            **delta(logits_batch, logits_single),
            "batch_argmax": int(logits_batch[0].argmax()),
            "singleton_argmax": int(logits_single[0].argmax()),
        },
    }


def prefill_projection(root: Path, rid: str) -> dict:
    batch_state = json.loads(
        (root / "formal-state-batch" / f"{rid}-prefill.pt.json").read_text()
    )
    layer_rows = read_jsonl(root / "batch-prefill-layer-tensors.jsonl")
    req_index = batch_state["forward_batch_rids"].index(rid)
    req_rows = batch_state.get("forward_batch_req_rows")
    if req_rows is None:
        # The request's own physical row is also recorded in its state sidecar.
        req_rows = [None] * len(batch_state["forward_batch_rids"])
        req_rows[req_index] = batch_state["req_row"]
        layer_matches = [
            row for row in layer_rows
            if row.get("req_pool_indices") and len(row["req_pool_indices"]) == len(req_rows)
            and row["req_pool_indices"][req_index] == batch_state["req_row"]
        ]
    else:
        layer_matches = []
    if req_rows is not None and not layer_matches:
        layer_matches = [
            row for row in layer_rows
            if row.get("req_pool_indices") and row["req_pool_indices"][req_index] == batch_state["req_row"]
        ]
    if len(layer_matches) != 1:
        raise RuntimeError(f"expected one batch prefill layer capture for {rid}; got {len(layer_matches)}")
    row = layer_matches[0]
    starts, lengths = row["extend_start_loc"], row["extend_seq_lens"]
    token_start, token_len = int(starts[req_index]), int(lengths[req_index])
    batch = torch.load(row["tensor_file"], map_location="cpu", weights_only=False)
    row_index = int(rid.rsplit("-", 1)[1])
    singleton_rows = read_jsonl(root / f"single-row-{row_index:02d}.prefill-layers.jsonl")
    if len(singleton_rows) != 1:
        raise RuntimeError(f"expected one singleton prefill layer trace for {rid}")
    single_meta = singleton_rows[0]
    single = torch.load(single_meta["tensor_file"], map_location="cpu", weights_only=False)
    module = "model.layers.0.conv.in_proj"
    batch_input = batch["component_inputs"][module][token_start : token_start + token_len]
    single_input = single["component_inputs"][module]
    batch_output = batch["components"][module][token_start : token_start + token_len]
    single_output = single["components"][module]
    fp32_batch = batch["fp32_component_references"][module][token_start : token_start + token_len]
    fp32_single = single["fp32_component_references"][module]
    component_output_deltas = {}
    for name in (
        "model.layers.0.conv",
        "model.layers.0.feed_forward",
        "model.layers.0",
    ):
        if name in batch["components"] and name in single["components"]:
            component_output_deltas[name] = delta(
                batch["components"][name][token_start : token_start + token_len],
                single["components"][name],
            )
    layer_deltas = [
        {
            "layer": int(layer),
            **delta(
                batch["layers"][layer][token_start : token_start + token_len],
                single["layers"][layer],
            ),
        }
        for layer in sorted(batch["layers"])
    ]
    return {
        "forward_batch_size": len(row["extend_seq_lens"]),
        "batch_extend_seq_lens": row["extend_seq_lens"],
        "request_slice": {"start": token_start, "length": token_len},
        "prefill_input_ids_equal": row["input_ids"][token_start : token_start + token_len]
        == single_meta["input_ids"],
        "layer0_projection": {
            "inputs_bitwise_equal": torch.equal(batch_input, single_input),
            "input_delta": delta(batch_input, single_input),
            "fp16_output_delta": delta(batch_output, single_output),
            "fp32_reference_delta": delta(fp32_batch, fp32_single),
            "different_fp16_outputs": int((batch_output != single_output).sum()),
            "fp16_output_elements": batch_output.numel(),
            "batch_fp16_closer_to_fp32_elements": int(
                ((batch_output.float() - fp32_batch.float()).abs()
                 < (single_output.float() - fp32_single.float()).abs()).sum()
            ),
            "singleton_fp16_closer_to_fp32_elements": int(
                ((single_output.float() - fp32_single.float()).abs()
                 < (batch_output.float() - fp32_batch.float()).abs()).sum()
            ),
        },
        "layer0_component_deltas": component_output_deltas,
        "per_layer_output_deltas": layer_deltas,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--rids", default="e067-rand-797366825-000,e067-rand-797366825-001,e067-rand-797366825-003")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_dir
    report = {"run_id": root.name, "rows": {}}
    for rid in args.rids.split(","):
        phases = {}
        for phase in ("prefill", "decode-001", "decode-002"):
            result = load_state_pair(root, rid, phase)
            if result is not None:
                phases[phase] = result
        first = next(
            (phase for phase, value in phases.items()
             if value["history_equal"] and value["position_and_input_equal"]
             and value["unequal_state_component_count"]),
            None,
        )
        report["rows"][rid] = {
            "first_divergent_formal_boundary": first,
            "phase_comparisons": phases,
            "prefill_layer_diagnosis": prefill_projection(root, rid),
        }
    output = args.output or root / "formal-decode-state-diagnosis.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "first_divergent_boundary": {
            rid: row["first_divergent_formal_boundary"]
            for rid, row in report["rows"].items()
        },
        "prefill_layer0_projection": {
            rid: row["prefill_layer_diagnosis"]["layer0_projection"]
            for rid, row in report["rows"].items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
