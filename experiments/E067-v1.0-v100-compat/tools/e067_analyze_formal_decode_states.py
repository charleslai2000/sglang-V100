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
    rid_forward_index = batch_state["forward_batch_rids"].index(rid)
    # Match on the actual Req row present in this specific forward. Forward row
    # ordering can change independently of a sidecar's RID ordering.
    layer_matches = [
        row for row in layer_rows
        if batch_state["req_row"] in row.get("req_pool_indices", [])
    ]
    if len(layer_matches) != 1:
        raise RuntimeError(f"expected one batch prefill layer capture for {rid}; got {len(layer_matches)}")
    row = layer_matches[0]
    batch_slot = row["req_pool_indices"].index(batch_state["req_row"])
    starts, lengths = row["extend_start_loc"], row["extend_seq_lens"]
    token_start, token_len = int(starts[batch_slot]), int(lengths[batch_slot])
    batch = torch.load(row["tensor_file"], map_location="cpu", weights_only=False)
    row_index = int(rid.rsplit("-", 1)[1])
    singleton_rows = read_jsonl(root / f"single-row-{row_index:02d}.prefill-layers.jsonl")
    if len(singleton_rows) != 1:
        raise RuntimeError(f"expected one singleton prefill layer trace for {rid}")
    single_meta = singleton_rows[0]
    single = torch.load(single_meta["tensor_file"], map_location="cpu", weights_only=False)
    batch_conv = batch.get("conv_prefill")
    single_conv = single.get("conv_prefill")
    if batch_conv is None or single_conv is None:
        raise RuntimeError(f"missing prefill conv state capture for {rid}")
    if row["input_ids"][token_start : token_start + token_len] != batch_state["forward_input_token_ids"]:
        raise RuntimeError(f"prefill token identity mismatch for {rid}")
    token_end = token_start + token_len
    conv_diagnosis = {
        "req_row_mapping_verified": True,
        "batch_mamba_slot": int(batch_conv["mamba_indices"][batch_slot]),
        "singleton_mamba_slot": int(single_conv["mamba_indices"][0]),
        "same_mamba_slot_id": int(batch_conv["mamba_indices"][batch_slot])
        == int(single_conv["mamba_indices"][0]),
    }
    for key in ("proj", "output"):
        batch_tensor = batch_conv[key][token_start:token_end]
        single_tensor = single_conv[key]
        conv_diagnosis[f"{key}_equal"] = torch.equal(batch_tensor, single_tensor)
        conv_diagnosis[f"{key}_delta"] = delta(batch_tensor, single_tensor)
    for key in ("initial_state", "final_state"):
        batch_tensor = batch_conv[key][batch_slot : batch_slot + 1]
        single_tensor = single_conv[key]
        conv_diagnosis[f"{key}_equal"] = torch.equal(batch_tensor, single_tensor)
        conv_diagnosis[f"{key}_delta"] = delta(batch_tensor, single_tensor)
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
    output_projection = "model.layers.0.conv.out_proj"
    linear_diagnosis = {}
    if output_projection in batch["components"] and output_projection in single["components"]:
        linear_batch_input = batch["component_inputs"][output_projection][token_start:token_end]
        linear_single_input = single["component_inputs"][output_projection]
        linear_batch_output = batch["components"][output_projection][token_start:token_end]
        linear_single_output = single["components"][output_projection]
        batch_reference = batch["fp32_component_references"][output_projection][token_start:token_end]
        single_reference = single["fp32_component_references"][output_projection]
        linear_diagnosis = {
            "inputs_equal": torch.equal(linear_batch_input, linear_single_input),
            "input_delta": delta(linear_batch_input, linear_single_input),
            "fp16_output_equal": torch.equal(linear_batch_output, linear_single_output),
            "fp16_output_delta": delta(linear_batch_output, linear_single_output),
            "batch_fp32_error": delta(linear_batch_output, batch_reference),
            "singleton_fp32_error": delta(linear_single_output, single_reference),
        }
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
        "forward_batch_rid_index": rid_forward_index,
        "forward_batch_slot": batch_slot,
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
        "conv_prefill_diagnosis": conv_diagnosis,
        "first_layer_out_projection_diagnosis": linear_diagnosis,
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
