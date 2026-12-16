#!/usr/bin/env python3
"""Recompute first-layer and SequenceScore comparisons from one diagnostic run."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _delta(left: torch.Tensor, right: torch.Tensor) -> dict:
    delta = (left.float() - right.float()).abs()
    return {
        "max_abs": float(delta.max().item()),
        "rms": float(delta.square().mean().sqrt().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_dir
    forwards = [
        row
        for row in read_jsonl(root / "forwards.jsonl")
        if row.get("forward_kind") == "transaction" and row.get("batch_size") == 8
    ]
    if len(forwards) != 1:
        raise RuntimeError(f"expected exactly one transaction batch-8 Forward, got {len(forwards)}")
    forward = forwards[0]
    batch_meta = read_jsonl(root / "batch-layer-tensors.jsonl")
    if len(batch_meta) != 1 or batch_meta[0]["extend_seq_lens"] != forward["extend_seq_lens"]:
        raise RuntimeError("layer capture does not match the actual batch-8 Forward")
    batch = torch.load(batch_meta[0]["tensor_file"], map_location="cpu", weights_only=False)
    row_start = {row["rid"]: int(row["start"]) for row in forward["row_slices"]}
    kv_rows = read_jsonl(root / "kv-prefix-map.jsonl")
    if len(kv_rows) != 8 or any(not row.get("prefix_mapping_identical") for row in kv_rows):
        raise RuntimeError("the eight live/transaction KV prefix mappings are not all identical")
    kv_by_rid = {row["rid"]: row for row in kv_rows}

    mamba_events = [
        row
        for row in read_jsonl(root / "mamba-state-copy.jsonl")
        if row.get("boundary") == "deferred_mamba_cow_content"
    ]
    if len(mamba_events) != 1 or mamba_events[0].get("error"):
        raise RuntimeError("expected one successful deferred Mamba state-copy comparison")
    mamba = mamba_events[0]
    slot_map = dict(zip(mamba["source_virtual_slots"], mamba["destination_virtual_slots"]))
    mamba_by_rid = {}
    for rid, row in kv_by_rid.items():
        source = row.get("main_mamba_slot")
        dest = row.get("transaction_mamba_slot")
        mamba_by_rid[rid] = {
            "source_slot": source,
            "destination_slot": dest,
            "slot_map_match": slot_map.get(source) == dest,
            "conv_states_equal": all(x.get("equal") for x in mamba.get("conv_states", [])),
        }

    oracle = json.loads((root / "streaming-hf-oracle.json").read_text())
    oracle_rows = {row["rid"]: row for row in oracle["rows"]}
    details = {}
    for index in (0, 1, 3):
        rid = f"e067-rand-797366825-{index:03d}"
        singleton_meta = read_jsonl(root / f"single-row-{index:02d}.layers.jsonl")
        if len(singleton_meta) != 1:
            raise RuntimeError(f"expected one singleton layer trace for {rid}")
        singleton = torch.load(
            singleton_meta[0]["tensor_file"], map_location="cpu", weights_only=False
        )
        batch_index = row_start[rid]
        module = "model.layers.0.conv.in_proj"
        batch_input = batch["component_inputs"][module][batch_index].float()
        singleton_input = singleton["component_inputs"][module][0].float()
        batch_projection = batch["components"][module][batch_index].float()
        singleton_projection = singleton["components"][module][0].float()
        batch_ref = batch["fp32_component_references"][module][batch_index].float()
        singleton_ref = singleton["fp32_component_references"][module][0].float()
        batch_error = (batch_projection - batch_ref).abs()
        singleton_error = (singleton_projection - singleton_ref).abs()
        projections = {
            "input_exactly_equal": torch.equal(batch_input, singleton_input),
            "input_max_abs_delta": _delta(batch_input, singleton_input)["max_abs"],
            "fp16_batch_vs_singleton": _delta(batch_projection, singleton_projection),
            "fp32_reference_batch_vs_singleton": _delta(batch_ref, singleton_ref),
            "batch_fp16_vs_fp32_reference": _delta(batch_projection, batch_ref),
            "singleton_fp16_vs_fp32_reference": _delta(singleton_projection, singleton_ref),
            "elements_batch_closer_to_fp32": int((batch_error < singleton_error).sum().item()),
            "elements_singleton_closer_to_fp32": int((singleton_error < batch_error).sum().item()),
            "elements_equal_error_to_fp32": int((singleton_error == batch_error).sum().item()),
            "elements_projection_outputs_differ": int((batch_projection != singleton_projection).sum().item()),
            "projection_elements": batch_projection.numel(),
        }
        component_deltas = {}
        for name in (
            "model.layers.0.conv",
            "model.layers.0.feed_forward",
            "model.layers.0",
        ):
            component_deltas[name] = _delta(
                batch["components"][name][batch_index],
                singleton["components"][name][0],
            )
        layers = []
        for layer in sorted(batch["layers"]):
            layers.append({
                "layer": int(layer),
                **_delta(batch["layers"][layer][batch_index], singleton["layers"][layer][0]),
            })
        batch_kv_path = root / f"batch-formal-kv-{rid}.pt"
        batch_kv = torch.load(batch_kv_path, map_location="cpu", weights_only=False)
        singleton_state = torch.load(
            root / f"single-row-{index:02d}.mamba-state.pt",
            map_location="cpu", weights_only=False,
        )
        mamba_state = {}
        for name in sorted(key for key in singleton_state if key.startswith("conv_")):
            source_slot = int(kv_by_rid[rid]["main_mamba_slot"])
            source_order = mamba["source_virtual_slots"].index(source_slot)
            batch_state = torch.load(
                mamba["state_tensor_file"], map_location="cpu", weights_only=False
            )["source_conv"][0][:, source_order]
            singleton_value = singleton_state[name][:, 0]
            mamba_state[name] = {
                "equal": torch.equal(batch_state, singleton_value),
                **_delta(batch_state, singleton_value),
            }
        kv_deltas = {}
        for name in sorted(batch_kv):
            singleton_name = name
            if singleton_name not in singleton_state:
                raise RuntimeError(f"singleton KV capture missing {singleton_name} for {rid}")
            left, right = batch_kv[name], singleton_state[singleton_name]
            if left.shape != right.shape:
                raise RuntimeError(f"KV shape mismatch {rid} {name}: {left.shape} vs {right.shape}")
            kv_deltas[name] = {
                "equal": torch.equal(left, right),
                **_delta(left, right),
            }
        sdk = json.loads((root / f"clients/{rid}.json").read_text())
        op = next(x for x in sdk["cognitive_operation_results"] if x["operation_id"] == f"{rid}-probe-0")
        details[rid] = {
            "batch_token_start": batch_index,
            "batch_token_ids": forward["row_slices"][next(i for i, r in enumerate(forward["row_slices"]) if r["rid"] == rid)]["token_ids"],
            "singleton_token_ids": singleton_meta[0]["input_ids"],
            "operation_result": op,
            "hf_oracle": {
                "sdk_sequence_logprobs": oracle_rows[rid]["sdk_sequence_logprobs"],
                "hf_stream_sequence_logprobs": oracle_rows[rid]["hf_stream_sequence_logprobs"],
                "absolute_delta": oracle_rows[rid]["sequence_hf_absolute_deltas"],
                "pass": oracle_rows[rid]["sequence_score_pass"],
            },
            "kv_prefix": kv_by_rid[rid],
            "mamba_copy": mamba_by_rid[rid],
            "formal_decode_mamba_state_vs_singleton": mamba_state,
            "formal_decode_kv_vs_singleton": kv_deltas,
            "layer0_in_projection": projections,
            "layer0_component_deltas": component_deltas,
            "layer_deltas": layers,
        }

    report = {
        "run_id": root.name,
        "run_dir": str(root),
        "actual_batch8_forward": {
            "forward_mode": forward.get("forward_mode"),
            "rids": forward.get("rids"),
            "extend_seq_lens": forward.get("extend_seq_lens"),
            "positions": forward.get("positions"),
        },
        "kv_prefix_mapping_equal_for_all_rids": True,
        "mamba_conv_copy_equal": all(
            row.get("equal") for row in mamba.get("conv_states", [])
        ),
        "first_observed_divergence": (
            "LFM3 layer 0 conv.in_proj output: inputs are bitwise identical; "
            "FP16 batch-size shape yields differing projection values. CPU FP32 "
            "linear references are included per process; this identifies a "
            "shape-sensitive projection rounding boundary, not a demonstrated "
            "KV/Mamba copy defect."
        ),
        "rows": details,
    }
    output = args.output or root / "sequence-layer-diagnosis.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "kv_prefix_equal": report["kv_prefix_mapping_equal_for_all_rids"],
        "mamba_conv_equal": report["mamba_conv_copy_equal"],
        "rows": {
            rid: {
                "sequence_score": row["hf_oracle"],
                "first_projection": row["layer0_in_projection"],
                "layer0": row["layer_deltas"][0],
                "final_layer": row["layer_deltas"][-1],
            }
            for rid, row in details.items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
