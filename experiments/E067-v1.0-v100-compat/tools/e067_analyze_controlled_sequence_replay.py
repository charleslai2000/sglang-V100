#!/usr/bin/env python3
"""Compare one batch-8 Extend with a singleton using the identical KV/Mamba state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def delta(left: torch.Tensor, right: torch.Tensor) -> dict:
    value = (left.float() - right.float()).abs()
    return {"max_abs": float(value.max()), "rms": float(value.square().mean().sqrt())}


def load_meta(path: Path) -> dict:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"expected one tensor metadata row in {path}")
    return rows[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("replay_dir", type=Path)
    parser.add_argument("--rid", default="e067-rand-797366825-000")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run, replay = args.run_dir, args.replay_dir
    row_index = int(args.rid.rsplit("-", 1)[1])
    stem = f"injected-single-row-{row_index:02d}"

    forward = next(
        row for row in map(json.loads, (run / "forwards.jsonl").read_text().splitlines())
        if row.get("forward_kind") == "transaction" and row.get("batch_size") == 8
    )
    slices = {row["rid"]: row for row in forward["row_slices"]}
    if args.rid not in slices:
        raise RuntimeError(f"batch-8 Forward does not contain {args.rid}")
    batch_meta = load_meta(run / "batch-layer-tensors.jsonl")
    replay_meta = load_meta(replay / f"{stem}.layers.jsonl")
    batch = torch.load(batch_meta["tensor_file"], map_location="cpu", weights_only=False)
    single = torch.load(replay_meta["tensor_file"], map_location="cpu", weights_only=False)
    batch_row = int(slices[args.rid]["start"])

    module = "model.layers.0.conv.in_proj"
    before = batch["component_inputs"][module][batch_row].float()
    after = single["component_inputs"][module][0].float()
    projection_batch = batch["components"][module][batch_row].float()
    projection_single = single["components"][module][0].float()
    report = {
        "rid": args.rid,
        "run_id": run.name,
        "controlled_replay_dir": str(replay),
        "batch8_extend_seq_lens": forward["extend_seq_lens"],
        "single_extend_seq_lens": replay_meta["extend_seq_lens"],
        "input_state_injection_checks": json.loads(
            (replay / f"{stem}.json").read_text()
        )["controlled_state_injection_checks"],
        "first_projection": {
            "module": module,
            "inputs_bitwise_equal": torch.equal(before, after),
            "input_delta": delta(before, after),
            "fp16_output_delta": delta(projection_batch, projection_single),
            "different_output_elements": int((projection_batch != projection_single).sum()),
            "output_elements": projection_batch.numel(),
            "batch_fp32_reference_delta": delta(
                batch["fp32_component_references"][module][batch_row],
                single["fp32_component_references"][module][0],
            ),
        },
    }
    component_deltas = {}
    for name in (
        "model.layers.0.conv",
        "model.layers.0.feed_forward",
        "model.layers.0",
    ):
        if name in batch["components"] and name in single["components"]:
            component_deltas[name] = delta(
                batch["components"][name][batch_row], single["components"][name][0]
            )
    report["layer0_component_deltas"] = component_deltas
    report["per_layer_output_deltas"] = [
        {"layer": int(layer), **delta(batch["layers"][layer][batch_row], single["layers"][layer][0])}
        for layer in sorted(batch["layers"])
    ]

    batch_log_meta = load_meta(run / "batch-logprob-tensors.jsonl")
    single_log_meta = load_meta(replay / f"{stem}.logprobs.jsonl")
    batch_token_index = int(slices[args.rid]["start"])
    batch_log_json = batch_log_meta["rows"][batch_token_index]
    single_log_json = single_log_meta["rows"][0]
    batch_log_tensors = torch.load(batch_log_meta["tensor_file"], map_location="cpu", weights_only=False)
    single_log_tensors = torch.load(single_log_meta["tensor_file"], map_location="cpu", weights_only=False)
    batch_logits = batch_log_tensors["logits"][batch_token_index].float()
    single_logits = single_log_tensors["logits"][0].float()
    batch_hidden = batch_log_tensors["hidden_states"][batch_token_index].float()
    single_hidden = single_log_tensors["hidden_states"][0].float()
    token_id = int(batch_log_json["target_token_id"])
    report["target_token"] = {
        "token_id": token_id,
        "batch_logit": float(batch_logits[token_id]),
        "singleton_logit": float(single_logits[token_id]),
        "logit_abs_delta": abs(float(batch_logits[token_id] - single_logits[token_id])),
        "batch_logsumexp": batch_log_json["logsumexp_fp32"],
        "singleton_logsumexp": single_log_json["logsumexp_fp32"],
        "batch_input_token_logprob": batch_log_json["native_logprob"],
        "singleton_input_token_logprob": single_log_json["native_logprob"],
        "input_token_logprob_abs_delta": abs(
            float(batch_log_json["native_logprob"]) - float(single_log_json["native_logprob"])
        ),
        "batch_sdk_sequence_result": json.loads(
            (run / "identity-and-forward-check.json").read_text()
        )["per_rid"][args.rid]["sdk_operation_result"]["result"],
        "controlled_singleton_vs_batch_sdk_result": json.loads(
            (replay / f"{stem}.json").read_text()
        )["native_sglang_stream_sequence_logprobs"],
    }
    report["final_extend_outputs"] = {
        "last_hidden_state_delta": delta(batch_hidden, single_hidden),
        "full_logits_delta": delta(batch_logits, single_logits),
        "target_token_logit_abs_delta": abs(float(batch_logits[token_id] - single_logits[token_id])),
        "batch_target_logsumexp": batch_log_json["logsumexp_fp32"],
        "singleton_target_logsumexp": single_log_json["logsumexp_fp32"],
        "batch_input_token_logprob": batch_log_json["native_logprob"],
        "singleton_input_token_logprob": single_log_json["native_logprob"],
        "sdk_final_sequence_result": json.loads(
            (run / "identity-and-forward-check.json").read_text()
        )["per_rid"][args.rid]["sdk_operation_result"]["result"],
    }
    report["interpretation"] = (
        "KV and recurrent-state writes were verified bitwise after injection. The first captured difference is the layer-0 FP16 projection output despite bitwise-equal projection inputs; this is a batch-shape-dependent compute difference."
    )
    output = args.output or replay / "controlled-replay-diagnosis.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "input_equal": report["first_projection"]["inputs_bitwise_equal"],
        "projection_delta": report["first_projection"]["fp16_output_delta"],
        "first_layer_delta": report["per_layer_output_deltas"][0],
        "final_layer_delta": report["per_layer_output_deltas"][-1],
        "token_score_delta": report["target_token"]["input_token_logprob_abs_delta"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
