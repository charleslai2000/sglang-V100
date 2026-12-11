#!/usr/bin/env python3
"""FP32 oracle over captured production Attention tensors (E061 adjudication).

Reads the targeted `.pt` captures produced by tools/targeted_attention_probe,
recomputes GQA attention from the exact production K/V, and emits a compact
JSON summary. The `.pt` files hold full 16K KV pools and stay out of git;
their SHA-256 plus the measured errors are what the repository records.

Usage:
  run_isolated.sh tools/attention_capture_oracle.py \
      --out evidence/m01-e061-attention-oracle-summary.json
"""
import argparse
import hashlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
M01 = os.path.abspath(os.path.join(HERE, ".."))


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def oracle(record):
    q = record["q"].float()
    k = record["k"].float()
    v = record["v"].float()
    o = record["o"].float()
    heads, kv_heads = q.shape[0], k.shape[1]
    group = heads // kv_heads
    head_map = torch.arange(heads, device=k.device) // group
    keys = k[:, head_map, :].permute(1, 0, 2)
    values = v[:, head_map, :].permute(1, 0, 2)
    scores = torch.einsum("hd,htd->ht", q, keys) * float(record["scale"])
    reference = torch.einsum("ht,htd->hd", torch.softmax(scores, dim=-1), values)
    delta = (o - reference).abs()
    return {
        "fp32_max_abs_error": delta.max().item(),
        "fp32_mean_abs_error": delta.mean().item(),
        "fp32_rel_absmax_error": (delta.max() / reference.abs().max()).item(),
        "output_absmax": o.abs().max().item(),
        "reference_absmax": reference.abs().max().item(),
    }


def fp16_ulp(scale):
    """fp16 spacing at a magnitude: 2^(floor(log2(scale)) - 10)."""
    exponent = torch.floor(torch.log2(torch.tensor(float(scale))))
    return float(torch.pow(2.0, exponent - 10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--capture-dir",
        default=os.path.join(M01, "evidence/attention-captures"),
    )
    parser.add_argument(
        "--out",
        default=os.path.join(M01, "evidence/m01-e061-attention-oracle-summary.json"),
    )
    args = parser.parse_args()

    cases = {
        "layer2_tl_row23": "m01-e061-targeted-tl-r56-tl-row23-offset6.pt",
        "layer2_tl_row27": "m01-e061-targeted-tl-r56-tl-row27-offset127.pt",
        "layer2_native_row23": (
            "m01-e061-targeted-native-r57-native-row23-offset6.pt"
        ),
        "layer2_native_row27": (
            "m01-e061-targeted-native-r57-native-row27-offset127.pt"
        ),
        "layer22_tl_row23": (
            "m01-e061-targeted-tl-r58-layer22-tl-row23-offset6.pt"
        ),
        "layer22_tl_row27": (
            "m01-e061-targeted-tl-r58-layer22-tl-row27-offset127.pt"
        ),
        "layer22_native_row23": (
            "m01-e061-targeted-native-r59-layer22-native-row23-offset6.pt"
        ),
        "layer22_native_row27": (
            "m01-e061-targeted-native-r59-layer22-native-row27-offset127.pt"
        ),
    }
    # Run JSONs keep the paired service outputs and cache ledgers.
    runs = {
        "layer2_tl": "m01-e061-targeted-tl-r56.json",
        "layer2_native": "m01-e061-targeted-native-r57.json",
        "layer22_tl": "m01-e061-targeted-tl-r58.json",
        "layer22_native": "m01-e061-targeted-native-r59.json",
    }

    loaded = {}
    summary = {"captures": {}, "pairs": {}, "runs": {}}
    for name, filename in cases.items():
        path = os.path.join(args.capture_dir, filename)
        if not os.path.exists(path):
            raise SystemExit(f"missing capture: {path}")
        record = torch.load(path, map_location="cpu", weights_only=False)
        loaded[name] = record
        entry = {
            "file": os.path.relpath(path, M01),
            "sha256": sha256(path),
            "arm": record.get("arm") or record.get("path"),
            "layer": int(record.get("layer", record.get("attention_layer", -1))),
            "logical_row": int(record["logical_row"]),
            "replay_offset": int(record["replay_offset"]),
            "seq_len": int(record["seq_len"]),
            "q_shape": list(record["q"].shape),
            "kv_shape": list(record["k"].shape),
            "mapping_kind": record.get("mapping", {}).get("kind"),
            "unique_physical_slots": int(
                torch.unique(record["physical_token_slots"]).numel()
            ),
        }
        entry.update(oracle(record))
        summary["captures"][name] = entry

    for layer in (2, 22):
        for row in (23, 27):
            tl = loaded[f"layer{layer}_tl_row{row}"]
            native = loaded[f"layer{layer}_native_row{row}"]
            summary["pairs"][f"layer{layer}_row{row}"] = {
                "q_max_abs_delta": (tl["q"].float() - native["q"].float()).abs().max().item(),
                "k_max_abs_delta": (tl["k"].float() - native["k"].float()).abs().max().item(),
                "v_max_abs_delta": (tl["v"].float() - native["v"].float()).abs().max().item(),
                "o_max_abs_delta": (tl["o"].float() - native["o"].float()).abs().max().item(),
                "o_max_delta_in_ulps_at_output_absmax": (
                    (tl["o"].float() - native["o"].float()).abs().max().item()
                    / fp16_ulp(tl["o"].abs().max().item())
                ),
                "same_seq_len": int(tl["seq_len"]) == int(native["seq_len"]),
                "tl_slots_unique": int(
                    torch.unique(tl["physical_token_slots"]).numel()
                )
                == int(tl["seq_len"]),
                "native_slots_unique": int(
                    torch.unique(native["physical_token_slots"]).numel()
                )
                == int(native["seq_len"]),
            }

    for name, filename in runs.items():
        path = os.path.join(M01, "evidence", filename)
        record = json.load(open(path))
        case = record["cases"]["decode"]
        summary["runs"][name] = {
            "file": filename,
            "tokens_per_s": case["tokens_per_s"],
            "cached_tokens": case["ledger"]["cached_tokens"],
            "prompt_tokens": case["ledger"]["prompt_tokens"],
            "new_prefill_tokens": case["ledger"]["new_prefill_tokens"],
            "history_recompute_tokens": case["ledger"]["history_recompute_tokens"],
        }

    with open(args.out, "w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
    print(json.dumps(summary["pairs"], indent=2))


if __name__ == "__main__":
    main()
