#!/usr/bin/env python3
"""Cross-check actual M01 TL dispatches against E067 transaction forwards."""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path


FULL_LAYERS = {2, 6, 10, 14, 18, 22}
SWA_LAYERS = {4, 8, 12, 16, 20}
SWA_WINDOW = 255


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def analyze(dispatch_path, stage_path):
    dispatches = [
        row for row in _read_jsonl(dispatch_path)
        if row.get("transaction_marker") is True
    ]
    stages = [
        row for row in _read_jsonl(stage_path)
        if row.get("event") == "micro_extend_stage_timing"
        and row.get("status") == "ok"
    ]
    expected = {row["forward_batch_id"]: row for row in stages}
    grouped = collections.defaultdict(list)
    for row in dispatches:
        grouped[row.get("forward_batch_id")].append(row)
    errors = []
    layer_paths = collections.Counter()
    operation_ids = set()
    checked_mappings = 0
    fallback_count = 0
    for batch_id, stage in expected.items():
        events = grouped.get(batch_id, [])
        members = stage.get("members", [])
        operation_ids.update(
            item["operation_id"] for item in members if item.get("operation_id")
        )
        if not batch_id:
            errors.append("transaction stage is missing a Forward batch ID")
            continue
        if len(events) != len(FULL_LAYERS) + len(SWA_LAYERS):
            errors.append(
                f"{batch_id}: observed {len(events)} attention layer dispatches, expected 11"
            )
        expected_rids = [row["rid"] for row in members]
        for event in events:
            layer = int(event["layer_id"])
            expected_path = (
                "tilelang_full" if layer in FULL_LAYERS
                else "tilelang_swa" if layer in SWA_LAYERS
                else None
            )
            layer_paths[(layer, event.get("path"))] += 1
            if expected_path is None:
                errors.append(f"{batch_id}: unexpected attention layer {layer}")
            elif event.get("path") != expected_path:
                errors.append(
                    f"{batch_id}: layer {layer} used {event.get('path')}, expected {expected_path}"
                )
            if event.get("rids") != expected_rids:
                errors.append(f"{batch_id}: dispatch RID order differs from staged members")
            if event.get("batch_size") != len(members):
                errors.append(f"{batch_id}: dispatch batch size differs from stage record")
            if event.get("extend_lens") != [
                int(row["forward_span_tokens"]) for row in members
            ]:
                errors.append(f"{batch_id}: per-row q lengths differ from transaction spans")
            if event.get("path") == "triton_fallback":
                fallback_count += 1
                errors.append(
                    f"{batch_id}: layer {layer} fell back to Triton ({event.get('reason')})"
                )
            elif event.get("mapping_matches_expected") is not True:
                errors.append(f"{batch_id}: layer {layer} physical mapping did not match input mapping")
            else:
                checked_mappings += 1
            prefixes = event.get("prefix_lens") or []
            if len(prefixes) != len(members):
                errors.append(f"{batch_id}: prefix row count differs from batch")
            if expected_path == "tilelang_full":
                lengths = [len(row) for row in event.get("physical_mapping") or []]
                wanted = [math.ceil((int(p) + int(q)) / 256)
                          for p, q in zip(prefixes, event.get("extend_lens") or [])]
                if lengths != wanted:
                    errors.append(f"{batch_id}: FULL page table lengths do not match prefixes + extends")
            elif expected_path == "tilelang_swa":
                lengths = [len(row) for row in event.get("physical_mapping") or []]
                window = int(event.get("swa_window") or SWA_WINDOW)
                wanted = [min(int(p), window - 1) + int(q)
                          for p, q in zip(prefixes, event.get("extend_lens") or [])]
                if lengths != wanted:
                    errors.append(f"{batch_id}: SWA rail lengths do not match window + extends")
    unjoined = sorted(key for key in grouped if key not in expected)
    if unjoined:
        errors.append(f"dispatches have no matching transaction stage: {unjoined[:5]}")
    return {
        "valid": not errors,
        "stage_forward_count": len(expected),
        "joined_forward_count": sum(batch_id in grouped for batch_id in expected),
        "operation_count": len(operation_ids),
        "dispatch_count": len(dispatches),
        "dispatches_by_layer_and_path": {
            f"layer{layer}:{path}": count
            for (layer, path), count in sorted(layer_paths.items())
        },
        "fallback_count": fallback_count,
        "physical_mapping_checks_passed": checked_mappings,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--stages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.dispatch, args.stages)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
