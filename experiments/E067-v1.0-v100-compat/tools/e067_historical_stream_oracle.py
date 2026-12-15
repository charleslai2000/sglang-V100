#!/usr/bin/env python3
"""Replay architect-identified historical Probe samples on HF's streaming cache."""
import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--archive-root", required=True)
    parser.add_argument("--model", default="/var/tmp/lfm3")
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    samples = json.loads(Path(args.samples).read_text())
    archive_root = Path(args.archive_root)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.float16,
        attn_implementation="eager",
    ).eval().cuda()
    rows = []
    with torch.inference_mode():
        for sample in samples["rows"]:
            rid, operation_id = sample["rid"], sample["operation_id"]
            for condition in ("B", "C"):
                request_path = archive_root / f"{condition}-r0" / "requests" / f"{rid}.json"
                request = json.loads(request_path.read_text())
                plan_matches = [
                    item for item in request["runtime_test_plan"]
                    if item["operation_id"] == operation_id
                ]
                result_matches = [
                    item for item in request["cognitive_operation_results"]
                    if item["operation_id"] == operation_id
                ]
                if len(plan_matches) != 1 or len(result_matches) != 1:
                    raise RuntimeError(f"historical request identity mismatch {condition}/{rid}/{operation_id}")
                plan, actual = plan_matches[0], result_matches[0]
                after = int(plan["after_output_tokens"])
                prompt = [int(x) for x in request["prompt_token_ids"]]
                output = [int(x) for x in request["response_token_ids"]]
                row_tokens = [output[after - 1], *[int(x) for x in plan["token_ids"]]]
                prefix = prompt + output[: after - 1]
                full = [int(x) for x in sample["oracle_input_token_ids"]]
                if full != prefix + row_tokens:
                    raise RuntimeError(
                        f"historical prompt/output/Probe sequence mismatch {condition}/{rid}: "
                        f"reconstructed {len(prefix + row_tokens)} vs oracle {len(full)}"
                    )
                if [int(x) for x in plan["candidate_token_ids"]] != [int(x) for x in sample["conditions"][condition]["candidate_token_ids"]]:
                    raise RuntimeError(f"candidate identity mismatch {condition}/{rid}/{operation_id}")

                out = model(
                    input_ids=torch.tensor([prompt], dtype=torch.long, device="cuda"),
                    use_cache=True,
                )
                cache = out.past_key_values
                logits = out.logits[0, -1].float()
                for token in output[: after - 1]:
                    out = model(
                        input_ids=torch.tensor([[token]], dtype=torch.long, device="cuda"),
                        past_key_values=cache,
                        use_cache=True,
                    )
                    cache, logits = out.past_key_values, out.logits[0, -1].float()
                for token in row_tokens:
                    out = model(
                        input_ids=torch.tensor([[token]], dtype=torch.long, device="cuda"),
                        past_key_values=cache,
                        use_cache=True,
                    )
                    cache, logits = out.past_key_values, out.logits[0, -1].float()
                logprobs = torch.log_softmax(logits, dim=-1)
                candidate_ids = [int(x) for x in plan["candidate_token_ids"]]
                oracle_scores = [float(logprobs[token].item()) for token in candidate_ids]
                archived_scores = [float(x) for x in actual["result"]]
                recorded_scores = [
                    float(x)
                    for x in sample["conditions"][condition]["archived_scores"]
                ]
                if archived_scores != recorded_scores:
                    raise RuntimeError(f"archived score identity mismatch {condition}/{rid}/{operation_id}")
                deltas = [abs(a - b) for a, b in zip(archived_scores, oracle_scores)]
                rows.append({
                    "condition": condition,
                    "rid": rid,
                    "operation_id": operation_id,
                    "after_output_tokens": after,
                    "formal_prefix_identity_verified": True,
                    "row_token_ids": row_tokens,
                    "candidate_token_ids": candidate_ids,
                    "archived_candidate_logprobs": archived_scores,
                    "hf_stream_candidate_logprobs": oracle_scores,
                    "absolute_deltas": deltas,
                    "max_absolute_delta": max(deltas, default=0.0),
                    "pass": len(deltas) == len(candidate_ids)
                    and all(math.isfinite(d) and d <= args.tolerance for d in deltas),
                })

    result = {
        "pass": bool(rows) and all(row["pass"] for row in rows),
        "source_scope": "historical diagnostic samples only; archived performance runs remain invalid",
        "reference": "Transformers LFM3 autoregressive cache, prompt prefill + tokenwise Decode replay",
        "model": str(Path(args.model).resolve()),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": "float16",
        "attention_implementation": "eager",
        "tolerance": args.tolerance,
        "rows": rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "pass": result["pass"],
        "rows": len(rows),
        "failed": [
            {"condition": r["condition"], "rid": r["rid"], "deltas": r["absolute_deltas"]}
            for r in rows if not r["pass"]
        ],
    }, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
