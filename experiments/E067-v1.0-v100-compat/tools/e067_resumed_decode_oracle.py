#!/usr/bin/env python3
"""Compare first resumed-Req Decode logits against independent teacher forcing."""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/E068-e066-v1-migration/tools"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True)
    parser.add_argument("--sdk-result", required=True)
    parser.add_argument("--runner-port", type=int, default=29873)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from e068_teacher_forcing import load_runner, teacher_force

    capture = json.loads(Path(args.capture).read_text())
    sdk = json.loads(Path(args.sdk_result).read_text())
    logits = torch.load(capture["logits_file"], map_location="cpu", weights_only=True)
    history = [int(x) for x in capture["request_history_token_ids"]]
    if capture["rid"] != sdk["rid"]:
        raise RuntimeError(f"capture RID {capture['rid']} != SDK RID {sdk['rid']}")
    if not capture.get("is_decode"):
        raise RuntimeError("observer capture was not a normal Decode forward")
    if capture["forward_input_ids"] != [capture["pending_token_id"]]:
        raise RuntimeError("Decode forward input does not equal captured pending token")
    if capture["pending_token_id"] != int(capture["output_ids"][-1]):
        raise RuntimeError("captured pending token does not match same Req's committed output_ids")
    if history[:-1] != [int(x) for x in capture["origin_input_ids"]] + [
        int(x) for x in capture["output_ids"][:-1]
    ]:
        raise RuntimeError("captured exact Decode history is not origin IDs plus committed output prefix")
    if len(capture["positions"]) != 1 or capture["positions"][0] != len(history) - 1:
        raise RuntimeError(
            f"decode position {capture['positions']} != expected {len(history)-1}"
        )
    if capture["seq_lens"] != [len(history)]:
        raise RuntimeError(
            f"Decode seq_lens {capture['seq_lens']} != exact history length {len(history)}"
        )
    if logits.ndim != 2 or logits.shape[0] != 1:
        raise RuntimeError(f"expected a single Decode logit row, got {tuple(logits.shape)}")

    runner = config = None
    try:
        runner, config = load_runner(args.runner_port)
        reference = teacher_force(
            runner,
            config,
            history,
            rid="e067-resumed-decode-reference",
            chunk_size=args.chunk_size,
        )
        pending = int(capture["pending_token_id"])
        native_logprobs = torch.log_softmax(logits[0].float(), dim=-1)
        reference_next_logprobs = reference.log_probs[0]
        scored_token = int(native_logprobs.argmax())
        native_lp = float(native_logprobs[scored_token])
        reference_lp = float(reference_next_logprobs[scored_token])
        delta = abs(native_lp - reference_lp)
        result = {
            "rid": capture["rid"],
            "same_request_commit_then_decode": True,
            "forward_observer": "ForwardObserver.after_forward",
            "forward_mode": capture["forward_mode"],
            "can_run_graph": capture["can_run_graph"],
            "transaction_forward_span": [4349, 4355],
            "prompt_tokens": len(capture["origin_input_ids"]),
            "committed_output_tokens_at_observation": len(capture["output_ids"]),
            "exact_decode_history_tokens": len(history),
            "decode_input_pending_token_id": pending,
            "argmax_scored_next_token_id": scored_token,
            "decode_position": capture["positions"][0],
            "decode_seq_len": capture["seq_lens"][0],
            "native_raw_logits_shape": list(logits.shape),
            "teacher_forcing_chunk_size": args.chunk_size,
            "sampling_parameters": {
                "temperature": 0,
                "top_k": 1,
                "top_p": 1,
                "repetition_penalty": 1.0,
                "logit_bias": {},
                "grammar": None,
            },
            "native_decode_argmax_token_logprob": native_lp,
            "teacher_forcing_argmax_token_logprob": reference_lp,
            "absolute_logprob_delta": delta,
            "native_decode_argmax_token_id": scored_token,
            "teacher_forcing_argmax_token_id": int(reference_next_logprobs.argmax()),
            "argmax_matches": int(native_logprobs.argmax())
            == int(reference_next_logprobs.argmax()),
            "tolerance": 0.02,
            "pass": math.isfinite(delta) and delta <= 0.02,
            "capture_file": str(Path(args.capture).resolve()),
        }
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0 if result["pass"] else 1
    finally:
        if runner is not None:
            runner.token_to_kv_pool_allocator = None
            runner.req_to_token_pool = None
            runner.model = None
            del runner
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
