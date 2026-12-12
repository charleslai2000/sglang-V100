#!/usr/bin/env python3
"""Compare a post-Commit service Decode to independent full-history teacher forcing."""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "experiments/E068-e066-v1-migration/tools"
sys.path.insert(0, str(TOOLS))

from e068_teacher_forcing import load_runner, teacher_force


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--service-result", required=True)
    parser.add_argument("--decode-result", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--master-port", type=int, default=29871)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--service-logprob-file", required=True)
    args = parser.parse_args()
    service = json.loads(Path(args.service_result).read_text())
    decoded = json.loads(Path(args.decode_result).read_text())
    tokens = [int(x) for x in service["prompt_token_ids"]] + [
        int(x) for x in service["response_token_ids"]
    ]
    runner = config = None
    try:
        runner, config = load_runner(args.master_port)
        oracle = teacher_force(
            runner,
            config,
            tokens,
            rid="e067-commit-decode-oracle",
            chunk_size=args.chunk_size,
        )
        token_id = int(decoded["response_token_ids"][0])
        service_lp = json.loads(Path(args.service_logprob_file).read_text())
        service_step = float(
            service_lp["meta_info"]["output_token_logprobs"][0][0]
        )
        oracle_step = float(oracle.log_probs[0, token_id])
        delta = abs(service_step - oracle_step)
        result = {
            "prompt_tokens": len(service["prompt_token_ids"]),
            "committed_generated_tokens": len(service["response_token_ids"]),
            "history_tokens": len(tokens),
            "decode_token_id": token_id,
            "service_decode_logprob": service_step,
            "oracle_decode_logprob": oracle_step,
            "absolute_logprob_delta": delta,
            "decode_token_matches_oracle_argmax": token_id == int(oracle.log_probs[0].argmax()),
            "tolerance": 0.02,
            "pass": math.isfinite(delta) and delta <= 0.02,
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
