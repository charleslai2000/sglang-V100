#!/usr/bin/env python3
"""Teacher Forcing oracle for exact E066 SDK operation token spans."""
import argparse
import json
import os

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29862")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import torch
from transformers import AutoTokenizer
from sglang.srt.server_args import ServerArgs
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo, ScheduleBatch
from sglang.srt.mem_cache.common import free_swa_out_of_window_slots
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-result", required=True)
    parser.add_argument("--score-inputs", required=True, help="JSONL captured by the E066 SDK run")
    parser.add_argument("--output", default="/tmp/e066_sdk_teacher_forcing.json")
    parser.add_argument("--master-port", type=int, default=29862)
    args = parser.parse_args()
    sdk = json.load(open(args.sdk_result))
    plan = sdk["runtime_test_plan"]
    sdk_ops = {op["operation_id"]: op for op in sdk["cognitive_operation_results"]}
    captured_rows = [json.loads(line) for line in open(args.score_inputs, encoding="utf-8") if line.strip()]
    captured = {row["operation_id"]: row for row in captured_rows}
    tok = AutoTokenizer.from_pretrained("/var/tmp/lfm3", trust_remote_code=True)
    system = open("experiments/prompts/system-01.md").read()
    user = open("experiments/prompts/user-01.md").read()
    enc = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=True,
        add_generation_prompt=True,
    )
    # Backend encodings preserve the flattened exact prompt IDs.
    prompt_tokens = list(enc.encodings[0].ids)
    test_prefix = "[FR-N1 | CognitiveReasoning]\n    [Reasoning]\n        [FR-N2 | Infon]\n            [Statement] "
    request_tokens = prompt_tokens + tok.encode(test_prefix, add_special_tokens=False)
    # The serving template's final separator is already part of the model-side
    # prompt encoding; its token is captured below, not guessed from standalone
    # encoding (which can differ at a special-token boundary).
    request_tokens.append(tok.encode("\n ", add_special_tokens=False)[-1])
    if len(request_tokens) != sdk["usage"]["prompt_tokens"]:
        raise RuntimeError(f"reconstructed scheduler prompt length {len(request_tokens)} != SDK prompt_tokens {sdk['usage']['prompt_tokens']}")
    generated = list(sdk["response_token_ids"])
    usage_token_count = int(sdk["usage"]["completion_tokens"])
    response_token_ids_match_usage = len(generated) == usage_token_count
    if len(request_tokens) != len(prompt_tokens) + len(tok.encode(test_prefix, add_special_tokens=False)) + 1:
        raise RuntimeError("internal prompt token construction length mismatch")
    if len(request_tokens) != int(sdk["usage"]["prompt_tokens"]):
        raise RuntimeError("SDK prompt token count changed after input capture")

    server_args = ServerArgs(
        model_path="/var/tmp/lfm3", tokenizer_path="/var/tmp/lfm3", trust_remote_code=True,
        dtype="float16", device="cuda", attention_backend="triton",
        prefill_attention_backend="triton", decode_attention_backend="triton",
        disable_cuda_graph=True, disable_radix_cache=True, skip_server_warmup=True,
        mem_fraction_static=0.65, context_length=8192, max_running_requests=4,
        page_size=1, swa_full_tokens_ratio=0.8, disable_overlap_schedule=True,
    )
    server_args.resolve_once()
    publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    torch.cuda.set_device(0)
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{args.master_port}", backend="nccl")
    initialize_model_parallel()
    config = ModelConfig.from_server_args(server_args)
    runner = ModelRunner(model_config=config, mem_fraction_static=0.65, gpu_id=0,
                         nccl_port=args.master_port, server_args=server_args)
    runner.alloc_memory_pool()
    runner.init_attention_backends()
    runner.eager_runner = EagerRunner(runner, run_warmup=False)
    runner.prefill_cuda_graph_runner = None
    runner.decode_cuda_graph_runner = None
    pool, allocator, device = runner.req_to_token_pool, runner.token_to_kv_pool_allocator, runner.device

    def teacher_force(tokens, rid):
        row = pool.alloc_rows(1)[0]
        conv = pool.mamba_allocator.alloc(1)
        pool.req_index_to_mamba_index_mapping[row] = conv[0]
        chunk_size = 256
        all_input_lps = []
        last_logits = None
        req = Req(rid=rid, origin_input_text="", origin_input_ids=__import__('array').array('q', tokens),
                  sampling_params=SamplingParams(temperature=0, top_p=1, top_k=1, max_new_tokens=1),
                  vocab_size=config.vocab_size)
        req.full_untruncated_fill_ids = __import__('array').array('q', tokens)
        req.kv = ReqKvInfo()
        req.kv.req_pool_idx = row
        req.kv.mamba_pool_idx = conv[0]
        for start in range(0, len(tokens), chunk_size):
            end = min(start + chunk_size, len(tokens))
            chunk = tokens[start:end]
            kv = allocator.alloc(len(chunk))
            if kv is None:
                raise RuntimeError(f"Teacher Forcing KV allocation failed at span {start}:{end}")
            pool.req_to_token[row, start:end] = kv.to(torch.int32)
            req.extend_end = end
            req.kv.kv_allocated_len = req.kv.kv_committed_len = start
            sb = ScheduleBatch.init_new([req], pool, allocator, None, config, enable_overlap=False,
                                        spec_algorithm=SpeculativeAlgorithm.NONE)
            sb.sampling_info = SamplingBatchInfo.from_schedule_batch(sb, config.vocab_size)
            ids = torch.tensor(chunk, dtype=torch.int64, device=device)
            seq_lens = torch.tensor([end], dtype=torch.int64, device=device)
            fwd = ForwardBatch(
                forward_mode=ForwardMode.EXTEND, batch_size=1, input_ids=ids,
                req_pool_indices=torch.tensor([row], dtype=torch.int64, device=device),
                seq_lens=seq_lens, out_cache_loc=kv, seq_lens_sum=end,
                orig_seq_lens=seq_lens.to(torch.int32), return_logprob=True, is_prefill_only=True,
                spec_algorithm=SpeculativeAlgorithm.NONE, capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False, rids=[rid], lora_ids=[None], sampling_info=sb.sampling_info,
                extend_num_tokens=len(chunk), extend_seq_lens=torch.tensor([len(chunk)], dtype=torch.int32, device=device),
                extend_prefix_lens=torch.tensor([start], dtype=torch.int32, device=device),
                extend_prefix_lens_cpu=[start], extend_seq_lens_cpu=[len(chunk)], extend_logprob_start_lens_cpu=[0],
                extend_start_loc=torch.zeros(1, dtype=torch.int32, device=device), top_logprobs_nums=[0],
                token_ids_logprobs=[None],
                extend_input_logprob_token_ids_gpu=torch.tensor(
                    chunk[1:] + [tokens[end] if end < len(tokens) else chunk[-1]],
                    dtype=torch.int64,
                    device=device,
                ),
                temperature=torch.ones((1, 1), dtype=torch.float32, device=device),
                top_p=torch.ones((1,), dtype=torch.float32, device=device),
                positions=torch.arange(start, end, dtype=torch.int32, device=device),
                num_token_non_padded=torch.tensor(len(chunk), dtype=torch.int32, device=device),
                global_num_token_non_padded_cpu=len(chunk),
            )
            fwd.kv_index_translator = runner.kv_index_translator
            fwd.kv_loc_plan = runner.kv_index_translator.own_plan(fwd)
            fwd.kv_loc_plan.bind(fwd, runner.kv_index_translator)
            fwd.is_prefill_only = True
            with forward_context(ForwardContext(attn_backend=runner.attn_backend), forward_batch=fwd):
                result = runner.forward(fwd)
            torch.cuda.synchronize(device)
            last_logits = result.logits_output.next_token_logits.float()
            all_input_lps.extend(result.logits_output.input_token_logprobs.float().cpu().tolist())
            req.kv.kv_allocated_len = req.kv.kv_committed_len = end
            free_swa_out_of_window_slots(
                req, end, sliding_window_size=runner.sliding_window_size,
                page_size=allocator.page_size, req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator, supports_prefix_sharing=False,
            )
        log_probs = torch.log_softmax(last_logits, dim=-1)
        input_lps = torch.tensor(all_input_lps, dtype=torch.float32)
        # This short-lived standalone Oracle process exits immediately after
        # writing the report; avoid freeing composite FULL/SWA indices after
        # per-chunk SWA eviction has already returned out-of-window slots.
        return log_probs.detach().cpu(), input_lps

    if any(row["rid"] != sdk["rid"] for row in captured_rows):
        raise RuntimeError("captured score inputs contain a different RID")
    scores = {}
    for operation_id in ("probe-1", "candidate-score-1", "sequence-score-1"):
        step = next(x for x in plan if x["operation_id"] == operation_id)
        row = captured[operation_id]
        if list(row["origin_input_ids"]) != request_tokens:
            raise RuntimeError(
                f"captured exact origin IDs differ from tokenizer reconstruction for {operation_id}"
            )
        formal = list(row["origin_input_ids"]) + list(row["output_ids"])
        if list(row["candidate_token_ids"]) != list(step.get("candidate_token_ids", ())):
            raise RuntimeError(f"candidate IDs differ from SDK plan for {operation_id}")
        forward_ids = list(row["forward_token_ids"])
        start, stop = int(row["forward_span"]["start"]), int(row["forward_span"]["stop"])
        if forward_ids != formal[start:stop] + list(row["operation_token_ids"]):
            raise RuntimeError(
                f"captured forward span/token order mismatch for {operation_id}: "
                f"span={start}:{stop}, forward={forward_ids}"
            )
        supplied = formal + list(row["operation_token_ids"])
        oracle_logits, oracle_input = teacher_force(supplied, f"oracle-{operation_id}")
        # The production transaction predicts with the final EXTEND row logits.
        # Compare raw logits at that exact row before comparing derived scores.
        raw = oracle_logits[-1]
        candidate_logits = [float(raw[token_id].item()) for token_id in row["candidate_token_ids"]]
        if operation_id == "probe-1":
            scores[operation_id] = [float(torch.log_softmax(raw, dim=-1)[token_id].item()) for token_id in row["candidate_token_ids"]]
        elif operation_id == "candidate-score-1":
            # CandidateScore is the causal log probability of each supplied candidate token.
            target_rows = [len(formal) - 1 + i for i in range(len(row["operation_token_ids"]))]
            scores[operation_id] = [float(oracle_input[r].item()) for r in target_rows]
        else:
            positions = list(row["score_positions"])
            relative_positions = list(step.get("score_positions", ()))
            if not positions or len(positions) != len(relative_positions):
                raise RuntimeError(f"captured SequenceScore target count differs from plan: {positions}")
            target_rows = [int(position) - 1 for position in positions]
            scores[operation_id] = [float(oracle_input[r].item()) for r in target_rows]
        row["oracle_candidate_logits"] = candidate_logits
        row["oracle_candidate_scores"] = scores[operation_id]
    report = {
        "rid": sdk["rid"],
        "prompt_tokens": len(request_tokens),
        "sdk_completion_tokens": len(generated),
        "usage_completion_tokens": usage_token_count,
        "response_token_ids_match_usage": response_token_ids_match_usage,
        "captured_operations": captured,
        "oracle": scores,
        "sdk": {k: sdk_ops[k]["result"] for k in scores},
        "max_abs_error": {
            k: max(abs(a - b) for a, b in zip(sdk_ops[k]["result"], scores[k]))
            for k in scores
        },
    }
    json.dump(report, open(args.output,"w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
