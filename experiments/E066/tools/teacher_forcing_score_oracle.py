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
    sdk_result_rows = sdk.get("cognitive_operation_results") or []
    sdk_ops = {}
    for item in sdk_result_rows:
        operation_id = item.get("operation_id")
        if not operation_id or operation_id in sdk_ops:
            raise RuntimeError(f"missing or duplicate SDK operation result ID: {operation_id!r}")
        sdk_ops[operation_id] = item
    captured_rows = [json.loads(line) for line in open(args.score_inputs, encoding="utf-8") if line.strip()]
    if not captured_rows:
        raise RuntimeError("no Scheduler score-input records were captured")
    if any(row.get("rid") != sdk.get("rid") for row in captured_rows):
        raise RuntimeError("Scheduler score-input RID does not match SDK RID")
    captured = {}
    for row in captured_rows:
        operation_id = row.get("operation_id")
        if not operation_id or operation_id in captured:
            raise RuntimeError(f"missing or duplicate captured operation ID: {operation_id!r}")
        captured[operation_id] = row
    generated = list(sdk.get("response_token_ids") or [])
    usage_token_count = int((sdk.get("usage") or {}).get("completion_tokens", 0))
    response_token_ids_match_usage = len(generated) == usage_token_count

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
        step = next((x for x in plan if x["operation_id"] == operation_id), None)
        row = captured.get(operation_id)
        sdk_item = sdk_ops.get(operation_id)
        if step is None or row is None or sdk_item is None:
            raise RuntimeError(f"operation {operation_id} missing from plan, capture, or SDK response")
        formal = [int(x) for x in row["formal_token_ids"]]
        origin = [int(x) for x in row["origin_input_ids"]]
        output_before = [int(x) for x in row["output_ids"]]
        if formal != origin + output_before:
            raise RuntimeError(f"{operation_id}: formal IDs are not exactly origin+formal output")
        operation_ids = [int(x) for x in row["operation_token_ids"]]
        forward_ids = [int(x) for x in row["forward_token_ids"]]
        start, stop = int(row["forward_span"]["start"]), int(row["forward_span"]["stop"])
        supplied = formal + operation_ids
        if not 0 <= start < stop <= len(supplied):
            raise RuntimeError(f"{operation_id}: invalid forward span {start}:{stop}/{len(supplied)}")
        cursor_ids = [int(x) for x in row["tx_cursor_token_ids"]]
        if cursor_ids != formal[-len(cursor_ids) :]:
            raise RuntimeError(f"{operation_id}: transaction cursor is not the captured formal suffix")
        if forward_ids != supplied[start:stop]:
            raise RuntimeError(
                f"{operation_id}: forward IDs mismatch: span={start}:{stop}, "
                f"captured={forward_ids}, expected={supplied[start:stop]}"
            )
        candidate_ids = [int(x) for x in row["candidate_token_ids"]]
        if candidate_ids != [int(x) for x in step.get("candidate_token_ids", ())]:
            raise RuntimeError(f"{operation_id}: candidate IDs/order differ from operation plan")
        targets = [int(x) for x in row["score_positions"]]
        sdk_targets = [int(x) for x in sdk_item.get("score_positions", ())]
        if targets != sdk_targets:
            raise RuntimeError(f"{operation_id}: captured targets {targets} != SDK targets {sdk_targets}")
        if operation_id == "sequence-score-1":
            expected_targets = list(range(len(formal), len(formal) + len(operation_ids)))
            if targets != expected_targets:
                raise RuntimeError(f"{operation_id}: targets {targets} != explicit operation positions {expected_targets}")
        oracle_log_probs, oracle_input = teacher_force(supplied, f"oracle-{operation_id}")
        # CandidateScore/Probe each use the terminal distribution of precisely
        # their captured formal+operation input; SequenceScore uses only causal
        # target-token logprobs at the recorded absolute positions.
        if operation_id in {"probe-1", "candidate-score-1"}:
            if not candidate_ids or len(candidate_ids) != len(sdk_item.get("result") or []):
                raise RuntimeError(f"{operation_id}: candidate/result cardinality mismatch")
            if operation_id == "candidate-score-1":
                if candidate_ids != operation_ids:
                    raise RuntimeError(
                        f"{operation_id}: CandidateScore IDs/order differ from the scored span"
                    )
                if len(candidate_ids) > len(oracle_input):
                    raise RuntimeError(f"{operation_id}: candidate span is outside causal logprob rows")
                scores[operation_id] = [
                    float(oracle_input[index].item())
                    for index in range(len(candidate_ids))
                ]
            else:
                scores[operation_id] = [
                    float(oracle_log_probs[0, token_id].item())
                    for token_id in candidate_ids
                ]
            row["oracle_candidate_logits"] = [
                float(torch.log_softmax(oracle_log_probs[0], dim=-1)[token_id].item())
                for token_id in candidate_ids
            ]
        else:
            if not targets or len(targets) != len(sdk_item.get("result") or []):
                raise RuntimeError(f"{operation_id}: target/result cardinality mismatch")
            if any(position <= 0 or position >= len(supplied) for position in targets):
                raise RuntimeError(f"{operation_id}: target outside teacher-forced inputs: {targets}")
            target_ids = [supplied[position] for position in targets]
            row["target_token_ids"] = target_ids
            scores[operation_id] = [
                float(oracle_input[position - 1].item()) for position in targets
            ]
        sdk_values = sdk_item.get("result")
        if not isinstance(sdk_values, list) or len(sdk_values) != len(scores[operation_id]):
            raise RuntimeError(f"{operation_id}: SDK score count does not match oracle result")
        row["oracle_scores"] = scores[operation_id]
    report = {
        "rid": sdk["rid"],
        "formal_token_counts": {key: len(value["formal_token_ids"]) for key, value in captured.items()},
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
