#!/usr/bin/env python3
"""Replay one captured operation through SGLang's native prefill/Decode kernels."""
import argparse
import json
import math
import os
import sys
from array import array
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True)
    parser.add_argument("--tx", required=True)
    parser.add_argument("--sdk", required=True)
    parser.add_argument("--operation-id", required=True)
    parser.add_argument("--runner-port", type=int, default=29879)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--output", required=True)
    parser.add_argument("--inject-batch-kv")
    parser.add_argument("--inject-batch-mamba")
    parser.add_argument("--inject-identity")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "experiments/E068-e066-v1-migration/tools"))
    sys.path.insert(0, str(Path(__file__).resolve().parent / "batch_forward_observer"))

    import torch
    from e068_teacher_forcing import _ReferenceTree, load_runner
    from sglang.srt.distributed.parallel_state import destroy_distributed_environment
    from sglang.srt.managers.overlap_utils import resolve_forward_inputs
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    capture, tx_path = Path(args.capture), Path(args.tx)
    sdk = json.loads(Path(args.sdk).read_text())
    operation_id = args.operation_id
    plan_matches = [
        op for op in sdk["runtime_test_plan"] if op["operation_id"] == operation_id
    ]
    sdk_matches = [
        op for op in sdk["cognitive_operation_results"] if op["operation_id"] == operation_id
    ]
    if len(plan_matches) != 1 or len(sdk_matches) != 1:
        raise RuntimeError(f"SDK operation/plan mismatch for {operation_id}")
    tx_matches = [
        json.loads(line)
        for line in tx_path.read_text().splitlines()
        if line.strip()
        and (row := json.loads(line)).get("rid") == sdk["rid"]
        and row.get("operation_id") == operation_id
        and row.get("decision") == "pending"
    ]
    if len(tx_matches) != 1:
        raise RuntimeError(f"expected one pending transaction for {operation_id}")
    tx = tx_matches[0]
    forwards = [json.loads(line) for line in capture.read_text().splitlines() if line.strip()]
    start, stop = [int(x) for x in tx["forward_span"]]
    full = [int(x) for x in tx["input_token_ids"] + tx["append_token_ids"]]
    target_rows = [
        (forward, row)
        for forward in forwards
        if forward.get("forward_kind") == "transaction"
        for row in forward.get("row_slices", [])
        if row.get("rid") == sdk["rid"]
        and [int(x) for x in row.get("positions", [])] == list(range(start, stop))
        and [int(x) for x in row.get("token_ids", [])] == full[start:stop]
    ]
    if len(target_rows) != 1:
        raise RuntimeError(f"capture row match count {len(target_rows)} for {operation_id}")
    _, captured = target_rows[0]
    after = int(plan_matches[0]["after_output_tokens"])
    prompt = [int(x) for x in sdk["prompt_token_ids"]]
    output = [int(x) for x in sdk["response_token_ids"]]
    prefix = prompt + output[: after - 1]
    if full[:start] != prefix or start != len(prefix):
        raise RuntimeError(f"formal prefix identity mismatch for {operation_id}")
    if [int(x) for x in tx["append_token_ids"]] != [int(x) for x in plan_matches[0]["token_ids"]]:
        raise RuntimeError(f"operation input identity mismatch for {operation_id}")

    runner = config = None
    try:
        runner, config = load_runner(
            args.runner_port,
            page_size=256,
            swa_full_tokens_ratio=0.8,
            context_length=36868,
            max_running_requests=32,
        )
        from e067_logprob_diagnostic import install_layer_diagnostic

        install_layer_diagnostic(runner)
        pool, allocator = runner.req_to_token_pool, runner.token_to_kv_pool_allocator
        from e067_logprob_diagnostic import capture_req_mamba_state

        tree = _ReferenceTree(runner, pool, allocator)
        req = Req(
            rid=f"e067-sglang-stream-{sdk['rid']}",
            origin_input_text=None,
            origin_input_ids=array("q", prompt),
            origin_input_ids_unpadded=array("q", prompt),
            sampling_params=SamplingParams(
                temperature=0, top_p=1, top_k=1, max_new_tokens=0
            ),
            return_logprob=True,
            top_logprobs_num=0,
            token_ids_logprob=None,
            return_sampling_mask=False,
            stream=False,
            lora_id=None,
            eos_token_ids=set(),
            require_reasoning=False,
            vocab_size=config.vocab_size,
            time_stats=None,
        )
        req.refresh_fill_ids()
        req.multimodal_inputs = None
        req.input_embeds = None
        req.positional_embed_overrides = None
        req.grammar = None
        req.kv.cache_protected_len = 0
        req.retracted_stain = True
        req._cache_breakdown_computed = True

        def run(batch):
            resolve_forward_inputs(batch, None)
            forward = ForwardBatch.init_new(
                batch, runner, return_hidden_states_before_norm=False
            )
            with forward_context(
                ForwardContext(attn_backend=runner.attn_backend), forward_batch=forward
            ):
                result = runner.forward(forward)
            torch.cuda.synchronize(runner.device)
            return result.logits_output

        state_trace_dir = os.environ.get("E067_SINGLETON_FORMAL_STATE_TRACE_DIR")

        def trace_formal_state(phase, step, logits_output, processed_tokens):
            if not state_trace_dir:
                return
            suffix = "prefill" if phase == "prefill" else f"decode-{step:03d}"
            capture_req_mamba_state(
                runner,
                req,
                str(Path(state_trace_dir) / f"{sdk['rid']}-{suffix}.pt"),
                prefix_len_override=int(req.kv.kv_committed_len),
                context={
                    "phase": phase,
                    "decode_step": int(step),
                    "processed_positions": [int(req.kv.kv_committed_len) - 1],
                    "forward_input_token_ids": [int(x) for x in processed_tokens],
                    "forward_mode": "EXTEND" if phase == "prefill" else "DECODE",
                    "forward_batch_size": 1,
                    "forward_batch_rids": [str(req.rid)],
                    "can_run_graph": False,
                },
                next_token_logits=(
                    None if logits_output.next_token_logits is None
                    else logits_output.next_token_logits[:1]
                ),
            )

        batch = ScheduleBatch.init_new(
            [req], pool, allocator, tree, config, enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        req.prefix_len, req.extend_end = 0, len(prompt)
        req.logprob_start_len = 0
        batch.prepare_for_extend()
        prefill_logits = run(batch)
        req.kv.kv_allocated_len = req.kv.kv_committed_len = len(prompt)
        trace_formal_state("prefill", 0, prefill_logits, prompt)

        for decode_step, token in enumerate(output[: after - 1], start=1):
            req.output_ids.append(token)
            batch.input_ids = torch.tensor([token], dtype=torch.int64, device=runner.device)
            batch.prepare_for_decode()
            decode_logits = run(batch)
            committed = int(batch.seq_lens_cpu[0])
            req.kv.kv_allocated_len = req.kv.kv_committed_len = committed
            trace_formal_state("decode", decode_step, decode_logits, [token])

        committed = len(prefix)
        if int(req.kv.kv_committed_len) != committed:
            raise RuntimeError(
                f"native Decode committed {req.kv.kv_committed_len}, expected {committed}"
            )
        capture_req_mamba_state(runner, req)
        controlled_state_injected = False
        injection_checks = None
        if any((args.inject_batch_kv, args.inject_batch_mamba, args.inject_identity)):
            if not all((args.inject_batch_kv, args.inject_batch_mamba, args.inject_identity)):
                raise ValueError("controlled state injection requires all three snapshot files")
            identity = json.loads(Path(args.inject_identity).read_text())
            rid = sdk["rid"]
            mapping = next(row for row in identity["kv_prefix_mapping_by_rid"] if row["rid"] == rid)
            kv_tensors = torch.load(args.inject_batch_kv, map_location="cpu", weights_only=False)
            kv_pool = allocator.get_kvcache()
            kv_readback_equal = True
            live_row = int(req.kv.req_pool_idx)
            local_prefix_ids = pool.req_to_token[
                live_row, : int(req.kv.kv_committed_len)
            ].to(dtype=torch.int64)
            if len(local_prefix_ids) != int(mapping["prefix_len"]):
                raise RuntimeError("controlled replay prefix length differs from batch snapshot")
            kv_locs = local_prefix_ids.to(device=runner.device)
            swa_layers = {
                int(value) for value in os.environ.get(
                    "E067_CAPTURE_KV_SWA_LAYER_IDS", ""
                ).split(",") if value
            }
            for name, source in kv_tensors.items():
                kind, layer = name.split("_")
                key_cache, value_cache = kv_pool.get_kv_buffer(int(layer))
                target = key_cache if kind == "k" else value_cache
                target_locs = (
                    allocator.translate_loc_from_full_to_swa(kv_locs)
                    if int(layer) in swa_layers else kv_locs
                )
                target.index_copy_(0, target_locs, source.to(device=runner.device, dtype=target.dtype))
                kv_readback_equal = kv_readback_equal and torch.equal(
                    target.index_select(0, target_locs), source.to(device=runner.device, dtype=target.dtype)
                )
            trace_path = Path(args.inject_identity).with_name("mamba-state-copy.jsonl")
            state_trace = [
                json.loads(line) for line in trace_path.read_text().splitlines()
                if line.strip() and json.loads(line).get("boundary") == "deferred_mamba_cow_content"
            ]
            if len(state_trace) != 1:
                raise RuntimeError("expected one batch recurrent-state copy record")
            source_index = state_trace[0]["source_virtual_slots"].index(
                int(mapping["main_mamba_slot"])
            )
            mamba_tensors = torch.load(args.inject_batch_mamba, map_location="cpu", weights_only=False)
            cache = allocator.state.pool.mamba_cache
            physical = allocator.state_ids(pool.state_sub_pool).ids(
                torch.tensor([int(req.kv.mamba_pool_idx.item())], dtype=torch.int64, device=runner.device)
            )
            for layer, values in mamba_tensors["source_conv"].items():
                cache.conv[int(layer)][:, physical] = values[:, source_index:source_index + 1].to(
                    device=runner.device, dtype=cache.conv[int(layer)].dtype
                )
            conv_readback_equal = all(
                torch.equal(
                    cache.conv[int(layer)][:, physical],
                    values[:, source_index:source_index + 1].to(device=runner.device, dtype=cache.conv[int(layer)].dtype),
                )
                for layer, values in mamba_tensors["source_conv"].items()
            )
            cache.temporal[:, physical] = mamba_tensors["source_temporal"][:, source_index:source_index + 1].to(
                device=runner.device, dtype=cache.temporal.dtype
            )
            torch.cuda.synchronize(runner.device)
            temporal_readback_equal = torch.equal(
                cache.temporal[:, physical],
                mamba_tensors["source_temporal"][:, source_index:source_index + 1].to(
                    device=runner.device, dtype=cache.temporal.dtype
                ),
            )
            injection_checks = {
                "kv_readback_equal": bool(kv_readback_equal),
                "mamba_conv_readback_equal": bool(conv_readback_equal),
                "mamba_temporal_readback_equal": bool(temporal_readback_equal),
            }
            if not all(injection_checks.values()):
                raise RuntimeError(f"controlled state injection verification failed: {injection_checks}")
            controlled_state_injected = True
        req.origin_input_ids = array("q", full)
        req.origin_input_ids_unpadded = array("q", full)
        req.output_ids = array("q")
        req.refresh_fill_ids()
        req.prefix_len, req.extend_end = committed, len(full)
        req.logprob_start_len = committed
        req.kv.kv_allocated_len = req.kv.kv_committed_len = committed
        tx_batch = ScheduleBatch.init_new(
            [req], pool, allocator, tree, config, enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        tx_batch.prepare_for_extend()
        from e067_logprob_diagnostic import install_logprob_diagnostic

        install_logprob_diagnostic()
        logits = run(tx_batch)
        native_span = [float(x) for x in logits.input_token_logprobs.float().cpu().tolist()]
        native_candidates = torch.log_softmax(
            logits.next_token_logits[-1].float(), dim=-1
        )
        candidate_ids = [int(x) for x in tx["candidate_token_ids"]]
        stream_scores = [float(native_candidates[token].item()) for token in candidate_ids]
        captured_span = [float(x) for x in captured["input_token_logprobs"]]
        span_deltas = [abs(x - y) for x, y in zip(captured_span, native_span)]
        sdk_scores = sdk_matches[0].get("result")
        score_deltas = (
            [abs(float(x) - y) for x, y in zip(sdk_scores, stream_scores)]
            if candidate_ids and isinstance(sdk_scores, list) and len(sdk_scores) == len(stream_scores)
            else []
        )
        sequence_positions = [
            int(x) for x in sdk_matches[0].get("score_positions", [])
        ]
        sequence_rows = [position - start - 1 for position in sequence_positions]
        if any(row < 0 or row >= len(native_span) for row in sequence_rows):
            raise RuntimeError(
                f"SequenceScore positions {sequence_positions} outside transaction span for {operation_id}"
            )
        sequence_single_scores = [native_span[row] for row in sequence_rows]
        sequence_deltas = (
            [abs(float(a) - b) for a, b in zip(sdk_scores, sequence_single_scores)]
            if sequence_positions and isinstance(sdk_scores, list) and len(sdk_scores) == len(sequence_single_scores)
            else []
        )
        sequence_pass = not sequence_positions or (
            len(sequence_deltas) == len(sequence_positions)
            and all(math.isfinite(x) and x <= args.tolerance for x in sequence_deltas)
        )
        result = {
            "pass": len(span_deltas) == len(captured_span)
            and all(math.isfinite(x) and x <= args.tolerance for x in span_deltas)
            and (not candidate_ids or (len(score_deltas) == len(candidate_ids) and all(x <= args.tolerance for x in score_deltas)))
            and sequence_pass,
            "rid": sdk["rid"],
            "operation_id": operation_id,
            "after_output_tokens": after,
            "batch_capture_size": target_rows[0][0].get("batch_size"),
            "identity_verified": True,
            "transaction_token_ids": full[start:stop],
            "captured_batch_span_logprobs": captured_span,
            "native_sglang_stream_span_logprobs": native_span,
            "span_absolute_deltas": span_deltas,
            "max_span_delta": max(span_deltas, default=0.0),
            "candidate_token_ids": candidate_ids,
            "sdk_candidate_logprobs": sdk_scores,
            "native_sglang_stream_candidate_logprobs": stream_scores,
            "candidate_absolute_deltas": score_deltas,
            "max_candidate_delta": max(score_deltas, default=0.0),
            "sequence_score_positions": sequence_positions,
            "sequence_score_rows": sequence_rows,
            "sdk_sequence_logprobs": sdk_scores if sequence_positions else None,
            "native_sglang_stream_sequence_logprobs": sequence_single_scores,
            "sequence_absolute_deltas": sequence_deltas,
            "max_sequence_delta": max(sequence_deltas, default=0.0),
            "sequence_score_pass": sequence_pass,
            "controlled_batch_state_injected": controlled_state_injected,
            "controlled_state_injection_checks": injection_checks,
            "logprob_tensor_diagnostic": os.environ.get(
                "E067_CAPTURE_LOGPROB_TENSORS_FILE"
            ),
            "tolerance": args.tolerance,
        }
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if result["pass"] else 1
    finally:
        destroy_distributed_environment()


if __name__ == "__main__":
    raise SystemExit(main())
