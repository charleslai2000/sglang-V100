#!/usr/bin/env python3
"""Direct single-ModelRunner Micro-Extend c1 experiment; no Scheduler dispatcher."""
import os
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29862")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import json
import statistics
import time
from array import array

import torch
from sglang.srt.server_args import ServerArgs
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.mem_cache.common import ComponentType, free_swa_out_of_window_slots
from sglang.srt.managers.micro_extend import (
    ExtendSpan,
    RequestTokenCursor,
    allocate_temporary_kv_reservation,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.mem_cache.kv_loc_plan import KVLocPlan
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    Mamba2AttnBackend,
    HybridLinearAttnBackend,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

MODEL = "/var/tmp/lfm3"
DEVICE = "cuda"
PORT = 29862
args = ServerArgs(
    model_path=MODEL,
    tokenizer_path=MODEL,
    trust_remote_code=True,
    dtype="float16",
    device=DEVICE,
    attention_backend="triton",
    prefill_attention_backend="triton",
    decode_attention_backend="triton",
    disable_cuda_graph=True,
    disable_radix_cache=True,
    skip_server_warmup=True,
    mem_fraction_static=0.65,
    context_length=8192,
    # Live row, transaction row, EXTEND oracle row, and full-sequence score oracle.
    max_running_requests=4,
    page_size=1,
    swa_full_tokens_ratio=0.8,
    disable_overlap_schedule=True,
)
args.resolve_once()
publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
torch.cuda.set_device(0)
init_distributed_environment(
    world_size=1,
    rank=0,
    local_rank=0,
    distributed_init_method=f"tcp://127.0.0.1:{PORT}",
    backend="nccl",
)
initialize_model_parallel()
model_config = ModelConfig.from_server_args(args)
runner = ModelRunner(
    model_config=model_config,
    mem_fraction_static=args.mem_fraction_static,
    gpu_id=0,
    nccl_port=PORT,
    server_args=args,
)
runner.alloc_memory_pool()
runner.init_attention_backends()
runner.eager_runner = EagerRunner(runner, run_warmup=False)
runner.prefill_cuda_graph_runner = None
runner.decode_cuda_graph_runner = None
pool = runner.req_to_token_pool
allocator = runner.token_to_kv_pool_allocator
assert allocator.page_size == 1 and isinstance(pool, type(runner.req_to_token_pool))
assert isinstance(runner.attn_backend, HybridLinearAttnBackend)
assert isinstance(runner.attn_backend.linear_attn_backend, Mamba2AttnBackend)

prompt = torch.load("/var/tmp/lfm3_ref/k4.npz", allow_pickle=False) if False else None
# Deterministic in-vocabulary input sequence; purpose is state-path parity, not semantic generation.
g = torch.Generator(device="cpu").manual_seed(0xE066)
token_ids = torch.randint(10, model_config.vocab_size - 1, (600,), generator=g).tolist()

sampling_params = SamplingParams(temperature=0.0, top_p=1.0, top_k=1, max_new_tokens=8)
req = Req(
    rid="micro-extend-c1",
    origin_input_text="",
    origin_input_ids=array("q", token_ids[:1]),
    sampling_params=sampling_params,
    vocab_size=model_config.vocab_size,
)
req.full_untruncated_fill_ids = array("q", token_ids[:1])
req.extend_end = 1
req.kv = ReqKvInfo()


def alloc_pair(n: int) -> torch.Tensor:
    loc = allocator.alloc(n)
    if loc is None:
        raise RuntimeError(f"not enough FULL+SWA KV for {n} slots")
    return loc


def alloc_conv() -> torch.Tensor:
    slot = pool.mamba_allocator.alloc(1)
    if slot is None:
        raise RuntimeError("no Conv state slot")
    pool.mamba_pool.clear_slots(pool.translate_mamba_indices(slot))
    return slot


def init_forward_batch(row: int, prefix_len: int, token_seq: list[int], write_loc: torch.Tensor, rid: str, mode=ForwardMode.EXTEND, return_logprob=False):
    n = len(token_seq)
    ids = torch.tensor(token_seq, dtype=torch.int64, device=DEVICE)
    req_indices = torch.tensor([row], dtype=torch.int64, device=DEVICE)
    seq_lens = torch.tensor([prefix_len + n], dtype=torch.int64, device=DEVICE)
    prefix = torch.tensor([prefix_len], dtype=torch.int32, device=DEVICE)
    ext = torch.tensor([n], dtype=torch.int32, device=DEVICE)
    batch = ForwardBatch(
        forward_mode=mode,
        batch_size=1,
        input_ids=ids,
        req_pool_indices=req_indices,
        seq_lens=seq_lens,
        out_cache_loc=write_loc,
        seq_lens_sum=prefix_len + n,
        orig_seq_lens=seq_lens.to(torch.int32),
        seq_lens_cpu=torch.tensor([prefix_len + n], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([row], dtype=torch.int64),
        return_logprob=return_logprob,
        is_prefill_only=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        sampling_info=SamplingBatchInfo(
            temperatures=torch.zeros((1, 1), dtype=torch.float32, device=DEVICE),
            top_ps=torch.ones((1,), dtype=torch.float32, device=DEVICE),
            top_ks=torch.ones((1,), dtype=torch.int32, device=DEVICE),
            min_ps=torch.zeros((1,), dtype=torch.float32, device=DEVICE),
            is_all_greedy=True,
            is_any_greedy=True,
            need_top_p_sampling=False,
            need_top_k_sampling=False,
            need_min_p_sampling=False,
            vocab_size=model_config.vocab_size,
            device=DEVICE,
        ),
        capture_hidden_mode=CaptureHiddenMode.NULL,
        return_hidden_states_before_norm=False,
        rids=[rid],
        lora_ids=[None],
        extend_num_tokens=n if mode.is_extend() else 0,
        extend_seq_lens=ext if mode.is_extend() else None,
        extend_prefix_lens=prefix if mode.is_extend() else None,
        extend_prefix_lens_cpu=[prefix_len] if mode.is_extend() else None,
        extend_seq_lens_cpu=[n] if mode.is_extend() else None,
        extend_logprob_start_lens_cpu=[0] if mode.is_extend() and return_logprob else ([n] if mode.is_extend() else None),
        extend_start_loc=torch.tensor([0], dtype=torch.int32, device=DEVICE) if mode.is_extend() else None,
        top_logprobs_nums=[0],
        token_ids_logprobs=[None],
        extend_input_logprob_token_ids_gpu=(
            torch.cat((ids[1:], ids[-1:])).to(torch.int64)
            if return_logprob and mode.is_extend()
            else None
        ),
        temperature=torch.ones((1, 1), dtype=torch.float32, device=DEVICE),
        top_p=torch.ones((1,), dtype=torch.float32, device=DEVICE),
        positions=torch.arange(prefix_len, prefix_len + n, dtype=torch.int32, device=DEVICE),
        num_token_non_padded=torch.tensor(n, dtype=torch.int32, device=DEVICE),
        global_num_token_non_padded_cpu=n,
    )
    batch.kv_loc_plan = runner.kv_index_translator.own_plan(batch)
    batch.kv_loc_plan.bind(batch, runner.kv_index_translator)
    return batch


def forward(
    row: int,
    prefix_len: int,
    ids: list[int],
    write_loc: torch.Tensor,
    rid: str,
    *,
    return_logprob=False,
    is_prefill_only=False,
):
    fb = init_forward_batch(
        row, prefix_len, ids, write_loc, rid, return_logprob=return_logprob
    )
    fb.kv_index_translator = runner.kv_index_translator
    fb.is_prefill_only = is_prefill_only
    result = runner.forward(fb)
    torch.cuda.synchronize()
    return result.logits_output, fb


def decode(row: int, position: int, token_id: int, write_loc: torch.Tensor, rid: str):
    fb = init_forward_batch(
        row, position, [token_id], write_loc, rid, mode=ForwardMode.DECODE
    )
    fb.kv_index_translator = runner.kv_index_translator
    fb.extend_num_tokens = 0
    fb.extend_seq_lens = None
    fb.extend_prefix_lens = None
    fb.extend_prefix_lens_cpu = None
    fb.extend_seq_lens_cpu = None
    fb.extend_logprob_start_lens_cpu = None
    fb.extend_start_loc = None
    fb.positions = torch.tensor([position], dtype=torch.int32, device=DEVICE)
    result = runner.forward(fb)
    torch.cuda.synchronize()
    return result.logits_output, fb


def write_row(row: int, loc: torch.Tensor, start: int):
    pool.req_to_token[row, start : start + len(loc)] = loc.to(torch.int32)


def snapshot():
    return {
        "req_rows_free": len(pool.free_slots),
        "full_free": allocator.full_available_size(),
        "swa_free": allocator.swa_available_size(),
        "conv_free": pool.mamba_allocator.available_size(),
    }

# Set up a real resident request through a direct ModelRunner EXTEND; no cache admission/checkpoint/eviction.
main_row = pool.alloc_rows(1)[0]
req.kv.req_pool_idx = main_row
main_conv = alloc_conv()
req.kv.mamba_pool_idx = main_conv[0]
pool.req_index_to_mamba_index_mapping[main_row] = main_conv[0]
base_len = 32
base_loc = alloc_pair(base_len)
write_row(main_row, base_loc, 0)
logits_output, _ = forward(main_row, 0, token_ids[:base_len], base_loc, req.rid)
logits = logits_output.next_token_logits.detach()
pending_sampled_token = int(logits.argmax(-1)[0].item())
live_token_ids = token_ids[:base_len] + [pending_sampled_token]
req.kv.kv_committed_len = req.kv.kv_allocated_len = base_len
req.already_computed = base_len

# Host reference: normal independent EXTEND on copied KV and copied Conv state.
def reference(candidate: list[int], prefix_len: int, pending: list[int]):
    row = pool.alloc_rows(1)[0]
    conv = None
    loc = None
    try:
        pool.req_to_token[row, :prefix_len].copy_(pool.req_to_token[main_row, :prefix_len])
        conv = alloc_conv()
        pool.copy_mamba_state(pool.translate_mamba_indices(main_conv), pool.translate_mamba_indices(conv))
        pool.req_index_to_mamba_index_mapping[row] = conv[0]
        loc = alloc_pair(len(pending))
        write_row(row, loc, prefix_len)
        ref_output, _ = forward(
            row,
            prefix_len,
            pending,
            loc,
            req.rid + "-oracle",
            return_logprob=True,
            is_prefill_only=True,
        )
        return (
            ref_output.next_token_logits.detach().cpu(),
            ref_output.input_token_logprobs.detach().float().cpu()[:-1],
            row,
            conv,
            loc,
        )
    except BaseException:
        if loc is not None:
            allocator.free(loc)
        if conv is not None:
            pool.mamba_allocator.free(conv)
        pool.req_index_to_mamba_index_mapping[row] = 0
        pool.free_rows([row])
        raise

# Seed Conv slots once and measure direct path latency against Micro-Extend below.


def sequence_score_oracle(token_sequence: list[int], name: str):
    """Return input-token scores from an independent full-sequence EXTEND."""
    row_ids = pool.alloc_rows(1)
    if row_ids is None:
        raise RuntimeError("no spare row for SequenceScore oracle")
    row = row_ids[0]
    conv = None
    loc = None
    try:
        conv = alloc_conv()
        pool.req_index_to_mamba_index_mapping[row] = conv[0]
        loc = alloc_pair(len(token_sequence))
        write_row(row, loc, 0)
        output, _ = forward(
            row,
            0,
            token_sequence,
            loc,
            req.rid + name,
            return_logprob=True,
            is_prefill_only=True,
        )
        return output.input_token_logprobs.detach().float().cpu()
    finally:
        if loc is not None:
            allocator.free(loc)
        if conv is not None:
            pool.req_index_to_mamba_index_mapping[row] = 0
            pool.mamba_allocator.free(conv.reshape(-1))
        pool.free_rows([row])


def decode_oracle(prefix_len: int, sampled_token: int, name: str):
    """Decode the live continuation and compare with a fresh full-sequence EXTEND."""
    oracle_ids = token_ids[:prefix_len] + [sampled_token]
    row_ids = pool.alloc_rows(1)
    if row_ids is None:
        raise RuntimeError("no spare row for Decode oracle")
    row = row_ids[0]
    conv = None
    loc = None
    decode_loc = None
    try:
        conv = alloc_conv()  # fresh zero Conv state; oracle recomputes full history
        pool.req_index_to_mamba_index_mapping[row] = conv[0]
        loc = alloc_pair(len(oracle_ids))
        write_row(row, loc, 0)
        oracle_output, _ = forward(row, 0, oracle_ids, loc, req.rid + name + "-oracle")
        oracle = oracle_output.next_token_logits.detach()
        decode_loc = alloc_pair(1)
        write_row(main_row, decode_loc, prefix_len)
        candidate, _ = decode(main_row, prefix_len, sampled_token, decode_loc, req.rid + name)
        error = (candidate.float().cpu() - oracle.float().cpu()).abs()
        return float(error.max()), float(error.mean()), int(candidate.argmax(-1)[0]) == int(oracle.argmax(-1)[0])
    finally:
        if decode_loc is not None:
            # The live row now owns the decoded KV slot, so do not free it.
            pass
        if loc is not None:
            allocator.free(loc)
        if conv is not None:
            pool.mamba_allocator.free(conv)
        pool.req_index_to_mamba_index_mapping[row] = 0
        pool.free_rows([row])


def decode_continue(name: str):
    """Compare normal Decode against Decode from an identical cloned prefix."""
    global logits, pending_sampled_token, live_token_ids
    prefix_len = int(req.kv.kv_committed_len)
    sampled_token = pending_sampled_token
    row_ids = pool.alloc_rows(1)
    if row_ids is None:
        raise RuntimeError("no spare row for independent Decode oracle")
    oracle_row = row_ids[0]
    oracle_conv = None
    oracle_loc = None
    decode_loc = None
    decode_slot_committed = False
    try:
        pool.req_to_token[oracle_row, :prefix_len].copy_(
            pool.req_to_token[main_row, :prefix_len]
        )
        oracle_conv = alloc_conv()
        pool.copy_mamba_state(
            pool.translate_mamba_indices(main_conv),
            pool.translate_mamba_indices(oracle_conv),
        )
        pool.req_index_to_mamba_index_mapping[oracle_row] = oracle_conv[0]
        oracle_loc = alloc_pair(1)
        write_row(oracle_row, oracle_loc, prefix_len)
        decode_loc = alloc_pair(1)
        write_row(main_row, decode_loc, prefix_len)
        started = time.perf_counter()
        actual_output, _ = decode(main_row, prefix_len, sampled_token, decode_loc, req.rid + name)
        actual = actual_output.next_token_logits.detach()
        decode_ms = (time.perf_counter() - started) * 1000.0
        oracle_output, _ = decode(
            oracle_row, prefix_len, sampled_token, oracle_loc, req.rid + name + "-oracle"
        )
        oracle = oracle_output.next_token_logits.detach()
        torch.cuda.synchronize()
        error = (actual.float().cpu() - oracle.float().cpu()).abs()
        # Only now transfer the decoded KV slot into the resident request.
        req.kv.kv_allocated_len = req.kv.kv_committed_len = prefix_len + 1
        req.already_computed = prefix_len + 1
        live_token_ids = live_token_ids[:prefix_len] + [sampled_token]
        pending_sampled_token = int(actual.argmax(-1)[0].item())
        live_token_ids.append(pending_sampled_token)
        req.full_untruncated_fill_ids = array("q", live_token_ids[:-1])
        req.output_ids = array("q", live_token_ids[len(req.origin_input_ids) : -1])
        if prefix_len + 1 > runner.sliding_window_size:
            req.kv.set_evicted_seqlen(
                ComponentType.SWA,
                prefix_len + 1 - runner.sliding_window_size,
            )
        logits = actual
        decode_slot_committed = True
        return {
            "case": name,
            "sampled_token": sampled_token,
            "max_abs_logit_error": float(error.max()),
            "mean_abs_logit_error": float(error.mean()),
            "next_token_equal": int(actual.argmax(-1)[0]) == int(oracle.argmax(-1)[0]),
            "latency_ms": decode_ms,
        }
    finally:
        if decode_loc is not None and not decode_slot_committed:
            allocator.free(decode_loc)
        if oracle_loc is not None:
            allocator.free(oracle_loc)
        if oracle_conv is not None:
            pool.req_index_to_mamba_index_mapping[oracle_row] = 0
            pool.mamba_allocator.free(oracle_conv.reshape(-1))
        pool.free_rows([oracle_row])


def run_case(name: str, prefix_len: int, delta: list[int], commit: bool):
    global main_conv, logits, pending_sampled_token, live_token_ids
    if prefix_len != int(req.kv.kv_committed_len):
        raise ValueError(f"live prefix mismatch: requested {prefix_len}, committed {req.kv.kv_committed_len}")
    # Request token cursor includes the most recently sampled token, while the
    # forward-computed cursor stops at the committed KV length. The pending
    # sample is therefore the first token in this EXTEND, not a new addition.
    if len(live_token_ids) != prefix_len + 1:
        raise RuntimeError("request token cursor does not contain exactly one pending sampled token")
    cursor = RequestTokenCursor(
        tuple(live_token_ids), forward_computed_len=prefix_len
    )
    tx_ids, span = cursor.plan(append_token_ids=delta)
    before = snapshot()
    reservation = allocate_temporary_kv_reservation(
        req=req,
        req_to_token_pool=pool,
        allocator=allocator,
        append_len=span.length,
        sliding_window_size=runner.sliding_window_size,
    )
    temp_row = reservation.req_pool_index
    # Allocation helper shares the committed historical row, COWs Conv state,
    # and places the temp slot in the pool's actual row->Mamba mapping.
    started = time.perf_counter()
    candidate_output, fb = forward(
        temp_row,
        prefix_len,
        list(tx_ids[span.start : span.stop]),
        reservation.allocated_indices,
        req.rid + "-" + name,
        return_logprob=True,
    )
    latency_ms = (time.perf_counter() - started) * 1000.0
    torch.cuda.synchronize()
    # Keep transaction resources live while the independent normal-EXTEND
    # oracle uses its own request row and Conv slot.
    candidate_logits = candidate_output.next_token_logits.detach()
    candidate_cpu = candidate_logits.float().cpu()
    input_logprobs = candidate_output.input_token_logprobs.float().cpu()[:-1]
    ref, reference_input_logprobs, ref_row, ref_conv, ref_loc = reference(
        list(tx_ids), prefix_len, list(tx_ids[span.start : span.stop])
    )
    error = (candidate_cpu - ref.float()).abs()
    score_error = (input_logprobs - reference_input_logprobs).abs()
    # Probe/CandidateScore read candidate-token probabilities from the final
    # position logits after the supplied text. Compare against an independently
    # recomputed full-sequence EXTEND's final logits.
    scored_candidate_ids = [104, 105]
    candidate_log_probs = torch.log_softmax(candidate_cpu[-1], dim=-1)
    reference_log_probs = torch.log_softmax(ref.float()[-1], dim=-1)
    candidate_prob_scores = candidate_log_probs[scored_candidate_ids]
    reference_prob_scores = reference_log_probs[scored_candidate_ids]
    candidate_probability_error = (candidate_prob_scores - reference_prob_scores).abs()
    full_score_reference = sequence_score_oracle(
        list(tx_ids), name + "-sequence-score-oracle"
    )
    # Input logprob rows score each input token after the first token. The
    # full-sequence oracle uses the same convention, so compare absolute token
    # positions [prefix_len + 1, prefix_len + 1 + count).
    score_start = prefix_len
    sequence_score_error = (
        input_logprobs
        - full_score_reference[score_start : score_start + len(input_logprobs)]
    ).abs()
    max_error = float(error.max())
    mean_error = float(error.mean())
    allocator.free(ref_loc)
    pool.mamba_allocator.free(ref_conv)
    pool.req_index_to_mamba_index_mapping[ref_row] = 0
    pool.free_rows([ref_row])
    if commit:
        reservation.commit(req=req, forward_span=span)
        main_conv = req.kv.mamba_pool_idx.reshape(1)
        req.already_computed = span.stop
        live_token_ids = list(tx_ids) + [pending_sampled_token]
        req.full_untruncated_fill_ids = array("q", list(tx_ids))
        req.output_ids = array("q", list(tx_ids[len(req.origin_input_ids) :]))
        req.extend_end = span.stop
        logits = candidate_logits
        pending_sampled_token = int(candidate_logits.argmax(-1)[0].item())
        # commit() already released the old slot and transferred the temporary one.
    else:
        reservation.release()
        assert req.kv.kv_committed_len == prefix_len
    after = snapshot()
    # Resume the same resident request by consuming its pending sampled token;
    # this is required after both Commit and Discard and mutates only the normal
    # decode continuation, never the discarded candidate suffix.
    decode_result = decode_continue(name + "-decode")
    print(json.dumps({
        "case": name,
        "prefix_len": prefix_len,
        "delta_len": len(delta),
        "commit": commit,
        "latency_ms": latency_ms,
        "max_abs_logit_error": max_error,
        "mean_abs_logit_error": mean_error,
        "candidate_score_max_abs_error": float(score_error.max()) if score_error.numel() else 0.0,
        "candidate_score_token_count": len(input_logprobs),
        "final_candidate_logprob_max_abs_error": float(candidate_probability_error.max()),
        "final_candidate_logprobs": [float(x) for x in candidate_prob_scores.tolist()],
        "oracle_final_candidate_logprobs": [float(x) for x in reference_prob_scores.tolist()],
        "sequence_score_max_abs_error": float(sequence_score_error.max()) if sequence_score_error.numel() else 0.0,
        "sequence_score_max_abs_error": float(sequence_score_error.max()) if sequence_score_error.numel() else 0.0,
        "next_token_equal": int(candidate_logits.argmax(-1)[0]) == int(ref.argmax(-1)[0]),
        "resources_before": before,
        "resources_after": after,
        "decode_continuation": decode_result,
    }), flush=True)
    return candidate_logits

# Pending sampled token at position 32 remains uncomputed at transaction entry.
# Each Discard resumes normal Decode with exactly that pending token.
for iteration in range(2):
    prefix = int(req.kv.kv_committed_len)
    run_case(
        f"short-discard-{iteration}",
        prefix,
        token_ids[prefix + 1 : prefix + 4],
        False,
    )
prefix = int(req.kv.kv_committed_len)
run_case("short-commit", prefix, token_ids[prefix + 1 : prefix + 4], True)

# Continue normal EXTEND to position 255, then cross the 256-token SWA boundary.
remaining = 255 - int(req.kv.kv_committed_len)
if remaining > 0:
    prefix = int(req.kv.kv_committed_len)
    run_case("advance-to-window", prefix, token_ids[prefix + 1 : 255], True)
prefix = int(req.kv.kv_committed_len)
run_case("cross-window-discard", prefix, token_ids[prefix + 1 : prefix + 6], False)
prefix = int(req.kv.kv_committed_len)
run_case("cross-window-commit", prefix, token_ids[prefix + 1 : prefix + 6], True)
# Execute real allocator SWA eviction for the now-long-lived request, then prove
# transactional extend uses only the retained active window and resumes Decode.
free_swa_out_of_window_slots(
    req,
    int(req.kv.kv_committed_len),
    sliding_window_size=runner.sliding_window_size,
    page_size=allocator.page_size,
    req_to_token_pool=pool,
    token_to_kv_pool_allocator=allocator,
    supports_prefix_sharing=False,
)
assert req.kv.get_evicted_seqlen(ComponentType.SWA) > 0
prefix = int(req.kv.kv_committed_len)
run_case("post-eviction-discard", prefix, token_ids[prefix + 1 : prefix + 4], False)
prefix = int(req.kv.kv_committed_len)
run_case("post-eviction-commit", prefix, token_ids[prefix + 1 : prefix + 4], True)
print("FINAL", json.dumps(snapshot()), "COMMITTED", req.kv.kv_committed_len, "EVICTED_SWA", req.kv.get_evicted_seqlen(ComponentType.SWA), "GPU", torch.cuda.memory_allocated())
