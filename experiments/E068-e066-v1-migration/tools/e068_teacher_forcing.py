#!/usr/bin/env python3
"""Teacher-forcing reference shared by the E068 score and divergence oracles.

Adapted from the validated E066 oracle: the reference recomputes the exact
captured token sequence in fixed-size chunks and returns the causal input
logprobs plus the next-token full-vocabulary log-softmax.
"""
import json
import os

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29863")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import torch
from typing import NamedTuple


class TeacherForced(NamedTuple):
    log_probs: torch.Tensor   # log-softmax of the next-token distribution
    causal_logprobs: torch.Tensor  # entry i = logprob of token i+1
    raw_logits: torch.Tensor  # next-token logits before sampling policy

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.runtime_context import SpawnRanks, publish
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

def load_runner(
    master_port: int,
    *,
    page_size: int = 1,
    swa_full_tokens_ratio: float = 1.0,
    context_length: int = 16384,
    max_running_requests: int = 16,
):
    server_args = ServerArgs(
        model_path="/var/tmp/lfm3",
        tokenizer_path="/var/tmp/lfm3",
        trust_remote_code=True,
        dtype="float16",
        device="cuda",
        attention_backend="triton",
        prefill_attention_backend="triton",
        decode_attention_backend="triton",
        disable_cuda_graph=True,
        disable_radix_cache=True,
        skip_server_warmup=True,
        mem_fraction_static=0.82,
        context_length=context_length,
        max_running_requests=max_running_requests,
        page_size=page_size,
        swa_full_tokens_ratio=swa_full_tokens_ratio,
        disable_overlap_schedule=True,
    )
    server_args.resolve_once()
    publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    torch.cuda.set_device(0)
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{master_port}",
        backend="nccl",
    )
    initialize_model_parallel()
    config = ModelConfig.from_server_args(server_args)
    runner = ModelRunner(
        model_config=config,
        mem_fraction_static=0.82,
        gpu_id=0,
        nccl_port=master_port,
        server_args=server_args,
    )
    runner.alloc_memory_pool()
    runner.init_attention_backends()
    runner.eager_runner = EagerRunner(runner, run_warmup=False)
    runner.prefill_cuda_graph_runner = None
    runner.decode_cuda_graph_runner = None
    return runner, config


class _ReferenceTree:
    """Cache view for a standalone full recompute.

    The reference holds no prefix cache but keeps the model's real sliding
    window: the native extend allocation must retire window rows exactly as the
    service does, otherwise a long recompute exhausts the window pool.
    """

    def __init__(self, runner, req_to_token_pool, token_to_kv_pool_allocator):
        from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of

        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.page_size = token_to_kv_pool_allocator.page_size
        self.sliding_window_size = runner.sliding_window_size
        self._sub_pool = window_sub_pool_of(token_to_kv_pool_allocator)
        # Keep the full window behind the frontier: the standalone runner never
        # bound the service's retained length, and one extra retained token only
        # changes what is freed, never what attention reads.
        self._retain = runner.sliding_window_size

    def supports_swa(self) -> bool:
        return self._retain is not None

    def supports_prefix_sharing(self) -> bool:
        return False

    def supports_mamba(self) -> bool:
        return True

    request_mamba_only = False

    @property
    def swa_retain_window(self):
        return self._retain

    def window_lengths(self):
        return () if self._retain is None else ((self._sub_pool, self._retain),)

    def window_sub_pools(self):
        return () if self._retain is None else (self._sub_pool,)

    def window_retention(self, req):
        if self._retain is None:
            return ()
        return ((self._sub_pool, self._retain, self.swa_retain_floor(req)),)

    def swa_retain_floor(self, req, window=None):
        return None

    def maybe_hand_to_session(self, req) -> None:
        return None

    def prefix_device_indices(self, req):
        raise RuntimeError("the reference tree holds no prefix cache")

    def evict_for_alloc(self, demand) -> None:
        raise RuntimeError(f"reference pool exhausted: {demand}")

    def pretty_print(self) -> None:
        return None


def teacher_force(runner, config, tokens, rid, chunk_size=256):
    """Full recompute of `tokens` through the native extend path.

    Returns (next-token log-softmax over the full vocabulary, causal input
    logprobs) where entry i of the causal vector is the logprob of token i+1.
    Every chunk reuses one private request row and lets the native
    ``prepare_for_extend`` allocate and write its KV, so the reference is the
    same code path the service uses for a cold prefill.
    """
    from array import array

    from sglang.srt.managers.overlap_utils import resolve_forward_inputs
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
    from sglang.srt.sampling.sampling_params import SamplingParams

    pool = runner.req_to_token_pool
    allocator = runner.token_to_kv_pool_allocator
    storage = kv_storage_of(pool, allocator)
    params = SamplingParams(temperature=0, top_p=1, top_k=1, max_new_tokens=0)
    req = Req(
        rid=rid,
        origin_input_text=None,
        origin_input_ids=array("q", tokens),
        origin_input_ids_unpadded=array("q", tokens),
        sampling_params=params,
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
    # The first chunk's native extend allocation binds the row and state slot;
    # later chunks reuse that row with the KV they already wrote.
    budget = getattr(runner, "max_total_num_tokens", None)
    if budget is not None and budget < len(tokens):
        raise RuntimeError(
            f"teacher forcing needs {len(tokens)} token slots but the pool holds {budget}"
        )
    from sglang.srt.mem_cache.allocation import retire_window

    tree = _ReferenceTree(runner, pool, allocator)
    all_input_lps = []
    last_logits = None
    for start in range(0, len(tokens), chunk_size):
        end = min(start + chunk_size, len(tokens))
        req.prefix_len = start
        req.extend_end = end
        req.logprob_start_len = start
        if start > 0:
            req.kv.kv_allocated_len = req.kv.kv_committed_len = start
        batch = ScheduleBatch.init_new(
            [req],
            pool,
            allocator,
            tree,
            config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        batch.prepare_for_extend()
        resolve_forward_inputs(batch, None)
        forward = ForwardBatch.init_new(
            batch,
            runner,
            return_hidden_states_before_norm=False,
        )
        with forward_context(
            ForwardContext(attn_backend=runner.attn_backend), forward_batch=forward
        ):
            out = runner.forward(forward)
        torch.cuda.synchronize(runner.device)
        logits = out.logits_output
        last_logits = logits.next_token_logits.float()
        values = logits.input_token_logprobs
        if values is None:
            raise RuntimeError(f"chunk {start}:{end} produced no input logprobs")
        all_input_lps.extend(values.float().cpu().tolist())
        req.kv.kv_allocated_len = req.kv.kv_committed_len = end
        # Move the window frontier to the chunk end so the next allocation only
        # needs one window of live rows (a 2048-token chunk otherwise needs two
        # chunks of window space at once).
        retire_window(req, end, tree, eviction_interval=1)
    # The native extend reports one logprob per input position plus the
    # chunk-final "next token" slot, so a full sequence yields len(tokens)
    # entries; entry i is the logprob of token i+1 and the last slot is the
    # out-of-sequence dummy.
    if len(all_input_lps) not in (len(tokens) - 1, len(tokens)):
        raise RuntimeError(
            f"teacher forcing produced {len(all_input_lps)} causal logprobs, "
            f"expected {len(tokens) - 1} or {len(tokens)}"
        )
    raw = last_logits.detach().cpu()
    return TeacherForced(
        log_probs=torch.log_softmax(raw, dim=-1),
        causal_logprobs=torch.tensor(all_input_lps, dtype=torch.float32),
        raw_logits=raw,
    )
