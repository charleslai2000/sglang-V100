#!/usr/bin/env python3
"""Start the target LFM3 ModelRunner and report its actual pool/backend identity."""
import os
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29861")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import torch
from sglang.srt.server_args import ServerArgs
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import SpawnRanks, get_device
from sglang.srt.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)

MODEL = "/var/tmp/lfm3"
args = ServerArgs(
    model_path=MODEL,
    tokenizer_path=MODEL,
    trust_remote_code=True,
    dtype="float16",
    device="cuda",
    attention_backend="triton",
    prefill_attention_backend="triton",
    decode_attention_backend="triton",
    disable_cuda_graph=True,
    disable_radix_cache=True,
    skip_server_warmup=True,
    mem_fraction_static=0.65,
    context_length=8192,
    max_running_requests=1,
    page_size=1,
    swa_full_tokens_ratio=0.8,
    disable_overlap_schedule=True,
)
args.resolve_once()
from sglang.srt.runtime_context import publish
publish(
    args,
    role="scheduler",
    ranks=SpawnRanks(world_rank=0, gpu_id=0, dp_rank=None),
)
torch.cuda.set_device(0)
init_distributed_environment(
    world_size=1,
    rank=0,
    local_rank=0,
    distributed_init_method="tcp://127.0.0.1:29861",
    backend="nccl",
)
initialize_model_parallel()
config = ModelConfig.from_server_args(args)
runner = ModelRunner(
    model_config=config,
    mem_fraction_static=args.mem_fraction_static,
    gpu_id=0,
    nccl_port=29861,
    server_args=args,
)
runner.alloc_memory_pool()
runner.init_attention_backends()
print("RUNNER", type(runner).__name__)
print("MODEL", type(runner.model).__name__, "BACKEND", type(runner.attn_backend).__name__)
print("ALLOCATOR", type(runner.token_to_kv_pool_allocator).__name__, "PAGE", runner.token_to_kv_pool_allocator.page_size)
print("REQPOOL", type(runner.req_to_token_pool).__name__, "CONV", type(runner.req_to_token_pool.mamba_pool).__name__)
print("SWINDOW", runner.sliding_window_size)
print("ALLOCATORS", type(runner.token_to_kv_pool_allocator.full_attn_allocator).__name__, type(runner.token_to_kv_pool_allocator.swa_attn_allocator).__name__)
print("CAPACITY", runner.token_to_kv_pool_allocator.full_available_size(), runner.token_to_kv_pool_allocator.swa_available_size(), runner.req_to_token_pool.mamba_allocator.available_size())
print("CUDA", torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
