from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# ---- E057: TileLang SM70 FP16 FULL prefill (opt-in) ----------------------
# Off unless explicitly requested; the Triton path stays the fallback.
_TL_PREFILL_ENABLED = os.environ.get("SGLANG_TL_PREFILL", "0") == "1"
_TL_PREFILL_BUCKETS = (1, 2, 4, 8, 16, 32)
# Fixed page-table width (context_length / page_size) so a forward never
# changes the kernel's specialization.
_TL_PREFILL_TABLE_WIDTH = int(os.environ.get("SGLANG_TL_PREFILL_TABLE_WIDTH", "144"))
_TL_PREFILL_STATS = {"calls": 0, "verify_calls": 0, "ctx_calls": 0, "ctx_us": 0.0,
                     "ctx_sync_calls": 0}
# Extends at or below this many new tokens stay on the Triton path.
_TL_PREFILL_MICRO_EXTEND_MAX = 10
# Micro-extend: the grouped split-KV verify kernel takes 1..10 new tokens.
_TL_VERIFY_BUCKETS = (1, 2, 4, 8)
_TL_VERIFY_MAX_TOKENS = 10
# Micro-extends go to the ordinary paged kernel by default. The grouped
# split-KV variant is 2-7x faster as a kernel but that is 1-4 ms of a 75-260 ms
# request, so it measured as parity end to end while costing ~45 s of startup
# JIT; it stays available for shapes where the kernel dominates.
_TL_VERIFY_ENABLED = os.environ.get("SGLANG_TL_VERIFY", "0") == "1"
_E064B_DEBUG_EXTEND = os.environ.get("SGLANG_E064B_DEBUG_EXTEND", "0") == "1"
_TL_PREFILL_DEBUG = os.environ.get("SGLANG_TL_PREFILL_DEBUG", "0") == "1"
# E064-B: the legacy extend-context builder copies the whole token address table
# and reads two device scalars per forward. Kept only so the two paths can be
# measured against each other in one binary.
_TL_PREFILL_LEGACY_CTX = os.environ.get("SGLANG_TL_PREFILL_LEGACY_CTX", "0") == "1"
# Debug-only page-range validation for the gathered page table (costs a sync).
_TL_PREFILL_VERIFY_PAGES = os.environ.get("SGLANG_TL_PREFILL_VERIFY_PAGES", "0") == "1"
# Isolation switches for the A/B runs: allocate fresh scratch per forward and
# write the attention output through a private buffer instead of in place.
_TL_PREFILL_NO_REUSE = os.environ.get("SGLANG_TL_PREFILL_NO_REUSE", "0") == "1"
_TL_PREFILL_NO_INPLACE = os.environ.get("SGLANG_TL_PREFILL_NO_INPLACE", "0") == "1"

# ---- E064-C: sliding-window extend fast paths ---------------------------
# The generic Triton extend kernel gives every SWA query the last `window`
# prefix keys plus all of its local predecessors, so a 2048-token chunk reads
# 255+2047 keys per query and a 1-token extend still pays a grid of
# (bs, heads, 1) blocks. Both fast paths below read exactly the model window
# (window_size + 1 keys, the query token included) from the SWA pool:
#   * <= _SWA_EXTEND_DECODE_MAX new tokens: the split-KV decode kernel, one row
#     per new token (its own window rail);
#   * more than that: the TileLang paged kernel, one page table row per request
#     covering only the window plus the new tokens.
_SWA_EXTEND_ENABLED = os.environ.get("SGLANG_TL_SWA_EXTEND", "1") == "1" and _TL_PREFILL_ENABLED
# The paged kernel bakes its batch extent, so the multi-token extend path hands
# it a bucket instead of the exact batch size.
_SWA_PAGED_BUCKETS = (1, 2, 4, 8, 16, 32)
_SWA_EXTEND_DECODE_MAX = int(
    os.environ.get("SGLANG_TL_SWA_EXTEND_DECODE_MAX", "64")
)
_SWA_EXTEND_DEBUG = os.environ.get("SGLANG_TL_SWA_EXTEND_DEBUG", "0") == "1"
# Verification mode: prove every rail slot still holds live SWA KV (costs a
# device readback) before trusting the fast path on a workload.
_SWA_EXTEND_VERIFY = os.environ.get("SGLANG_TL_SWA_EXTEND_VERIFY", "0") == "1"
_SWA_EXTEND_STATS = {"decode_calls": 0, "paged_calls": 0, "skipped": 0,
                     "rail_build": 0, "dead_slots": 0}

# ---- E061: TileLang SM70 FP16 FULL decode (opt-in) ----------------------
# Off unless requested. The Triton grouped split-KV kernel stays the default;
# on V100 the TileLang grouped decoder reaches the fp16 tensor cores while the
# Triton grouped decode runs on the FMA path, which is worth ~1.7x on the
# per-layer attention kernel at 32K context / b32 (E061).
_TL_DECODE_ENABLED = os.environ.get("SGLANG_TL_DECODE", "0") == "1"
# Exact decode batch sizes only: the kernel bakes its batch as a constant, and
# these are the sizes SGLang captures decode CUDA graphs for. Any other batch
# stays on Triton instead of paying a fresh JIT.
_TL_DECODE_BATCHES = (1, 2, 4, 8, 12, 16, 24, 32)
_TL_DECODE_STATS = {"calls": 0, "skipped": 0}
_TL_SHARED_VERIFY = os.environ.get("SGLANG_TL_SHARED_VERIFY", "0") == "1"
_TL_DECODE_DEBUG = os.environ.get("SGLANG_TL_DECODE_DEBUG", "0") == "1"
# Measurement-only: sample this many decode forwards and log the batch's real
# physical page sharing. Off by default; it copies the page table to the host.
_TL_DECODE_SHARE_STEPS = int(os.environ.get("SGLANG_TL_DECODE_SHARE_STEPS", "0"))
_TL_SHARE_GROUP = 8
# ---- E062: shared-prefix (Hydragen) decode, opt-in ----------------------
# Groups of _TL_SHARE_GROUP consecutive requests that share physical KV pages
# compute the common prefix once with 8 requests x GQA heads folded into one
# 32-row tile. ``None`` batch sizes that are not a multiple of the group size
# stay on the E061 per-request kernel.
_TL_SHARED_ENABLED = os.environ.get("SGLANG_TL_SHARED_DECODE", "0") == "1"
# Groups are 8 consecutive batch rows, so a batch whose prefix families arrive
# interleaved splits every family across groups and the on-device LCP finds
# nothing. Re-ordering the rows by prefix identity (a device-side stable sort
# published with the rest of the metadata) packs each family into its own group;
# the kernels read the permuted page table and the merged output is scattered
# back, so no scheduler or cache state changes.
# Measured on the E063 integrated load (b32, 32K): packing is +1.0% decode time
# when the batch already holds one prefix family and -10.5% when four families
# arrive interleaved, so it is on by default.
_TL_SHARED_SORT_ROWS = os.environ.get("SGLANG_TL_SHARED_SORT_ROWS", "1") == "1"
_TL_SHARED_SORT_LEVELS = 4


def _tl_decode_model_ok(model_config) -> bool:
    """LFM3 on SM70 only, the same validated boundary as the prefill path."""
    if not _TL_DECODE_ENABLED:
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 7:
        return False
    hf = getattr(model_config, "hf_config", None)
    return getattr(hf, "model_type", None) == "lfm3"


# The window rail was validated against LFM3's geometry only (6 full + 5
# sliding layers, window 256, 16/4 heads, head_dim 128, page 256) on SM70. Other
# hybrid models keep the generic extend kernel until they are measured.
_SWA_EXTEND_VERIFIED_WINDOW = 256
_SWA_EXTEND_VERIFIED_HEAD_DIM = 128
_SWA_EXTEND_VERIFIED_PAGE = 256


def _tl_swa_extend_model_ok(model_config, window_keys, page_size) -> bool:
    """LFM3 on SM70 with the validated geometry, and nothing else."""
    if not _SWA_EXTEND_ENABLED:
        return False
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    if major != 7 or minor != 0:
        return False
    hf = getattr(model_config, "hf_config", None)
    if getattr(hf, "model_type", None) != "lfm3":
        return False
    if getattr(hf, "num_attention_heads", None) != 16:
        return False
    if getattr(hf, "num_key_value_heads", None) != 4:
        return False
    based = window_keys
    if based != _SWA_EXTEND_VERIFIED_WINDOW:
        return False
    if int(page_size or 0) != _SWA_EXTEND_VERIFIED_PAGE:
        return False
    return True


def _tl_prefill_model_ok(model_config) -> bool:
    """LFM3 on SM70 only: the kernel's geometry and page identity were
    validated there and nowhere else."""
    if not _TL_PREFILL_ENABLED:
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 7:
        return False
    hf = getattr(model_config, "hf_config", None)
    return getattr(hf, "model_type", None) == "lfm3"

if _TL_PREFILL_ENABLED:
    from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged import (
        get_paged_kernel,
    )
    from sglang.srt.layers.attention.tilelang_fa_v100._paged_adapter import (
        paged_forward,
    )

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import torch
import triton

from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
from sglang.kernels.ops.attention.mla_kv_pack_quantize_fp8 import (
    mla_kv_pack_quantize_fp8,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_config import (
    AttentionArch,
    is_dspark_draft,
    is_kimi_k3,
    is_qwen3_5,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.verify_mask import VerifyMask, maybe_create_verify_mask
from sglang.srt.layers.dcp import (
    cp_lse_ag_out_rs_mha,
    create_triton_kv_indices_for_dcp_triton,
    get_dcp_lens,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv_loc_plan import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    cuda_graph_fully_disabled,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule, get_spec
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc
from sglang.srt.speculative.spec_utils import (
    draft_kv_indices_buffer_width,
    draft_kv_indices_used_len,
    generate_draft_decode_kv_indices,
    generate_draft_decode_window_kv_indices,
    resolve_draft_decode_window,
)
from sglang.srt.utils import (
    get_bool_env_var,
    get_device_core_count,
    get_int_env_var,
    is_cuda,
    is_gfx95_supported,
    is_gfx942_supported,
    is_hip,
    is_xpu,
    next_power_of_2,
)

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_gfx942 = is_gfx942_supported()
_is_xpu = is_xpu()

if _is_cuda:
    from sgl_kernel.utils import is_arch_support_pdl

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv_loc_plan import KVLocPlan
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpecInput


_MLA_DECODE_MIN_BLOCK_KV = 32


def _mla_decode_kv_splits_cap(
    base_max_kv_splits: int, sm_count: int, max_context_len: int
) -> int:
    if sm_count <= 0:
        return base_max_kv_splits
    sm_cap = next_power_of_2(sm_count)
    ctx_cap = next_power_of_2(triton.cdiv(max_context_len, _MLA_DECODE_MIN_BLOCK_KV))
    return max(base_max_kv_splits, min(sm_cap, ctx_cap))


def _should_use_verify_shared_kv(model_config, topk, use_mla, use_verify_splitkv):
    if not is_gfx95_supported() or topk != 1:
        return False
    if use_mla:
        return is_kimi_k3(model_config.hf_config)
    if is_dspark_draft(model_config.hf_config):
        return use_verify_splitkv
    return (
        use_verify_splitkv
        and is_qwen3_5(model_config.hf_config)
        and model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        )
        == 1
    )


def logit_capping_mod(logit_capping_method, logit_cap):
    # positive logit_cap -> tanh cap
    if logit_capping_method == "tanh":
        return logit_cap
    else:
        raise ValueError()


@dataclass
class ForwardMetadata:
    attn_logits: torch.Tensor
    attn_lse: torch.Tensor
    max_extend_len: int
    num_kv_splits: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    qo_indptr: torch.Tensor
    custom_mask: torch.Tensor
    mask_indptr: torch.Tensor
    # Sliding window
    window_kv_indptr: torch.Tensor
    window_kv_indices: torch.Tensor
    window_num_kv_splits: torch.Tensor
    window_kv_offsets: torch.Tensor
    # Separate attn_logits for SWA layers when v_head_dim differs
    swa_attn_logits: Optional[torch.Tensor] = None
    # full->SWA translated out_cache_loc (SWA KV-store write target)
    swa_out_cache_loc: Optional[torch.Tensor] = None
    # Deterministic extend: window KV lists padded to absolute tile boundaries
    aligned_window_kv_indptr: Optional[torch.Tensor] = None
    aligned_window_kv_indices: Optional[torch.Tensor] = None
    # Lean decode (persistent-grid partial-result buffers)
    lean_Mp: Optional[torch.Tensor] = None
    lean_Lp: Optional[torch.Tensor] = None
    lean_Op: Optional[torch.Tensor] = None
    lean_locks: Optional[torch.Tensor] = None
    # One int32, set by get_num_kv_splits when the decode seq lens are uneven
    uneven_batch: Optional[torch.Tensor] = None


class TritonAttnBackend(AttentionBackend):
    # CUDA-graph replay rebuilds metadata from preallocated kv_indptr/kv_indices
    # buffers; it never reads seq_lens_cpu / seq_lens_sum.
    needs_cpu_seq_lens: bool = False

    # kv_indptr/qo_indptr are preallocated at (req pool + 1); an extend batch
    # can never carry more seqs than the pool.
    extend_dummy_seqs_capped_by_req_pool: bool = True

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        *,
        dllm_fa4: bool = False,
    ):
        # Lazy import to avoid the initialization of cuda context
        from sglang.kernels.ops.attention.decode_attention import (
            _LEAN_BLOCK_M,
            _lean_decode_launch_params,
            decode_attention_fwd,
            lean_capture_policy,
            lean_decode_seqlen_gate,
        )
        from sglang.kernels.ops.attention.extend_attention import (
            align_window_kv_to_tiles,
            build_unified_kv_indices,
            can_use_dense_prefill_fp8,
            dense_prefill_attention_fwd,
            extend_attention_fwd,
            extend_attention_fwd_unified,
        )
        from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd
        from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd

        super().__init__()

        self._tl_prefill_warmed = False
        self._tl_prefill_ctx = None
        self._tl_prefill_ctx_batch = None
        # Reused per-shape scratch: page-first column offsets, the [3, bucket+1]
        # padding plan buffer and the [bucket, width] page table.
        self._tl_page_offsets = {}
        self._tl_plan_buffers = {}
        self._tl_table_buffers = {}
        self._tl_prefill_pages_proven = False
        # E064-C SWA extend: per-forward rail (decode path) and page table
        # (paged path), both reused by every sliding-window layer of the forward.
        self._swa_extend_state = None
        self._swa_extend_batch = None
        self._swa_extend_window = None
        self._swa_extend_split_bufs = {}
        self._swa_extend_paged = None
        self._swa_stage = {}
        self._swa_extend_paged_warmed = False
        # Decided after page_size / sliding_window_size are parsed below.
        self._swa_extend_ok = False
        self._tl_decode_ok = _tl_decode_model_ok(
            getattr(model_runner, "model_config", None)
        )
        self._tl_shared_ok = _TL_SHARED_ENABLED and self._tl_decode_ok
        self._tl_shared_kernels = {}
        self._tl_shared_state = {}
        self._tl_decode_kernels = {}
        self._tl_decode_states = {}
        self._tl_decode_offsets = None
        self._tl_decode_share_left = _TL_DECODE_SHARE_STEPS
        self._tl_decode_lut = None
        self._tl_decode_width = None
        self.model_config = getattr(model_runner, "model_config", None)
        self.decode_attention_fwd = torch.compiler.disable(decode_attention_fwd)
        # Work-Centric (Lean) Attention activation. None => auto-gate from host-side
        # seqlen metadata in forward_decode; True/False => explicit override.
        self.enable_lean_attention = get_exec().kernel.enable_lean_attention
        self._lean_decode_seqlen_gate = lean_decode_seqlen_gate
        self._lean_capture_policy = lean_capture_policy
        self.extend_attention_fwd = torch.compiler.disable(extend_attention_fwd)
        self.extend_attention_fwd_unified = torch.compiler.disable(
            extend_attention_fwd_unified
        )
        self.build_unified_kv_indices = torch.compiler.disable(build_unified_kv_indices)
        self.align_window_kv_to_tiles = torch.compiler.disable(align_window_kv_to_tiles)
        # Dense (non-absorbed) MLA prefill over a materialized prefix; see
        # handle_attention_triton for when the dispatcher selects it.
        self.dense_prefill_attention_fwd = torch.compiler.disable(
            dense_prefill_attention_fwd
        )
        self.can_use_dense_prefill_fp8 = can_use_dense_prefill_fp8
        # Cumulative full sequence lengths addressing the one-shot K/V; built
        # on first use per forward and reset by init_forward_metadata.
        self._dense_one_shot_kv_indptr = None
        # Split-KV EAGLE-verify kernel; enabled below once topk is known (valid only at topk == 1).
        self.verify_splitkv_fwd = torch.compiler.disable(verify_splitkv_fwd)
        # Grouped-head split-KV verify kernel for MLA or one shared local KV head.
        self.verify_shared_kv_fwd = torch.compiler.disable(verify_shared_kv_fwd)

        # Parse args
        self.skip_prefill = skip_prefill
        max_bs = model_runner.req_to_token_pool.size
        self.sliding_window_size = model_runner.sliding_window_size
        self._swa_extend_ok = _tl_swa_extend_model_ok(
            getattr(model_runner, "model_config", None),
            int(self.sliding_window_size) + 1 if self.sliding_window_size else 0,
            getattr(model_runner, "page_size", 1) or 1,
        )
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.token_to_kv_pool_allocator = model_runner.token_to_kv_pool_allocator
        self.use_sliding_window_kv_pool = isinstance(self.token_to_kv_pool, SWAKVPool)
        # Lets the Triton wrappers specialize on PAGE_SIZE; page_size=1 is
        # byte-identical to the slot-based envelope.
        self.page_size = getattr(model_runner, "page_size", 1) or 1
        self.kv_index_translator = model_runner.kv_index_translator
        self.num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.dllm_block_size = (
            model_runner.decode_num_tokens_per_req()
            if get_exec().dllm.dllm_algorithm is not None
            else None
        )
        self.target_verify_num_tokens_per_req = model_runner.decode_num_tokens_per_req()
        self.speculative_num_steps = get_spec().speculative_num_steps
        self.topk = get_spec().speculative_eagle_topk or 0
        # Split-KV verify is bit-equivalent only for a pure-causal chain (topk==1)
        # and is gfx95-only; else fall back to extend_attention_fwd.
        self.use_verify_splitkv = (
            is_gfx95_supported()
            and envs.SGLANG_ENABLE_SPLITKV_VERIFY.get()
            and self.topk == 1
        )
        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA
        # The grouped-head verify kernel is tuned for Kimi-K3 MLA and Qwen3.5
        # GQA with exactly one TP-local KV head.
        self.use_verify_shared_kv = _should_use_verify_shared_kv(
            model_runner.model_config,
            self.topk,
            self.use_mla,
            self.use_verify_splitkv,
        )
        # TODO: this logic should be fixed in non-hip platform
        self.is_hip_dspark_draft = (
            _is_hip
            and model_runner.is_draft_worker
            and model_runner.spec_algorithm.is_dspark()
        )
        if self.is_hip_dspark_draft:
            # Drafts never join the dcp group so we ignore it
            self.dcp_size = 1
            self.dcp_rank = 0
        else:
            self.dcp_size = get_parallel().attn_dcp_size
            self.dcp_rank = get_parallel().attn_dcp_rank
        self.num_head = (
            model_runner.model_config.get_max_num_attention_heads()
            // get_parallel().attn_tp_size
        ) * self.dcp_size
        self.num_kv_head = model_runner.model_config.get_num_kv_heads(
            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
        )
        mla_config = model_runner.model_config
        self.use_dense_fp8_chunked_prefill = (
            self.use_mla
            and is_gfx95_supported()
            and envs.SGLANG_TRITON_DENSE_PREFILL_ATTN.get()
            and envs.SGLANG_TRITON_FP8_PREFILL_ATTN.get()
            and model_runner.kv_cache_dtype == torch.float8_e4m3fn
            and self.num_head == 12
            and mla_config.qk_nope_head_dim + mla_config.qk_rope_head_dim == 192
            and mla_config.v_head_dim == 128
            and mla_config.kv_lora_rank == 512
        )
        # forward_mha discovers these hooks dynamically. Hiding them when the
        # exact Kimi-K3 FP8 configuration is absent keeps all other models on
        # their existing code paths.
        if not self.use_dense_fp8_chunked_prefill:
            self.prepare_chunked_prefill_qkv = None
            self.pack_prefix_chunk_kv = None
        # The decode kernel's "// Lv" stride trick requires attn_logits.shape[-1]
        # to exactly match the layer's v_head_dim, so hybrid SWA models with
        # differing SWA/full v_head_dim need a second buffer for SWA layers.
        full_v_head_dim = model_runner.model_config.v_head_dim
        swa_v_head_dim = model_runner.model_config.swa_v_head_dim
        if self.sliding_window_size is not None and swa_v_head_dim != full_v_head_dim:
            self.v_head_dim = full_v_head_dim
            self.swa_v_head_dim = swa_v_head_dim
        elif mambaish_config(model_runner.model_config) is not None:
            # For hybrid linear models, layer_id = 0 may not be full attention
            # (e.g. NemotronH's full-attn layers are [5,12,19,...]). mambaish_config
            # unions mamba2 (NemotronH/FalconH1/...), hybrid-GDN, kimi-linear, and
            # linear-attn specs, so we ask get_v_head_dim() instead of indexing
            # layer 0, which is not guaranteed to be a full-attention layer.
            self.v_head_dim = model_runner.token_to_kv_pool.get_v_head_dim()
            self.swa_v_head_dim = None
        else:
            # Use start_layer instead of 0 to handle pipeline parallelism.
            # In PP, start_layer may be > 0, so layer 0 isn't in this stage's buffer.
            self.v_head_dim = model_runner.token_to_kv_pool.get_value_buffer(
                model_runner.token_to_kv_pool.start_layer
            ).shape[-1]
            self.swa_v_head_dim = None
        self.max_context_len = model_runner.model_config.context_len
        self.device = model_runner.device
        self.device_core_count = get_device_core_count(model_runner.gpu_id)
        # Lean decode persistent-grid size (depends only on head architecture).
        kv_group_num = self.num_head // self.num_kv_head
        self.lean_total_programs, _, _ = _lean_decode_launch_params(
            self.num_kv_head, kv_group_num
        )
        # BLOCK_M for Lean partial-result buffers; kept as an attribute so the
        # cuda-graph / eager buffer allocators (separate methods) can size them.
        self.lean_block_m = _LEAN_BLOCK_M
        self.static_kv_splits = get_bool_env_var(
            "SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS", "false"
        )
        self.max_kv_splits = get_exec().kernel.triton_attention_num_kv_splits
        if self.use_mla and not _is_xpu:
            self.max_kv_splits = _mla_decode_kv_splits_cap(
                self.max_kv_splits,
                self.device_core_count,
                self.max_context_len,
            )
            if _is_gfx942:
                # gfx942's 304 CUs round up to 512 splits, doubling the persistent
                # fp32 attn_logits buffer to ~4 GiB on Kimi-K2.6 and faulting in
                # ROCm graph replay; pin to 256 to match validated gfx950 behavior.
                self.max_kv_splits = min(self.max_kv_splits, 256)
        if _is_cuda:
            self.use_pdl = is_arch_support_pdl()
        else:
            self.use_pdl = False

        self.allow_bidirectional_attention_in_extend = (
            # BCG captures one complete prefill forward. It is therefore safe
            # for encoder-style attention, unlike the other CUDA graph modes
            # that can split or pad requests. Eager prefill remains supported
            # as before.
            (
                cuda_graph_fully_disabled()
                or check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)
            )
            and get_schedule().chunked_prefill_size == -1
        )

        self.enable_deterministic = (
            get_exec().deterministic.enable_deterministic_inference
        )

        if self.enable_deterministic:
            # Fixed split tile size for batch invariance
            self.split_tile_size = get_int_env_var(
                "SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE", 256
            )
            self.static_kv_splits = False
        else:
            self.split_tile_size = get_exec().kernel.triton_attention_split_tile_size

        if self.split_tile_size is not None:
            self.max_kv_splits = (
                self.max_context_len + self.split_tile_size - 1
            ) // self.split_tile_size

        assert not (
            model_runner.sliding_window_size is not None
            and model_runner.model_config.is_encoder_decoder
        ), "Sliding window and cross attention are not supported together"

        # TODO(Jianan Ji): verify behavior when kv_indptr_buf is provided and sliding window is enabled
        if kv_indptr_buf is None:
            self.kv_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=model_runner.device
            )
        else:
            self.kv_indptr = kv_indptr_buf

        # Sliding window may need a second buffer for interleaved attention types
        self.window_kv_indptr = None
        if self.sliding_window_size is not None and self.sliding_window_size > 0:
            if kv_indptr_buf is None:
                self.window_kv_indptr = torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=model_runner.device
                )
            else:
                self.window_kv_indptr = torch.zeros_like(kv_indptr_buf)

        if not self.skip_prefill:
            self.qo_indptr = torch.zeros(
                (max_bs + 1,),
                dtype=torch.int32 if dllm_fa4 else torch.int64,
                device=model_runner.device,
            )

            self.mask_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int64, device=model_runner.device
            )

        self.forward_metadata: ForwardMetadata = None
        self._verify_mask = None
        # Tree-mask scratch is fetched from the target backend only.
        self.is_draft_runner = model_runner.is_draft_worker

        # Auto-detect BLOCK_M that extend_attention kernel will use for this model.
        # This is used by the scheduler's tile-budget admission logic to match
        # the kernel's actual tile size.
        head_dim = model_runner.model_config.head_dim
        from sglang.kernels.ops.attention.extend_attention import (
            _get_block_sizes_for_extend_attention,
        )

        _, _, _, block_m, _, _ = _get_block_sizes_for_extend_attention(
            Lq=head_dim, Lv=head_dim
        )
        self.extend_attention_block_m = block_m
        if dllm_fa4:
            from sglang.srt.dllm.attention import DllmFlashAttention

            self.dllm_attention = DllmFlashAttention(self)
            self.supports_prefill_cuda_graph_max_context_size = True
        if self._tl_decode_ok:
            self._tl_decode_warm_all()

    def _tl_decode_warm_all(self) -> None:
        """Compile every decode kernel before graph capture starts.

        A JIT inside decode-capture both violates the capture contract and cost
        ~5 minutes of extra startup when E061 first tried it: each captured
        batch size compiled its own kernel pair mid-capture.
        """
        import time as _time

        from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
            get_paged_decode_kernels,
        )

        pool = self.token_to_kv_pool
        page = self.page_size
        heads = self.num_head
        heads_kv = self.num_kv_head
        dim = getattr(pool, "head_dim", self.v_head_dim)
        num_pages = (int(pool.size) + page) // page
        started = _time.perf_counter()
        for rows in _TL_DECODE_BATCHES:
            partial, combine, _max_splits = get_paged_decode_kernels(
                batch=rows,
                heads=heads,
                heads_kv=heads_kv,
                dim=dim,
                page_size=page,
                num_pages=num_pages,
                max_blocks=self._tl_decode_page_width(),
                # 32 query rows x 256 threads is the measured V100 optimum: 64
                # wastes twice the tensor-core M tiles, 16 cannot fill the warps.
                block_m=32,
                threads=256,
            )
            self._tl_decode_kernels[(rows, heads, heads_kv, dim, num_pages)] = (
                partial,
                combine,
            )
            # Same reason as the shared scratch below: capture allocations come
            # from the graph's private pool, so the tables are created first.
            self._tl_decode_state(rows, self.device)
        if self._tl_shared_ok:
            for rows in _TL_DECODE_BATCHES:
                if rows >= _TL_SHARE_GROUP and rows % _TL_SHARE_GROUP == 0:
                    self._tl_shared_kernels_for(rows)
                    # Allocated here, never inside a graph capture: capture
                    # allocations come from the graph's private pool.
                    groups = rows // _TL_SHARE_GROUP
                    self._tl_shared_state[rows] = {
                        "start_pages": torch.zeros(
                            rows, dtype=torch.int32, device=self.device
                        ),
                        "suffix_lens": torch.zeros(
                            rows, dtype=torch.int32, device=self.device
                        ),
                        "shared_tokens": torch.zeros(
                            groups, dtype=torch.int32, device=self.device
                        ),
                        # Row packing scratch, only touched when sorting is on.
                        "order": torch.arange(
                            rows, dtype=torch.int32, device=self.device
                        ),
                        "inverse": torch.arange(
                            rows, dtype=torch.int32, device=self.device
                        ),
                        "table": torch.zeros(
                            rows, self._tl_decode_page_width(),
                            dtype=torch.int32, device=self.device,
                        ),
                        "seq": torch.zeros(
                            rows, dtype=torch.int32, device=self.device
                        ),
                    }
        logger.info(
            "TileLang decode warmed %d batches (heads=%d kv_heads=%d dim=%d "
            "pages=%d width=%d, shared=%s) in %.1fs",
            len(_TL_DECODE_BATCHES), heads, heads_kv, dim, num_pages,
            self._tl_decode_page_width(), self._tl_shared_ok,
            _time.perf_counter() - started,
        )

    def get_num_kv_splits(
        self,
        num_kv_splits: torch.Tensor,
        seq_lens: torch.Tensor,
        uneven_batch: Optional[torch.Tensor] = None,
    ):
        num_token, num_seq = num_kv_splits.shape[0], seq_lens.shape[0]
        # NOTE(alcanderian): Considering speculative_decodeing,
        # num_kv_splits.shape[0] will be topk * real_num_token.
        # And the real_num_token is num_seq in decoding phase.
        num_group = num_token // num_seq

        assert num_group * num_seq == num_token, (
            f"num_seq({num_seq}), num_token({num_token}), something goes wrong!"
        )

        if (
            self.static_kv_splits or self.device_core_count <= 0
        ) and not self.enable_deterministic:
            num_kv_splits.fill_(self.max_kv_splits)
            return

        if self.split_tile_size is not None and self.enable_deterministic:
            if num_group > 1:
                expanded_seq_lens = seq_lens.repeat_interleave(num_group)
            else:
                expanded_seq_lens = seq_lens

            num_kv_splits[:] = (
                expanded_seq_lens + self.split_tile_size - 1
            ) // self.split_tile_size
            return

        if num_seq < 256:
            SCHEDULE_SEQ = 256
        else:
            SCHEDULE_SEQ = triton.next_power_of_2(num_seq)

        get_num_kv_splits_triton[(1,)](
            num_kv_splits,
            seq_lens,
            num_seq,
            num_group,
            self.num_head,
            self.num_kv_head,
            self.max_kv_splits,
            self.device_core_count,
            MAX_NUM_SEQ=SCHEDULE_SEQ,
            uneven_batch_ptr=uneven_batch,
        )

    def _dcp_lens(self, lens: torch.Tensor, start: Optional[torch.Tensor] = None):
        return get_dcp_lens(lens, self.dcp_size, self.dcp_rank, start)

    def _dcp_kv_indices(
        self,
        req_pool_indices: torch.Tensor,
        lens: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: Optional[torch.Tensor] = None,
        kv_start_idx: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Build per-DCP-rank sharded KV indptr/indices. eager passes kv_indices=None
        # (fresh tensor); cuda-graph passes an address-stable buffer to fill in place.
        dcp_lens = self._dcp_lens(lens, kv_start_idx)
        kv_indptr[1 : len(req_pool_indices) + 1] = torch.cumsum(dcp_lens, dim=0)
        kv_indptr = kv_indptr[: len(req_pool_indices) + 1]
        if kv_indices is None:
            kv_indices = torch.empty(
                int(dcp_lens.sum().item()), dtype=torch.int64, device=self.device
            )
        create_triton_kv_indices_for_dcp_triton[(len(req_pool_indices),)](
            self.req_to_token,
            req_pool_indices,
            dcp_lens,
            kv_indptr,
            kv_start_idx,
            kv_indices,
            self.req_to_token.stride(0),
            self.dcp_size,
            self.dcp_rank,
        )
        return kv_indptr, kv_indices, dcp_lens

    def _fill_kv_indptr_and_indices(
        self,
        plan: KVLocPlan,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_indptr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if kv_indptr is None:
            kv_indptr = self.kv_indptr[: bs + 1]
        kv_indptr[1:] = torch.cumsum(seq_lens, dim=0)
        self.kv_index_translator.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens[:bs],
            indptr=kv_indptr,
            out=kv_indices,
        )
        return kv_indptr

    def _update_decode_kv_buffers(
        self,
        plan: KVLocPlan,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ):
        """Fill KV (and SWA) cuda-graph buffers for decode/idle mode.

        Returns ``(kv_indptr, window_kv_indptr, window_kv_lens, num_kv_splits_lens)``
        where ``window_kv_lens`` is ``None`` when sliding-window is disabled and
        ``num_kv_splits_lens`` is the per-request length used to size kv splits
        (per-DCP-rank length clamped to >=1 when DCP is enabled, full seq_lens
        otherwise).
        """
        seq_lens = seq_lens[:bs]
        req_pool_indices = req_pool_indices[:bs]
        if self.dcp_size > 1:
            # DCP: per-rank sharded; write into the same cuda-graph buffers
            # _build_cuda_graph_forward_metadata reads back.
            _, _, dcp_seq_lens = self._dcp_kv_indices(
                req_pool_indices,
                seq_lens,
                self.kv_indptr,
                self.cuda_graph_kv_indices,
                None,
            )
            kv_indptr = self.kv_indptr[: bs + 1]
            num_kv_splits_lens = dcp_seq_lens.clamp_min(1)
        else:
            kv_indptr = self._fill_kv_indptr_and_indices(
                plan, bs, seq_lens, req_pool_indices, self.cuda_graph_kv_indices
            )
            num_kv_splits_lens = seq_lens
        window_kv_indptr = self.window_kv_indptr
        window_kv_lens = None
        if self.sliding_window_size is not None and self.sliding_window_size > 0:
            window_kv_indptr, _, window_kv_lens, _ = update_sliding_window_buffer(
                self.window_kv_indptr,
                self.kv_index_translator,
                plan,
                req_pool_indices,
                self.sliding_window_size,
                seq_lens,
                bs,
                token_to_kv_pool=self.token_to_kv_pool,
                window_kv_indices=self.cuda_graph_window_kv_indices,
            )
        return kv_indptr, window_kv_indptr, window_kv_lens, num_kv_splits_lens

    def _target_verify_num_tokens_per_req(self, spec_info: Optional[SpecInput]) -> int:
        # Runtime metadata may vary by step; nonpositive means use capture width.
        if spec_info is None or spec_info.num_tokens_per_req <= 0:
            return self.target_verify_num_tokens_per_req
        return spec_info.num_tokens_per_req

    def _update_target_verify_buffers(
        self,
        plan: KVLocPlan,
        bs: int,
        seq_lens: torch.Tensor,
        spec_info,
        req_pool_indices: torch.Tensor,
    ):
        """Fill all cuda-graph buffers for target_verify mode."""
        num_tokens_per_req = self._target_verify_num_tokens_per_req(spec_info)
        qo_indptr = self.qo_indptr[: bs + 1]
        qo_indptr[: bs + 1] = torch.arange(
            0,
            (1 + bs) * num_tokens_per_req,
            step=num_tokens_per_req,
            dtype=torch.int32,
            device=self.device,
        )
        kv_indptr = self._fill_kv_indptr_and_indices(
            plan, bs, seq_lens, req_pool_indices, self.cuda_graph_kv_indices
        )
        window_kv_indptr = self.window_kv_indptr
        window_kv_indices = None
        window_num_kv_splits = None
        window_kv_offsets = None
        if self.sliding_window_size is not None and self.sliding_window_size > 0:
            window_kv_indices = self.cuda_graph_window_kv_indices
            window_num_kv_splits = self.cuda_graph_window_num_kv_splits
            window_kv_offsets = self.cuda_graph_window_kv_offsets
            window_kv_indptr, window_kv_indices, _, window_kv_offsets[:bs] = (
                update_sliding_window_buffer(
                    self.window_kv_indptr,
                    self.kv_index_translator,
                    plan,
                    req_pool_indices,
                    self.sliding_window_size,
                    seq_lens[:bs],
                    bs,
                    token_to_kv_pool=self.token_to_kv_pool,
                    window_kv_indices=window_kv_indices,
                )
            )
        custom_mask = (
            self._verify_mask.buffer if self._verify_mask is not None else None
        )
        if spec_info is not None and spec_info.custom_mask is not None:
            custom_mask[: spec_info.custom_mask.shape[0]] = spec_info.custom_mask
        else:
            custom_mask = None
        seq_mask_len = num_tokens_per_req * (seq_lens + num_tokens_per_req)
        mask_indptr = self.mask_indptr[: bs + 1]
        mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len, dim=0)
        return (
            qo_indptr,
            kv_indptr,
            custom_mask,
            mask_indptr,
            window_kv_indptr,
            window_kv_indices,
            window_num_kv_splits,
            window_kv_offsets,
        )

    def _update_dllm_buffers(
        self,
        plan: KVLocPlan,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ):
        # The current canvas is passed as dense K/V to extend attention. The
        # paged read stream must contain only the already encoded context.
        block_size = self.dllm_block_size
        prefix_lens = (seq_lens[:bs] - block_size).clamp_min(0)
        self.qo_indptr[: bs + 1] = torch.arange(
            0,
            (bs + 1) * block_size,
            block_size,
            dtype=torch.int32,
            device=self.device,
        )
        self._fill_kv_indptr_and_indices(
            plan, bs, prefix_lens, req_pool_indices, self.cuda_graph_kv_indices
        )
        if self.sliding_window_size is not None and self.sliding_window_size > 0:
            update_sliding_window_buffer(
                self.window_kv_indptr,
                self.kv_index_translator,
                plan,
                req_pool_indices,
                self.sliding_window_size,
                prefix_lens,
                bs,
                token_to_kv_pool=self.token_to_kv_pool,
                window_kv_indices=self.cuda_graph_window_kv_indices,
            )

    def _update_draft_extend_buffers(
        self,
        plan: KVLocPlan,
        bs: int,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        req_pool_indices: torch.Tensor,
    ):
        """Fill QO + KV cuda-graph buffers for draft_extend mode."""
        seq_lens = seq_lens[:bs]
        # V2 draft-extend fills num_draft_tokens per req; num_steps+1 only equals
        # that when topk == 1.
        num_tokens_per_req = (
            self.num_draft_tokens
            if forward_mode.is_draft_extend_v2()
            else self.speculative_num_steps + 1
        )
        qo_indptr = self.qo_indptr[: bs + 1]
        qo_indptr[: bs + 1] = torch.arange(
            0,
            bs * num_tokens_per_req + 1,
            step=num_tokens_per_req,
            dtype=torch.int32,
            device=self.device,
        )
        # DRAFT_EXTEND_V2: kv_indptr/kv_indices cover only the prefix (extend K/V go
        # separately). Capture warmup lacks extend_seq_lens_tensor -> fall back to
        # zeros; clamp at 0 so padded rows (seq_lens==fill 1) don't go negative.
        if (
            spec_info is not None
            and getattr(spec_info, "extend_seq_lens_tensor", None) is not None
        ):
            extend_seq_lens = spec_info.extend_seq_lens_tensor[:bs].to(torch.int32)
        else:
            extend_seq_lens = torch.zeros(bs, dtype=torch.int32, device=seq_lens.device)
        kv_lens = torch.clamp(seq_lens - extend_seq_lens, min=0).to(torch.int32)
        kv_indptr = self._fill_kv_indptr_and_indices(
            plan, bs, kv_lens, req_pool_indices, self.cuda_graph_kv_indices
        )
        if self.sliding_window_size is not None and self.sliding_window_size > 0:
            # A window layer reads the window-clipped prefix, as the eager
            # draft-extend path builds it.
            _, _, _, self.cuda_graph_window_kv_offsets[:bs] = (
                update_sliding_window_buffer(
                    self.window_kv_indptr,
                    self.kv_index_translator,
                    plan,
                    req_pool_indices,
                    self.sliding_window_size,
                    kv_lens,
                    bs,
                    token_to_kv_pool=self.token_to_kv_pool,
                    window_kv_indices=self.cuda_graph_window_kv_indices,
                )
            )
        return qo_indptr, kv_indptr, num_tokens_per_req

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        if self.dllm_attention is not None:
            return self.dllm_attention.init_forward_metadata_out_graph(
                forward_batch, in_capture
            )
        self._init_forward_metadata_out_graph(forward_batch, in_capture)

    def _init_forward_metadata_out_graph(self, forward_batch, in_capture):
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info

        if self._tl_decode_ok and forward_mode.is_decode():
            self._tl_decode_build_metadata(forward_batch)

        if (
            _TL_DECODE_SHARE_STEPS > 0
            and self._tl_decode_share_left > 0
            and forward_mode.is_decode()
            and not in_capture
        ):
            self._tl_decode_measure_sharing(forward_batch)

        if in_capture:
            assert forward_batch.encoder_lens is None, "Not supported"
            # Multi-step spec decode: kv buffers come from spec_info, not the
            # cuda-graph pool, so replay is not involved.
            if forward_mode.is_decode_or_idle() and spec_info is not None:
                # This step's swa write ids, in the buffer the multi-step
                # backend refills from the step's columns before replay.
                swa_out_cache_loc = self._fill_cuda_graph_swa_out_cache_loc(
                    forward_batch, in_capture=True
                )
                assert not (
                    self.use_sliding_window_kv_pool and swa_out_cache_loc is None
                ), (
                    "multi-step spec decode on a sliding-window KV pool could "
                    "not derive swa_out_cache_loc; the window layers' writes "
                    "have no target. The per-step out_cache_loc must fit "
                    "cuda_graph_swa_out_cache_loc."
                )
                self.forward_metadata = ForwardMetadata(
                    attn_logits=self.cuda_graph_attn_logits,
                    attn_lse=self.cuda_graph_attn_lse,
                    max_extend_len=None,
                    num_kv_splits=self.cuda_graph_num_kv_splits,
                    kv_indptr=spec_info.kv_indptr,
                    kv_indices=spec_info.kv_indices,
                    qo_indptr=None,
                    custom_mask=None,
                    mask_indptr=None,
                    # The per-step window rail lives in the multi-step
                    # backend's persistent buffers, refilled before replay.
                    window_kv_indptr=(
                        spec_info.window_kv_indptr
                        if spec_info.window_kv_indices is not None
                        else self.window_kv_indptr
                    ),
                    window_kv_indices=spec_info.window_kv_indices,
                    window_num_kv_splits=None,
                    window_kv_offsets=None,
                    swa_attn_logits=self.cuda_graph_swa_attn_logits,
                    swa_out_cache_loc=swa_out_cache_loc,
                    lean_Mp=self.cuda_graph_lean_Mp,
                    lean_Lp=self.cuda_graph_lean_Lp,
                    lean_Op=self.cuda_graph_lean_Op,
                    lean_locks=self.cuda_graph_lean_locks,
                )
                return

            self._apply_cuda_graph_metadata(
                plan=forward_batch.kv_loc_plan,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
            )
            swa_out_cache_loc = self._fill_cuda_graph_swa_out_cache_loc(
                forward_batch, in_capture=True
            )
            self.forward_metadata = self._build_cuda_graph_forward_metadata(
                bs,
                forward_mode,
                spec_info,
                swa_out_cache_loc,
            )
        else:
            self._apply_cuda_graph_metadata(
                plan=forward_batch.kv_loc_plan,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
            )
            # Metadata view is reused from capture; the write loc is the
            # runner's slot, so only the swa twin needs refilling.
            self._fill_cuda_graph_swa_out_cache_loc(forward_batch)

    def _fill_cuda_graph_swa_out_cache_loc(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ) -> Optional[torch.Tensor]:
        """Refill the SWA write-target buffer with the batch's write ids in the
        sliding-window sub-pool, returning the [:n] view (None for non-SWA) so
        the captured store reads fresh slots on replay. A multi-step draft step
        hands in a batch bound to its own columns of the window.
        """
        if not self.use_sliding_window_kv_pool:
            return None
        out_cache_loc = forward_batch.out_cache_loc
        if (
            out_cache_loc is None
            or out_cache_loc.shape[0] > self.cuda_graph_swa_out_cache_loc.shape[0]
        ):
            return None
        n = out_cache_loc.shape[0]
        self.cuda_graph_swa_out_cache_loc[n:].zero_()
        if in_capture:
            self.cuda_graph_swa_out_cache_loc[:n].zero_()
        else:
            self.cuda_graph_swa_out_cache_loc[:n].copy_(
                self.kv_index_translator.write_ids(
                    forward_batch, IdSpaceKind.SLIDING_WINDOW
                )
            )
        return self.cuda_graph_swa_out_cache_loc[:n]

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init auxiliary variables for triton attention backend."""
        # One page table / padding plan per forward, shared by every FULL layer.
        self._tl_prefill_ctx = None
        self._tl_prefill_ctx_batch = forward_batch
        if self._tl_decode_ok and forward_batch.forward_mode.is_decode():
            self._tl_decode_build_metadata(forward_batch)

        if self.dllm_attention is not None:
            self.dllm_attention.graph_mode = False
        self._dense_one_shot_kv_indptr = None
        bs = forward_batch.batch_size
        window_kv_indptr = self.window_kv_indptr
        window_kv_indices = None
        window_num_kv_splits = None
        window_kv_offsets = None
        aligned_window_kv_indptr = None
        aligned_window_kv_indices = None
        swa_attn_logits = None
        spec_info = forward_batch.spec_info
        # Lean decode buffers are only allocated on the decode path below; default
        # to None so the shared ForwardMetadata constructor works for extend/verify.
        lean_Mp = lean_Lp = lean_Op = lean_locks = None
        uneven_batch = None

        if forward_batch.forward_mode.is_decode_or_idle():
            if spec_info is None or spec_info.kv_indptr is None:
                # kv_indptr is None for draft-extend's idle batch; build from seq_lens.
                if self.dcp_size > 1:
                    # DCP: per-rank sharded KV indices, else each rank reads the
                    # whole KV instead of its owner shard.
                    kv_indptr, kv_indices, _ = self._dcp_kv_indices(
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        self.kv_indptr,
                    )
                else:
                    # gpu_only: seq_lens_sum may be None; over-allocate is safe (ragged write).
                    seq_lens_sum = forward_batch.seq_lens_sum
                    if seq_lens_sum is None:
                        seq_lens_sum = bs * self.max_context_len
                    kv_indices = torch.empty(
                        seq_lens_sum, dtype=torch.int64, device=self.device
                    )
                    kv_indptr = self._fill_kv_indptr_and_indices(
                        forward_batch.kv_loc_plan,
                        bs,
                        forward_batch.seq_lens,
                        forward_batch.req_pool_indices,
                        kv_indices,
                    )
                if (
                    self.sliding_window_size is not None
                    and self.sliding_window_size > 0
                ):
                    window_kv_indptr, window_kv_indices, window_kv_lens, _ = (
                        update_sliding_window_buffer(
                            self.window_kv_indptr,
                            self.kv_index_translator,
                            forward_batch.kv_loc_plan,
                            forward_batch.req_pool_indices,
                            self.sliding_window_size,
                            forward_batch.seq_lens,
                            bs,
                            self.device,
                            self.token_to_kv_pool,
                        )
                    )
                    window_num_kv_splits = torch.empty(
                        (bs,), dtype=torch.int32, device=self.device
                    )
                    self.get_num_kv_splits(window_num_kv_splits, window_kv_lens)
            else:
                kv_indptr, kv_indices = spec_info.kv_indptr, spec_info.kv_indices
                bs = kv_indptr.shape[0] - 1
                if spec_info.window_kv_indices is not None:
                    # The multi-step draft backend built the per-step window
                    # rail (the draft's own chain, window-clipped).
                    window_kv_indptr = spec_info.window_kv_indptr
                    window_kv_indices = spec_info.window_kv_indices
                    window_num_kv_splits = torch.empty(
                        (bs,), dtype=torch.int32, device=self.device
                    )
                    self.get_num_kv_splits(
                        window_num_kv_splits,
                        window_kv_indptr[1 : bs + 1] - window_kv_indptr[:bs],
                    )

            attn_logits = torch.empty(
                (bs, self.num_head, self.max_kv_splits, self.v_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            if self.swa_v_head_dim is not None:
                swa_attn_logits = torch.empty(
                    (bs, self.num_head, self.max_kv_splits, self.swa_v_head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                swa_attn_logits = None
            attn_lse = torch.empty(
                (bs, self.num_head, self.max_kv_splits),
                dtype=torch.float32,
                device=self.device,
            )
            num_kv_splits = torch.empty((bs,), dtype=torch.int32, device=self.device)
            uneven_batch = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.get_num_kv_splits(
                num_kv_splits,
                (
                    self._dcp_lens(forward_batch.seq_lens).clamp_min(1)
                    if self.dcp_size > 1
                    else forward_batch.seq_lens
                ),
                uneven_batch,
            )

            # Lean decode persistent-grid partial-result buffers.
            lean_Mp = torch.empty(
                (self.lean_total_programs, self.lean_block_m),
                dtype=torch.float32,
                device=self.device,
            )
            lean_Lp = torch.empty(
                (self.lean_total_programs, self.lean_block_m),
                dtype=torch.float32,
                device=self.device,
            )
            lean_Op = torch.empty(
                (self.lean_total_programs, self.lean_block_m, self.v_head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            lean_locks = torch.zeros(
                (self.lean_total_programs,), dtype=torch.int32, device=self.device
            )

            qo_indptr = None
            custom_mask = None
            mask_indptr = None
            max_extend_len = None
        elif forward_batch.forward_mode.is_target_verify():
            bs = len(forward_batch.req_pool_indices)
            num_tokens_per_req = self._target_verify_num_tokens_per_req(spec_info)
            qo_indptr = torch.arange(
                0,
                (1 + bs) * num_tokens_per_req,
                step=num_tokens_per_req,
                dtype=torch.int32,
                device=self.device,
            )
            # gpu_only: seq_lens_sum may be None; over-allocate is safe (ragged write).
            seq_lens_sum = forward_batch.seq_lens_sum
            if seq_lens_sum is None:
                seq_lens_sum = bs * self.max_context_len
            kv_indices = torch.empty(
                seq_lens_sum, dtype=torch.int64, device=self.device
            )
            kv_indptr = self._fill_kv_indptr_and_indices(
                forward_batch.kv_loc_plan,
                bs,
                forward_batch.seq_lens,
                forward_batch.req_pool_indices,
                kv_indices,
            )

            if self.sliding_window_size is not None and self.sliding_window_size > 0:
                # window_kv_offsets gives the start position in custom mask
                (
                    window_kv_indptr,
                    window_kv_indices,
                    window_kv_lens,
                    window_kv_offsets,
                ) = update_sliding_window_buffer(
                    self.window_kv_indptr,
                    self.kv_index_translator,
                    forward_batch.kv_loc_plan,
                    forward_batch.req_pool_indices,
                    self.sliding_window_size,
                    forward_batch.seq_lens,
                    bs,
                    self.device,
                    self.token_to_kv_pool,
                )

            custom_mask = spec_info.custom_mask
            seq_mask_len = num_tokens_per_req * (
                forward_batch.seq_lens + num_tokens_per_req
            )
            mask_indptr = self.mask_indptr
            mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len[:bs], dim=0)
            mask_indptr = mask_indptr[: bs + 1]
            max_extend_len = num_tokens_per_req
            num_kv_splits = None
            attn_logits = None
            attn_lse = None

        else:
            if self.dcp_size > 1:
                kv_indptr, kv_indices, _ = self._dcp_kv_indices(
                    forward_batch.req_pool_indices,
                    forward_batch.extend_prefix_lens,
                    self.kv_indptr,
                )
            else:
                # gpu_only leaves _cpu unset; over-allocate is safe (ragged write).
                if forward_batch.extend_prefix_lens_cpu is not None:
                    kv_indices_len = sum(forward_batch.extend_prefix_lens_cpu)
                else:
                    kv_indices_len = bs * self.max_context_len
                kv_indices = torch.empty(
                    kv_indices_len,
                    dtype=torch.int64,
                    device=self.device,
                )
                kv_indptr = self._fill_kv_indptr_and_indices(
                    forward_batch.kv_loc_plan,
                    bs,
                    forward_batch.extend_prefix_lens,
                    forward_batch.req_pool_indices,
                    kv_indices,
                )
            if self.sliding_window_size is not None and self.sliding_window_size > 0:
                (
                    window_kv_indptr,
                    window_kv_indices,
                    window_kv_lens,
                    window_kv_offsets,
                ) = update_sliding_window_buffer(
                    self.window_kv_indptr,
                    self.kv_index_translator,
                    forward_batch.kv_loc_plan,
                    forward_batch.req_pool_indices,
                    self.sliding_window_size,
                    forward_batch.extend_prefix_lens,
                    bs,
                    self.device,
                    self.token_to_kv_pool,
                )
                if self.enable_deterministic:
                    aligned_window_kv_indptr, aligned_window_kv_indices = (
                        self.align_window_kv_to_tiles(
                            window_kv_indptr,
                            window_kv_indices,
                            forward_batch.extend_prefix_lens[:bs] - window_kv_lens,
                            bs,
                        )
                    )

            qo_indptr = self.qo_indptr
            qo_indptr[1 : bs + 1] = torch.cumsum(forward_batch.extend_seq_lens, dim=0)
            qo_indptr = qo_indptr[: bs + 1]
            custom_mask = None
            mask_indptr = None
            attn_logits = None
            attn_lse = None
            # Defensive GPU-max fallback when extend_seq_lens_cpu is absent.
            if forward_batch.extend_seq_lens_cpu is not None:
                max_extend_len = max(forward_batch.extend_seq_lens_cpu)
            else:
                max_extend_len = int(forward_batch.extend_seq_lens.max())
            num_kv_splits = None

        swa_out_cache_loc = None
        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            swa_out_cache_loc = self.kv_index_translator.write_ids(
                forward_batch, IdSpaceKind.SLIDING_WINDOW
            )

        self.forward_metadata = ForwardMetadata(
            attn_logits,
            attn_lse,
            max_extend_len,
            num_kv_splits,
            kv_indptr,
            kv_indices,
            qo_indptr,
            custom_mask,
            mask_indptr,
            window_kv_indptr,
            window_kv_indices,
            window_num_kv_splits,
            window_kv_offsets,
            swa_attn_logits=swa_attn_logits,
            swa_out_cache_loc=swa_out_cache_loc,
            aligned_window_kv_indptr=aligned_window_kv_indptr,
            aligned_window_kv_indices=aligned_window_kv_indices,
            lean_Mp=lean_Mp,
            lean_Lp=lean_Lp,
            lean_Op=lean_Op,
            lean_locks=lean_locks,
            uneven_batch=uneven_batch,
        )

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf: Optional[torch.Tensor] = None,
        cuda_graph_num_kv_splits_buf: Optional[torch.Tensor] = None,
    ):
        if self.dllm_attention is not None:
            self.dllm_attention.init_graph_state(max_bs, max_num_tokens)
        self.cuda_graph_attn_logits = torch.zeros(
            (max_num_tokens, self.num_head, self.max_kv_splits, self.v_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        if self.swa_v_head_dim is not None:
            self.cuda_graph_swa_attn_logits = torch.zeros(
                (
                    max_num_tokens,
                    self.num_head,
                    self.max_kv_splits,
                    self.swa_v_head_dim,
                ),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.cuda_graph_swa_attn_logits = None
        self.cuda_graph_attn_lse = torch.zeros(
            (max_num_tokens, self.num_head, self.max_kv_splits),
            dtype=torch.float32,
            device=self.device,
        )

        # Lean decode persistent-grid partial-result buffers (shared across all layers).
        self.cuda_graph_lean_Mp = torch.zeros(
            (self.lean_total_programs, self.lean_block_m),
            dtype=torch.float32,
            device=self.device,
        )
        self.cuda_graph_lean_Lp = torch.zeros(
            (self.lean_total_programs, self.lean_block_m),
            dtype=torch.float32,
            device=self.device,
        )
        self.cuda_graph_lean_Op = torch.zeros(
            (self.lean_total_programs, self.lean_block_m, self.v_head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.cuda_graph_lean_locks = torch.zeros(
            (self.lean_total_programs,), dtype=torch.int32, device=self.device
        )

        if cuda_graph_num_kv_splits_buf is None:
            self.cuda_graph_num_kv_splits = torch.full(
                (max_num_tokens,),
                self.max_kv_splits,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            self.cuda_graph_num_kv_splits = cuda_graph_num_kv_splits_buf
        self.cuda_graph_uneven_batch = torch.zeros(
            (1,), dtype=torch.int32, device=self.device
        )

        if kv_indices_buf is None:
            self.cuda_graph_kv_indices = torch.zeros(
                (max_num_tokens * self.max_context_len),
                dtype=torch.int64,
                device=self.device,
            )
        else:
            self.cuda_graph_kv_indices = kv_indices_buf

        # Layout is draft * (seq_len + draft) per request (seq_mask_len cumsum
        # below) -- the same bound the shared sizing covers. Read as uint8.
        self._verify_mask = maybe_create_verify_mask(
            is_draft_runner=self.is_draft_runner,
            skip_prefill=self.skip_prefill,
            max_bs=max_bs,
            max_context_len=self.max_context_len,
            num_draft_tokens=self.num_draft_tokens,
            device=self.device,
            is_read=True,
            dtype=torch.uint8,
        )

        if self.sliding_window_size is not None and self.sliding_window_size > 0:
            if kv_indices_buf is None:
                self.cuda_graph_window_kv_indices = torch.zeros(
                    (max_num_tokens * self.sliding_window_size),
                    dtype=torch.int64,
                    device=self.device,
                )
            else:
                self.cuda_graph_window_kv_indices = torch.zeros_like(kv_indices_buf)

            self.cuda_graph_window_num_kv_splits = torch.full(
                (max_num_tokens,),
                self.max_kv_splits,
                dtype=torch.int32,
                device=self.device,
            )

            self.cuda_graph_window_kv_offsets = torch.zeros(
                (max_bs,),
                dtype=torch.int32,
                device=self.device,
            )

        if self.use_sliding_window_kv_pool:
            # SWA write-target buffer; refilled at replay from out_cache_loc.
            self.cuda_graph_swa_out_cache_loc = torch.zeros(
                (max_num_tokens,),
                dtype=torch.int64,
                device=self.device,
            )

    def _build_cuda_graph_forward_metadata(
        self,
        bs: int,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        swa_out_cache_loc: Optional[torch.Tensor] = None,
    ) -> ForwardMetadata:
        """Construct ForwardMetadata from the current cuda-graph buffer state.

        Called by capture after the buffer-update helpers have already run
        (either via replay or directly).  All fields reference the same
        self.cuda_graph_* tensors that the captured graph kernels will
        read — the Python object is rebuilt each capture, but the underlying
        GPU memory addresses are stable. ``swa_out_cache_loc`` is the
        pre-allocated SWA write-target buffer view (or None for non-SWA).
        """
        swa = self.sliding_window_size is not None and self.sliding_window_size > 0
        if forward_mode.is_decode_or_idle():
            return ForwardMetadata(
                attn_logits=self.cuda_graph_attn_logits,
                attn_lse=self.cuda_graph_attn_lse,
                max_extend_len=None,
                num_kv_splits=self.cuda_graph_num_kv_splits,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=None,
                custom_mask=None,
                mask_indptr=None,
                window_kv_indptr=self.window_kv_indptr[: bs + 1] if swa else None,
                window_kv_indices=self.cuda_graph_window_kv_indices if swa else None,
                window_num_kv_splits=(
                    self.cuda_graph_window_num_kv_splits if swa else None
                ),
                window_kv_offsets=None,
                swa_attn_logits=self.cuda_graph_swa_attn_logits,
                swa_out_cache_loc=swa_out_cache_loc,
                lean_Mp=self.cuda_graph_lean_Mp,
                lean_Lp=self.cuda_graph_lean_Lp,
                lean_Op=self.cuda_graph_lean_Op,
                lean_locks=self.cuda_graph_lean_locks,
                uneven_batch=self.cuda_graph_uneven_batch,
            )
        elif forward_mode.is_target_verify():
            custom_mask = (
                self._verify_mask.buffer
                if self._verify_mask is not None
                and spec_info is not None
                and spec_info.custom_mask is not None
                else None
            )
            max_extend_len = self._target_verify_num_tokens_per_req(spec_info)
            return ForwardMetadata(
                attn_logits=None,
                attn_lse=None,
                max_extend_len=max_extend_len,
                num_kv_splits=None,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=self.qo_indptr[: bs + 1],
                custom_mask=custom_mask,
                mask_indptr=self.mask_indptr[: bs + 1],
                window_kv_indptr=self.window_kv_indptr[: bs + 1] if swa else None,
                window_kv_indices=self.cuda_graph_window_kv_indices if swa else None,
                window_num_kv_splits=(
                    self.cuda_graph_window_num_kv_splits if swa else None
                ),
                window_kv_offsets=self.cuda_graph_window_kv_offsets if swa else None,
                swa_out_cache_loc=swa_out_cache_loc,
            )
        elif forward_mode.is_dllm_extend():
            return ForwardMetadata(
                attn_logits=None,
                attn_lse=None,
                max_extend_len=self.dllm_block_size,
                num_kv_splits=None,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=self.qo_indptr[: bs + 1],
                custom_mask=None,
                mask_indptr=None,
                window_kv_indptr=self.window_kv_indptr[: bs + 1] if swa else None,
                window_kv_indices=self.cuda_graph_window_kv_indices if swa else None,
                window_num_kv_splits=None,
                window_kv_offsets=None,
                swa_out_cache_loc=swa_out_cache_loc,
            )
        elif forward_mode.is_draft_extend_v2():
            return ForwardMetadata(
                attn_logits=None,
                attn_lse=None,
                # Must match the per-req query count (num_tokens_per_req) used to
                # build qo_indptr above, else the extend kernel grid is too small
                # for topk > 1 (num_draft_tokens > num_steps+1) and drops query
                # blocks.
                max_extend_len=(
                    self.num_draft_tokens
                    if forward_mode.is_draft_extend_v2()
                    else self.speculative_num_steps + 1
                ),
                num_kv_splits=None,
                kv_indptr=self.kv_indptr[: bs + 1],
                kv_indices=self.cuda_graph_kv_indices,
                qo_indptr=self.qo_indptr[: bs + 1],
                custom_mask=None,
                mask_indptr=None,
                window_kv_indptr=(
                    self.window_kv_indptr[: bs + 1] if swa else self.window_kv_indptr
                ),
                window_kv_indices=self.cuda_graph_window_kv_indices if swa else None,
                # Extend reads through qo_indptr, never through kv splits.
                window_num_kv_splits=None,
                window_kv_offsets=self.cuda_graph_window_kv_offsets if swa else None,
                swa_out_cache_loc=swa_out_cache_loc,
            )
        else:
            raise ValueError(f"Invalid forward mode: {forward_mode=} for CUDA Graph.")

    def _apply_cuda_graph_metadata(
        self,
        plan: KVLocPlan,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
    ) -> None:
        """Shared capture+replay body for the cuda-graph init path.

        Public entry: :py:meth:`init_forward_metadata_out_graph`.
        """
        # NOTE: encoder_lens expected to be zeros or None
        if forward_mode.is_decode_or_idle():
            assert spec_info is None, "Multi-step cuda graph init is not done here."
            _, _, window_kv_lens, num_kv_splits_lens = self._update_decode_kv_buffers(
                plan, bs, seq_lens, req_pool_indices
            )
            self.get_num_kv_splits(
                self.cuda_graph_num_kv_splits[:bs],
                num_kv_splits_lens[:bs],
                self.cuda_graph_uneven_batch,
            )
            if window_kv_lens is not None:
                self.get_num_kv_splits(
                    self.cuda_graph_window_num_kv_splits[:bs], window_kv_lens[:bs]
                )
        elif forward_mode.is_target_verify():
            bs = len(req_pool_indices)
            self._update_target_verify_buffers(
                plan, bs, seq_lens, spec_info, req_pool_indices
            )
        elif forward_mode.is_dllm_extend():
            self._update_dllm_buffers(plan, bs, seq_lens, req_pool_indices)
        elif forward_mode.is_draft_extend_v2():
            self._update_draft_extend_buffers(
                plan, bs, seq_lens, forward_mode, spec_info, req_pool_indices
            )
        else:
            raise ValueError(
                f"Invalid forward mode: {forward_mode=} for CUDA Graph replay."
            )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        return self._verify_mask

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        pass

    @property
    def pack_all_prefix_chunks(self) -> bool:
        """Pack every prefix chunk into one FP8 buffer when capacity allows."""
        return self.use_dense_fp8_chunked_prefill

    @property
    def fuse_prefix_into_extend(self) -> bool:
        """Attend the packed prefix and current chunk in one launch."""
        return self.use_dense_fp8_chunked_prefill

    def prepare_chunked_prefill_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert the current dense MHA chunk once and reuse Q for prefix passes."""
        fp8_dtype = torch.float8_e4m3fn
        output_dtype = q.dtype
        if output_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            output_dtype = torch.bfloat16
        forward_batch._triton_dense_fp8_output_dtype = output_dtype

        if q.dtype != fp8_dtype:
            q = q.to(fp8_dtype)
        if k.dtype != fp8_dtype:
            k = k.to(fp8_dtype)
        if v.dtype != fp8_dtype:
            v = v.to(fp8_dtype)
        return q.contiguous(), k.contiguous(), v.contiguous()

    def pack_prefix_chunk_kv(
        self,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack a materialized dense prefix directly into unit-scale FP8 K/V."""
        return mla_kv_pack_quantize_fp8(
            k_nope,
            k_pe,
            v,
            fp8_dtype=torch.float8_e4m3fn,
            enable_pdl=False,
        )

    def _can_run_dense_fp8_chunked_mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> bool:
        return (
            self.use_dense_fp8_chunked_prefill
            and forward_batch.attn_attend_prefix_cache is not None
            and self.forward_metadata.custom_mask is None
            and q.dtype == torch.float8_e4m3fn
            and k.dtype == torch.float8_e4m3fn
            and v.dtype == torch.float8_e4m3fn
            and layer.tp_q_head_num == 12
            and layer.tp_k_head_num == 12
            and layer.qk_head_dim == 192
            and layer.v_head_dim == 128
            and (layer.sliding_window_size is None or layer.sliding_window_size <= -1)
            and layer.logit_cap <= 0
        )

    def _forward_dense_fp8_chunked_mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """Run current or cached dense FP8 K/V through Triton extend attention."""
        output_dtype = getattr(
            forward_batch, "_triton_dense_fp8_output_dtype", torch.bfloat16
        )
        output = torch.empty(
            (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
            dtype=output_dtype,
            device=q.device,
        )

        prefix_k = getattr(forward_batch, "fused_prefix_k", None)
        if prefix_k is not None:
            # Prefix is non-causal while the current chunk is causal. The
            # extend kernel already implements precisely that two-stage mask.
            prefix_v = forward_batch.fused_prefix_v
            self.extend_attention_fwd(
                q,
                k,
                v,
                output,
                prefix_k,
                prefix_v,
                self.forward_metadata.qo_indptr,
                forward_batch.prefix_chunk_cu_seq_lens[0],
                forward_batch.prefix_dense_kv_indices[: prefix_k.shape[0]],
                None,
                True,
                None,
                self.forward_metadata.max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                page_size=1,
                extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                identity_kv_indices=True,
            )
            return output

        lse = torch.empty(
            (q.shape[0], layer.tp_q_head_num),
            dtype=torch.float32,
            device=q.device,
        )

        if forward_batch.attn_attend_prefix_cache:
            chunk_idx = forward_batch.prefix_chunk_idx
            assert chunk_idx is not None and chunk_idx >= 0
            kv_indptr = forward_batch.prefix_chunk_cu_seq_lens[chunk_idx]
            kv_indices = forward_batch.prefix_dense_kv_indices[: k.shape[0]]
            self.extend_attention_fwd(
                q,
                k[:0],
                v[:0],
                output,
                k,
                v,
                self.forward_metadata.qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                False,
                None,
                self.forward_metadata.max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                lse_extend=lse,
                skip_extend=True,
                page_size=1,
                extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                identity_kv_indices=True,
            )
            # Empty ragged rows are returned as output=0, LSE=-inf, so the
            # portable merge_state operation ignores them exactly.
        else:
            self.extend_attention_fwd(
                q,
                k,
                v,
                output,
                k[:0],
                v[:0],
                self.forward_metadata.qo_indptr,
                forward_batch.mha_empty_kv_indptr,
                self.forward_metadata.kv_indices[:0],
                None,
                True,
                None,
                self.forward_metadata.max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                lse_extend=lse,
                skip_prefix=True,
                page_size=1,
                extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            )

        if forward_batch.mha_return_lse:
            return output, lse
        return output

    def _set_kv_buffer(
        self,
        forward_batch: ForwardBatch,
        layer: RadixAttention,
        loc_info,
        k: torch.Tensor,
        v: torch.Tensor,
        k_scale=None,
        v_scale=None,
    ) -> None:
        # DCP writes to the local physical shard (loc = out_cache_loc //
        # dcp_size) through the masked path so each rank only stores the tokens
        # it owns. Non-DCP keeps the original write loc and plain set_kv_buffer.
        if self.dcp_size > 1:
            # The rank-local slot of a physical loc is physical.
            loc = KVWriteLoc(
                forward_batch.out_cache_loc // self.dcp_size,
                physical=forward_batch.out_cache_loc_is_physical,
            )
            if (
                forward_batch.positions is not None
                and forward_batch.positions.numel() == loc.loc.numel()
            ):
                dcp_kv_mask = forward_batch.positions % self.dcp_size == self.dcp_rank
            else:
                dcp_kv_mask = forward_batch.dcp_kv_mask
            kwargs = {"dcp_kv_mask": dcp_kv_mask}
        else:
            loc = loc_info
            kwargs = {}
        if k_scale is None and v_scale is None:
            self.token_to_kv_pool.set_kv_buffer(layer, loc, k, v, **kwargs)
        else:
            self.token_to_kv_pool.set_kv_buffer(
                layer, loc, k, v, k_scale, v_scale, **kwargs
            )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
        score_mod=None,
        aux_tensors=None,
    ):
        if (
            k is not None
            and v is not None
            and sinks is None
            and score_mod is None
            and aux_tensors is None
            and self._can_run_dense_fp8_chunked_mha(q, k, v, layer, forward_batch)
        ):
            return self._forward_dense_fp8_chunked_mha(q, k, v, layer, forward_batch)

        # TODO: reuse the buffer across layers
        attn_out = getattr(forward_batch, "_attn_output", None)
        if attn_out is not None:
            o = attn_out
        elif layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        if k is None and v is None:
            pool = self.token_to_kv_pool
            cache_loc = forward_batch.out_cache_loc
            if isinstance(pool, SWAKVPool) and pool.layers_mapping[layer.layer_id][1]:
                assert self.forward_metadata.swa_out_cache_loc is not None, (
                    "window-layer read-back before the metadata carried a "
                    "sliding-window write loc"
                )
                cache_loc = self.forward_metadata.swa_out_cache_loc
            k_buffer, v_buffer = pool.get_kv_buffer(layer.layer_id)
            k = k_buffer[cache_loc]
            v = v_buffer[cache_loc]
        elif k is None or v is None:
            raise ValueError("Both k and v should be None or not None")
        else:
            # Save KV cache first (must do this before unified kernel)
            if save_kv_cache:
                loc_info = KVWriteLoc.for_batch(
                    forward_batch,
                    swa_loc=self.forward_metadata.swa_out_cache_loc,
                )
                if layer.k_scale is None:
                    self._set_kv_buffer(forward_batch, layer, loc_info, k, v)
                elif self.use_mla:
                    # For MLA, scale K manually before storing since MLATokenToKVPool
                    # doesn't accept scale parameters. Clone to protect k from mutation
                    # since it's used later in the attention kernel.
                    k_scaled = k.clone().div_(layer.k_scale)
                    self.token_to_kv_pool.set_kv_buffer(
                        layer,
                        loc_info,
                        k_scaled,
                        v,
                    )
                else:
                    self._set_kv_buffer(
                        forward_batch,
                        layer,
                        loc_info,
                        k.clone(),  # cloned to protect k,v from in-place mutation in set_kv_buffer
                        v.clone(),
                        layer.k_scale,
                        layer.v_scale,
                    )

        logits_soft_cap = logit_capping_mod(layer.logit_capping_method, layer.logit_cap)

        causal = True
        if (
            layer.is_cross_attention
            or layer.attn_type == AttentionType.ENCODER_ONLY
            or (
                layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL
                and (
                    self.allow_bidirectional_attention_in_extend
                    # A DLLM graph contains complete, fixed-width canvases;
                    # padding adds requests, never tokens inside a canvas.
                    or forward_batch.forward_mode.is_dllm_extend()
                )
            )
        ):
            causal = False

        # Dense one-shot MLA prefill (AttnForwardMethod.MHA_ONE_SHOT): k/v were
        # up-projected out of the latent cache and span prefix + current chunk,
        # so they no longer line up row-for-row with q the way
        # extend_attention_fwd requires. Route to the single-loop dense kernel.
        # A prefix-chunk phase (attn_attend_prefix_cache) also carries a longer
        # k/v, but the dispatcher never hands Triton MHA_CHUNKED_KV.
        if (
            forward_batch.mha_one_shot
            and not forward_batch.attn_attend_prefix_cache
            and k is not None
            and k.shape[0] != q.shape[0]
        ):
            return self._forward_extend_dense_one_shot(
                q,
                k,
                v,
                o,
                layer,
                forward_batch,
                causal,
                logits_soft_cap,
                sinks=sinks,
                score_mod=score_mod,
            )

        if self.dcp_size > 1:
            if score_mod is not None:
                raise NotImplementedError(
                    "DCP Triton extend does not support score_mod"
                )
            return self._forward_extend_dcp(
                q, k, v, layer, forward_batch, causal, logits_soft_cap, sinks
            )

        # Deterministic mode: use unified 1-stage kernel
        if self.enable_deterministic:
            return self._forward_extend_unified(
                q,
                o,
                layer,
                forward_batch,
                causal,
                logits_soft_cap,
                sinks,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
            )

        # Normal mode: use original 2-stage kernel
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            bidirectional_extend = (
                layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL
            )
            sliding_window_size = (
                -1 if bidirectional_extend else layer.sliding_window_size
            )
            kv_indptr = self.forward_metadata.window_kv_indptr
            kv_indices = self.forward_metadata.window_kv_indices
            window_kv_offsets = self.forward_metadata.window_kv_offsets
            # A null read rail reaches Triton as `None + offsets` and fails as
            # an unreadable IR-build error; say what is actually missing.
            assert kv_indices is not None, (
                f"layer {layer.layer_id} is a sliding-window layer but this "
                "extend forward built no window_kv_indices; every mode that "
                "reaches forward_extend must fill the window rail."
            )
        else:
            sliding_window_size = -1
            kv_indptr = self.forward_metadata.kv_indptr
            kv_indices = self.forward_metadata.kv_indices
            window_kv_offsets = None

        if _E064B_DEBUG_EXTEND:
            # E064-B diagnosis: what each extend call actually reads.
            bs = forward_batch.batch_size
            rails = kv_indptr[: bs + 1].tolist() if kv_indptr is not None else []
            lens = [rails[i + 1] - rails[i] for i in range(bs)] if rails else []
            logger.warning(
                "E064B extend layer=%d sw=%s q=%s kv_lens=%s mode=%s",
                layer.layer_id, sliding_window_size, tuple(q.shape), lens,
                forward_batch.forward_mode.name,
            )

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        # Split-KV EAGLE-verify fast path (ROCm/Triton). On target-verify
        # (topk=1 causal chain), run the bandwidth-efficient split-KV kernel
        # instead of the serial-prefix extend kernel. verify_splitkv_fwd()
        # returns True if it ran (o written), or False for any case it cannot
        # serve bit-equivalently (its can_handle() gates on non-causal / sinks /
        # sliding-window / ragged / topk>1), so we fall through to
        # extend_attention_fwd below. Correctness is never at risk.
        # Route target-verify to the grouped-head kernel when eligible, else the
        # per-head split-KV kernel.
        if self.use_verify_shared_kv:
            verify_fwd = self.verify_shared_kv_fwd
        elif self.use_verify_splitkv:
            verify_fwd = self.verify_splitkv_fwd
        else:
            verify_fwd = None
        if (
            verify_fwd is not None
            and score_mod is None
            and forward_batch.forward_mode.is_target_verify()
            and verify_fwd(
                q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                k.contiguous(),
                v.contiguous(),
                o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                self.token_to_kv_pool.get_key_buffer(layer.layer_id),
                self.token_to_kv_pool.get_value_buffer(layer.layer_id),
                self.forward_metadata.qo_indptr,
                kv_indptr,
                kv_indices,
                self.forward_metadata.custom_mask,
                causal,
                self.forward_metadata.mask_indptr,
                self.forward_metadata.max_extend_len,
                k_descale,
                v_descale,
                layer.scaling,
                logit_cap=logits_soft_cap,
                sliding_window_size=sliding_window_size,
                sinks=sinks,
                window_kv_offsets=window_kv_offsets,
                xai_temperature_len=layer.xai_temperature_len,
                max_bs=self.req_to_token_pool.size,
            )
        ):
            return o

        if self._tl_prefill_ready(
            layer, forward_batch, causal, sinks, score_mod, sliding_window_size
        ):
            # Dispatch on the longest single-sequence extend, never on the
            # batch mean: a batch of one 10-token extend next to cached-only
            # rows still is a micro-extend.
            max_extend = int(
                getattr(self.forward_metadata, "max_extend_len", 0) or 0
            )
            if max_extend <= _TL_VERIFY_MAX_TOKENS and _TL_VERIFY_ENABLED:
                handled = self._tl_verify_forward(q, layer, forward_batch, o)
            else:
                handled = self._tl_prefill_forward(q, layer, forward_batch, o)
            if handled:
                return o

        # E064-C: a sliding-window extend has a bounded key set (its own
        # window), so it never needs the full-history extend kernel.
        swa_reason = (
            self._swa_extend_blocker(
                layer, forward_batch, causal, sinks, score_mod, aux_tensors
            )
            if self._swa_extend_ok
            else "disabled"
        )
        swa_fast = swa_reason is None
        if _SWA_EXTEND_DEBUG and swa_reason is not None:
            seen = _SWA_EXTEND_STATS.setdefault("reasons", set())
            key = (layer.layer_id, swa_reason)
            if key not in seen:
                seen.add(key)
                logger.warning(
                    "E064C swa skip layer=%d reason=%s mode=%s",
                    layer.layer_id, swa_reason,
                    forward_batch.forward_mode.name,
                )
        if swa_fast and _SWA_EXTEND_VERIFY:
            # Diagnostic A/B: the generic kernel writes the reference output,
            # the window path writes `o`, and the two are compared per layer.
            self._forward_extend_kernel(
                layer,
                q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                k.contiguous() if self.dllm_attention is None else k,
                v.contiguous() if self.dllm_attention is None else v,
                o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                self.token_to_kv_pool.get_key_buffer(layer.layer_id),
                self.token_to_kv_pool.get_value_buffer(layer.layer_id),
                self.forward_metadata.qo_indptr,
                kv_indptr,
                kv_indices,
                self.forward_metadata.custom_mask,
                causal,
                self.forward_metadata.mask_indptr,
                self.forward_metadata.max_extend_len,
                k_descale,
                v_descale,
                layer.scaling,
                logit_cap=logits_soft_cap,
                sliding_window_size=sliding_window_size,
                sinks=sinks,
                window_kv_offsets=window_kv_offsets,
                xai_temperature_len=layer.xai_temperature_len,
                page_size=self.page_size,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
                extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            )
            fast = torch.empty_like(o)
            ran = self._swa_extend_decode_forward(
                q, fast, layer, forward_batch, logits_soft_cap
            ) or self._swa_extend_paged_forward(q, fast, layer, forward_batch)
            if ran:
                self._swa_extend_verify(layer, fast, o)
                return o
            _SWA_EXTEND_STATS["skipped"] += 1
            return o
        if swa_fast:
            if self._swa_extend_decode_forward(
                q, o, layer, forward_batch, logits_soft_cap
            ):
                return o
            if self._swa_extend_paged_forward(q, o, layer, forward_batch):
                return o
            _SWA_EXTEND_STATS["skipped"] += 1

        self._forward_extend_kernel(
            layer,
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            k.contiguous() if self.dllm_attention is None else k,
            v.contiguous() if self.dllm_attention is None else v,
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            self.forward_metadata.qo_indptr,
            kv_indptr,
            kv_indices,
            self.forward_metadata.custom_mask,
            causal,
            self.forward_metadata.mask_indptr,
            self.forward_metadata.max_extend_len,
            k_descale,
            v_descale,
            layer.scaling,
            logit_cap=logits_soft_cap,
            sliding_window_size=sliding_window_size,
            sinks=sinks,
            window_kv_offsets=window_kv_offsets,
            xai_temperature_len=layer.xai_temperature_len,
            page_size=self.page_size,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
        )
        return o


    # ---- E064-C: sliding-window extend fast paths -----------------------
    def _swa_extend_blocker(
        self, layer, forward_batch, causal, sinks, score_mod, aux_tensors
    ):
        """Why this extend may not take a window-bounded SWA path, or None."""
        if not _SWA_EXTEND_ENABLED:
            return "disabled"
        if not self._swa_extend_ok:
            # Not the verified LFM3/SM70 geometry; the rail semantics were only
            # validated there.
            return "config"
        if self.forward_metadata is None:
            return "meta"
        if self.sliding_window_size is None or self.sliding_window_size <= 0:
            return "no-window"
        if layer.sliding_window_size is None or layer.sliding_window_size <= 0:
            return "not-swa"
        if not isinstance(self.token_to_kv_pool, BaseSWAKVPool):
            return "not-swa-pool"
        if not causal:
            return "non-causal"
        if sinks is not None or score_mod is not None or aux_tensors is not None:
            return "sinks"
        if not forward_batch.forward_mode.is_extend():
            return "not-extend"
        spec = getattr(self, "spec_algorithm", None)
        if spec is not None and not spec.is_none():
            return "spec"
        if getattr(self, "enable_deterministic", False):
            return "deterministic"
        if self.dcp_size > 1:
            return "dcp"
        if layer.qk_head_dim != layer.v_head_dim:
            return "head-dim"
        if layer.qk_head_dim != _SWA_EXTEND_VERIFIED_HEAD_DIM:
            return "head-dim-unverified"
        if layer.logit_cap is not None and layer.logit_cap > 0:
            return "logit-cap"
        meta = self.forward_metadata
        if getattr(meta, "custom_mask", None) is not None:
            return "custom-mask"
        if getattr(meta, "mask_indptr", None) is not None:
            return "mask-indptr"
        if (
            getattr(forward_batch, "extend_seq_lens_cpu", None) is None
            or getattr(forward_batch, "seq_lens_cpu", None) is None
        ):
            return "no-host-lens"
        k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        if k_buf.dtype != torch.float16:
            return "dtype"
        return None

    def _swa_window_keys(self, layer) -> int:
        """Keys a query sees under the model's sliding window (query included).

        SGLang stores the max q-kv *distance* (window - 1 in HF token counts),
        so the key set is ``distance + 1`` tokens: 256 for LFM3's window=256.
        The SWA cache retains at least ``ceil_align(max(window, page), page)``
        trailing tokens, so every one of them is live.
        """
        return int(layer.sliding_window_size) + 1

    def _swa_h2d(self, purpose, array, dtype, device):
        """Pinned-staged async H2D for one small index vector.

        Every purpose owns its staging buffers. Two vectors of the same shape
        are different data (sequence lens vs prefix lens), so a buffer shared
        by shape would be rewritten by the next purpose while the previous
        copy is still in flight, silently corrupting the kernel inputs.

        A staging buffer may only be refilled once its copy finished, which a
        CUDA event recorded right after the copy tells us. While a buffer is
        still in flight we take another one instead of blocking, and buffers
        only shrink back when the pool is over its cap. The H2D itself stays
        asynchronous; nothing here synchronises the stream.
        """
        import numpy as np

        host = torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
        target = torch.device(device)
        if target.type != "cuda":
            return host.to(target)
        flat = host.reshape(-1)
        slots = self._swa_stage.setdefault(purpose, [])
        stage = None
        for cand in slots:
            if cand["free"].query() and cand["pinned"].numel() >= flat.numel():
                stage = cand
                break
        if stage is None:
            # Keep in-flight buffers alive: their host memory is still a DMA
            # source even if a later call needs to allocate another slot.
            n = max(flat.numel(), int((slots[0]["pinned"].numel() if slots else 0)))
            stage = {
                "pinned": torch.empty(n, dtype=host.dtype, pin_memory=True),
                "free": torch.cuda.Event(),
            }
            stage["free"].record()  # a fresh buffer is immediately reusable
            slots.append(stage)
        view = stage["pinned"][: flat.numel()]
        view.copy_(flat)
        out = view.view(host.shape).to(device, non_blocking=True)
        stage["free"].record()
        return out

    def _swa_extend_rail(self, forward_batch, window, device):
        """One window rail per new token, over the SWA pool (once per forward).

        Row ``r`` is the ``r``-th new token of the batch in q order and reads the
        last ``min(pos + 1, window)`` slots ending at its own position, i.e. the
        model's sliding window with the query token included. Rows are laid out
        back to back (``row_len`` slots each), so the rail holds at most
        ``rows * window`` slot ids -- bounded by the new tokens, never by the
        history -- and each row reads exactly its own window.

        Consecutive rows of one request overlap in the *cache*, but the rail is a
        flat list of slot ids per row: ``kv_indptr`` has to be monotone, so the
        overlapping slots are simply listed twice. At 256 keys per row that is
        2 KB of index per new token.
        """
        import numpy as np

        cached = self._swa_extend_state
        if (
            cached is not None
            and self._swa_extend_batch is forward_batch
            and self._swa_extend_window == window
        ):
            return cached

        bs = forward_batch.batch_size
        # Both host lens can be a list or a CPU tensor depending on who built
        # the batch, so go through numpy rather than .numpy() directly.
        ext = np.asarray(forward_batch.extend_seq_lens_cpu[:bs], dtype=np.int64)
        seq = np.asarray(forward_batch.seq_lens_cpu[:bs], dtype=np.int64)
        pref = seq - ext
        rows = int(ext.sum())
        q_off = np.concatenate(([0], np.cumsum(ext)))
        req_of_row = np.repeat(np.arange(bs), ext)
        local = np.arange(rows) - np.repeat(q_off[:bs], ext)
        pos = pref[req_of_row] + local
        win_start = np.maximum(0, pos - (window - 1))
        row_len = (pos + 1 - win_start).astype(np.int64)
        dst_off = np.concatenate(([0], np.cumsum(row_len)))
        total = int(dst_off[rows])
        indptr = dst_off.astype(np.int32)
        flat_req = np.repeat(req_of_row, row_len)
        flat_pos = np.repeat(win_start, row_len) + (
            np.arange(total) - np.repeat(dst_off[:rows], row_len)
        )

        # req_to_token is indexed by the request's pool row, not by its position
        # in the batch; reading the batch index silently returns a zero row.
        req_rows = np.asarray(
            forward_batch.req_pool_indices[:bs].tolist(), dtype=np.int64
        )
        req_idx = self._swa_h2d("rail.req", req_rows[flat_req], torch.int64, device)
        slot_idx = self._swa_h2d("rail.pos", flat_pos, torch.int64, device)
        slots = self.req_to_token_pool.req_to_token[req_idx, slot_idx].to(
            torch.int64
        )
        kv_indices = self.token_to_kv_pool.translate_loc_from_full_to_swa(slots)
        indptr_t = self._swa_h2d("rail.indptr", indptr, torch.int32, device)
        lens_t = self._swa_h2d("rail.lens", row_len.astype(np.int32), torch.int32, device)
        max_splits = min(int(self.max_kv_splits), 8)
        splits = torch.clamp(
            (lens_t + 63) // 64, min=1, max=max_splits
        ).to(torch.int32)
        heads = int(self.num_head)
        bufs = self._swa_extend_split_buffers(rows, heads, max_splits, device)
        state = {
            "rows": rows,
            "window": window,
            "indptr": indptr_t,
            "kv_indices": kv_indices,
            "lens": lens_t,
            "splits": splits,
            "logits": bufs[0],
            "lse": bufs[1],
            "max_splits": max_splits,
        }
        self._swa_extend_state = state
        self._swa_extend_batch = forward_batch
        self._swa_extend_window = window
        _SWA_EXTEND_STATS["rail_build"] += 1
        if _SWA_EXTEND_DEBUG and _SWA_EXTEND_STATS["rail_build"] % 32 == 0:
            logger.warning(
                "E064C swa rail rows=%d total=%d window=%d lens[min,max]=[%d,%d]",
                rows, total, window, int(row_len.min()), int(row_len.max()),
            )
        return state

    def _swa_extend_table_width(self, layer) -> int:
        """Fixed page-table width for the SWA rail.

        The TileLang kernel bakes ``max_blocks``, so a width that followed the
        batch's extend length would recompile on almost every forward. Size it
        for the largest extend the scheduler can hand over (one chunk) and let
        anything longer fall back to the generic kernel.
        """
        page = self.page_size
        window_pages = (self._swa_window_keys(layer) - 1 + page - 1) // page
        chunk = 0
        schedule = None
        try:
            schedule = get_schedule()
        except Exception:  # noqa: BLE001
            schedule = None
        if schedule is not None:
            chunk = int(getattr(schedule, "chunked_prefill_size", 0) or 0)
        if chunk <= 0:
            chunk = 2048
        return window_pages + (chunk + page - 1) // page + 1

    def _swa_extend_paged_ctx(self, forward_batch, layer):
        """Page table + padding plan for a window-bounded SWA extend.

        One table row per request, covering only the pages that hold the window
        plus the new tokens (``ceil((window - 1 + extend) / page)`` rows of
        pages, i.e. ~10 for a 2048-token chunk against 128 for the whole
        context). Entries are the SWA pool's own page ids, and the rail starts
        page-aligned so rail index 0 is a page boundary.
        """
        import numpy as np

        window = self._swa_window_keys(layer)
        cached = self._swa_extend_paged
        if (
            cached is not None
            and cached[0] is forward_batch
            and cached[1] == window
        ):
            return cached[2]

        page = self.page_size
        bs = forward_batch.batch_size
        ext = np.asarray(forward_batch.extend_seq_lens_cpu[:bs], dtype=np.int64)
        seq = np.asarray(forward_batch.seq_lens_cpu[:bs], dtype=np.int64)
        pref = seq - ext
        # Rail start: page-aligned floor of the oldest key any row reads.
        start = (np.maximum(0, pref - (window - 1)) // page) * page
        rail = seq - start
        pages = (rail + page - 1) // page
        width = int(pages.max())
        if width <= 0:
            return None
        table_width = self._swa_extend_table_width(layer)
        if width > table_width:
            return None
        width = table_width
        # Rectangular gather: column c of row i is the page at start_i + c*page,
        # clamped to that row's last real page so the padded columns stay in
        # range and are masked out below.
        cols = np.arange(width)
        page_of = np.minimum(cols[None, :], pages[:, None] - 1)
        slot_idx = start[:, None] + page_of * page
        device = self.req_to_token_pool.req_to_token.device
        req_rows = np.asarray(
            forward_batch.req_pool_indices[:bs].tolist(), dtype=np.int64
        )
        req_idx = self._swa_h2d(
            "table.req", np.repeat(req_rows, width), torch.int64, device
        )
        slot_t = self._swa_h2d("table.slot", slot_idx.reshape(-1), torch.int64, device)
        full_slots = self.req_to_token_pool.req_to_token[req_idx, slot_t].to(
            torch.int64
        )
        swa_slots = self.token_to_kv_pool.translate_loc_from_full_to_swa(full_slots)
        if _SWA_EXTEND_VERIFY:
            off = int((swa_slots % page).abs().sum().item())
            if off:
                logger.warning(
                    "E064C swa page table is not page aligned (%d); keeping the "
                    "generic extend kernel for SWA layers", off,
                )
                self._swa_extend_paged = (forward_batch, window, None)
                return None
        swa_pages = (swa_slots // page).to(torch.int32).view(bs, width)
        table = torch.zeros((bs, width), dtype=torch.int32, device=device)
        mask = torch.arange(width, device=device).unsqueeze(0) < torch.as_tensor(
            pages, dtype=torch.int32, device=device
        ).unsqueeze(1)
        table[mask] = swa_pages[mask]

        # The paged kernel bakes ``batch``, so hand it a bucket and pad the pad
        # rows with q_len = 0 (the kernel's own guard skips them). Without this
        # every distinct batch size pays a fresh compile inside a served step.
        bucket = next((b for b in _SWA_PAGED_BUCKETS if b >= bs), None)
        if bucket is None:
            self._swa_extend_paged = (forward_batch, window, None)
            return None
        if bucket != bs:
            pad = bucket - bs
            table = torch.cat(
                [table, torch.zeros((pad, width), dtype=torch.int32, device=device)]
            )
            rail = np.concatenate([rail, np.zeros(pad, dtype=np.int64)])
            pref = np.concatenate([pref, np.zeros(pad, dtype=np.int64)])
            ext = np.concatenate([ext, np.zeros(pad, dtype=np.int64)])

        seq_t = self._swa_h2d("table.seq", rail, torch.int32, device)
        pref_t = self._swa_h2d("table.pref", pref - np.concatenate(
            [start, np.zeros(bucket - bs, dtype=np.int64)]
        ), torch.int32, device)
        qsl = np.concatenate(([0], np.cumsum(ext))).astype(np.int32)
        qsl_t = self._swa_h2d("table.qsl", qsl, torch.int32, device)
        if torch.device(device).type == "cuda":
            self._swa_extend_paged_warm(bucket, width, layer)
        ctx = (
            table, seq_t, pref_t, qsl_t,
            int(rail.max()), int(ext.max()),
        )
        self._swa_extend_paged = (forward_batch, window, ctx)
        return ctx

    def _swa_extend_paged_forward(self, q, o, layer, forward_batch) -> bool:
        """TileLang paged kernel over the window rail (multi-token extends)."""
        import time as _time

        if int(q.shape[0]) < int(forward_batch.batch_size):
            return False
        _t0 = _time.perf_counter() if _SWA_EXTEND_DEBUG else 0.0
        ctx = self._swa_extend_paged_ctx(forward_batch, layer)
        if ctx is None:
            return False
        table, seq_t, pref_t, qsl_t, max_seq, max_tokens = ctx
        page = self.page_size
        heads, dim = layer.tp_q_head_num, layer.qk_head_dim
        heads_kv = layer.tp_k_head_num
        k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buf = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        if k_buf.dtype != torch.float16 or v_buf.dtype != torch.float16:
            return False
        num_pages = k_buf.numel() // (page * heads_kv * dim)
        k4 = k_buf.view(num_pages, page, heads_kv, dim)
        v4 = v_buf.view(num_pages, page, heads_kv, dim)
        if _SWA_EXTEND_DEBUG:
            torch.cuda.synchronize()
        _t1 = _time.perf_counter() if _SWA_EXTEND_DEBUG else 0.0
        paged_forward(
            q.view(-1, heads, dim),
            k4,
            v4,
            table,
            seq_t,
            qsl_t,
            pref_t,
            out=o.view(-1, heads, layer.v_head_dim),
            block_size=page,
            num_kv_heads=heads_kv,
            softmax_scale=layer.scaling,
            causal=True,
            sliding_window_size=self._swa_window_keys(layer) - 1,
            max_tokens_hint=max_tokens,
            max_seq_len_hint=max_seq,
        )
        if _SWA_EXTEND_DEBUG:
            torch.cuda.synchronize()
            _now = _time.perf_counter()
            if _now - _t1 > 0.25:
                logger.warning(
                    "E064C swa paged slow layer=%d bs=%d toks=%d rail=%d "
                    "ctx=%.1fms call=%.1fms total=%.1fms",
                    layer.layer_id, int(forward_batch.batch_size),
                    int(q.shape[0]), int(max_seq), (_t1 - _t0) * 1e3,
                    (_now - _t1) * 1e3, (_now - _t0) * 1e3,
                )
        _SWA_EXTEND_STATS["paged_calls"] += 1
        return True

    def _swa_extend_verify(self, layer, fast, ref):
        """Compare the window path with the generic extend kernel, per layer."""
        delta = (fast.float() - ref.float()).abs()
        scale = ref.float().abs().max().clamp_min(1e-6)
        rel = float(delta.max() / scale)
        _SWA_EXTEND_STATS["verify_calls"] = (
            _SWA_EXTEND_STATS.get("verify_calls", 0) + 1
        )
        worst = _SWA_EXTEND_STATS.get("verify_worst", 0.0)
        if rel > worst:
            worst = rel
            _SWA_EXTEND_STATS["verify_worst"] = rel
        if _SWA_EXTEND_STATS["verify_calls"] <= 3:
            logger.warning(
                "E064C swa verify detail layer=%d rows=%d lens=%s splits=%s "
                "|fast|max=%.4f |ref|max=%.4f kv0=%s",
                layer.layer_id, int(fast.shape[0]),
                self._swa_extend_state["lens"][:4].tolist(),
                self._swa_extend_state["splits"][:4].tolist(),
                float(fast.abs().max()), float(ref.abs().max()),
                self._swa_extend_state["kv_indices"][:4].tolist(),
            )
        if _SWA_EXTEND_STATS["verify_calls"] % 32 == 1:
            logger.warning(
                "E064C swa verify layer=%d mode=%s max|d|=%.3e rel=%.3e "
                "(worst rel %.3e over %d calls) bypass=%d",
                layer.layer_id, "extend", float(delta.max()), rel,
                worst, _SWA_EXTEND_STATS["verify_calls"],
                _SWA_EXTEND_STATS["skipped"],
            )

    def _swa_extend_split_buffers(self, rows, heads, max_splits, device):
        """Split-KV scratch shared by every SWA layer of the forward."""
        bucket = 1
        while bucket < rows:
            bucket *= 2
        key = (bucket, heads, max_splits, str(device))
        bufs = self._swa_extend_split_bufs.get(key)
        if bufs is None:
            bufs = (
                torch.empty(
                    (bucket, heads, max_splits, 128),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.empty(
                    (bucket, heads, max_splits), dtype=torch.float32, device=device
                ),
            )
            self._swa_extend_split_bufs[key] = bufs
        return bufs

    def _swa_extend_paged_warm(self, bucket, width, layer) -> None:
        """Compile every batch bucket once so a served step never compiles."""
        if self._swa_extend_paged_warmed:
            return
        import time as _time

        started = _time.perf_counter()
        page = self.page_size
        heads, dim = layer.tp_q_head_num, layer.qk_head_dim
        heads_kv = layer.tp_k_head_num
        k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        num_pages = k_buf.numel() // (page * heads_kv * dim)
        for size in _SWA_PAGED_BUCKETS:
            get_paged_kernel(
                batch=size,
                heads=heads,
                heads_kv=heads_kv,
                dim=dim,
                block_size=page,
                num_pages=num_pages,
                max_blocks=width,
                causal=True,
                sliding_window_size=self._swa_window_keys(layer) - 1,
            )
        self._swa_extend_paged_warmed = True
        logger.info(
            "TileLang SWA extend warmed %d buckets (window=%d width=%d "
            "pages=%d) in %.1fs",
            len(_SWA_PAGED_BUCKETS), self._swa_window_keys(layer), width,
            num_pages, _time.perf_counter() - started,
        )

    def _swa_extend_decode_forward(
        self, q, o, layer, forward_batch, logits_soft_cap=0.0
    ) -> bool:
        """Window-bounded split-KV decode over this layer's own SWA pool."""
        # Check the size before building anything: a chunked prefill has more new
        # tokens than this path is meant to carry and must not pay for the rail.
        rows = int(q.shape[0])
        if rows > _SWA_EXTEND_DECODE_MAX or rows == 0:
            return False
        state = self._swa_extend_rail(
            forward_batch, self._swa_window_keys(layer), q.device
        )
        if state is None:
            return False
        if state["logits"].shape[3] != layer.v_head_dim:
            return False
        rows = state["rows"]
        heads, dim = layer.tp_q_head_num, layer.qk_head_dim
        if int(q.shape[0]) != rows:
            return False
        k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buf = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        self.decode_attention_fwd(
            q.view(rows, heads, dim),
            k_buf,
            v_buf,
            o.view(rows, heads, layer.v_head_dim),
            state["indptr"],
            state["kv_indices"],
            state["logits"][:rows],
            state["lse"][:rows],
            state["splits"],
            state["max_splits"],
            float(layer.scaling),
            1.0,
            1.0,
            logit_cap=logits_soft_cap,
            xai_temperature_len=layer.xai_temperature_len,
            page_size=self.page_size,
        )
        _SWA_EXTEND_STATS["decode_calls"] += 1
        if _SWA_EXTEND_DEBUG and _SWA_EXTEND_STATS["decode_calls"] <= 8:
            logger.warning(
                "E064C swa decode calls=%d rows=%d skipped=%d rail_builds=%d",
                _SWA_EXTEND_STATS["decode_calls"], rows,
                _SWA_EXTEND_STATS["skipped"], _SWA_EXTEND_STATS["rail_build"],
            )
        return True

    # ---- TileLang SM70 FP16 FULL prefill (E057) -------------------------
    def _tl_prefill_ready(
        self, layer, forward_batch, causal, sinks, score_mod, sliding_window_size
    ) -> bool:
        """Whether this call is a plain causal FULL-layer FP16 extend."""
        reason = self._tl_dispatch_blocker(
            layer, forward_batch, causal, sinks, score_mod, sliding_window_size
        )
        if _TL_PREFILL_DEBUG and reason is not None:
            logger.warning("TLPREFILL skip layer=%d reason=%s", layer.layer_id, reason)
        return reason is None

    def _tl_dispatch_blocker(
        self, layer, forward_batch, causal, sinks, score_mod, sliding_window_size
    ):
        """Why this call may not use a TileLang kernel, or None if it may."""
        if not _TL_PREFILL_ENABLED:
            return "disabled"
        if self.forward_metadata is None or not causal:
            return "meta-or-mode"
        if sinks is not None or score_mod is not None:
            return "sinks"
        if sliding_window_size not in (None, -1):
            return "window"
        if not forward_batch.forward_mode.is_extend():
            return "not-extend"
        spec = getattr(self, "spec_algorithm", None)
        if spec is not None and not spec.is_none():
            return "spec"
        if layer.qk_head_dim != layer.v_head_dim:
            return "head-dim"
        if layer.qk_head_dim != _SWA_EXTEND_VERIFIED_HEAD_DIM:
            return "head-dim-unverified"
        # Only the model this path was validated on; the kernel bakes the head
        # geometry and the static-pool page identity.
        if not _tl_prefill_model_ok(getattr(self, "model_config", None) or
                                    getattr(self, "_model_config", None)):
            return "model"
        pool = self.token_to_kv_pool
        if not hasattr(pool, "get_key_buffer"):
            return "no-kv-buffer"
        # The page table is token-slot // page_size, which is only the physical
        # page for a static pool (no paging allocator, no buffer-mode staging).
        if getattr(pool, "page_size", self.page_size) != self.page_size:
            return "page-size"
        k_buf = pool.get_key_buffer(layer.layer_id)
        if k_buf.dtype != torch.float16 or k_buf.element_size() != 2:
            return "dtype"
        # A mask we did not build cannot be replayed: only the plain causal
        # extend mask qualifies.
        meta = self.forward_metadata
        if getattr(meta, "custom_mask", None) is not None:
            return "custom-mask"
        if getattr(meta, "mask_indptr", None) is not None:
            return "mask-indptr"
        return None


    def _tl_prefill_page_table(self, forward_batch, bucket, width, num_pages):
        """[bucket, width] physical page ids; padding rows stay zero-length.

        Only the first token slot of every page is gathered, so the per-forward
        cost is ``bs * pages`` elements instead of ``bs * pages * page_size``
        (32x128 vs 32x128x256 at b32/32K), and the batch's page count comes from
        the host sequence lengths so no device scalar has to be read back.
        """
        if _TL_PREFILL_LEGACY_CTX:
            return self._tl_prefill_page_table_legacy(
                forward_batch, bucket, width, num_pages
            )
        bs = forward_batch.batch_size
        pages = self._tl_prefill_host_pages(forward_batch)
        if pages is None or pages > width:
            return None
        if pages == 0:
            return None
        device = self.req_to_token_pool.req_to_token.device
        offsets = self._tl_page_offsets.get(pages)
        if offsets is None:
            offsets = torch.arange(
                pages, dtype=torch.long, device=device
            ) * self.page_size
            self._tl_page_offsets[pages] = offsets
        req_idx = forward_batch.req_pool_indices[:bs].to(torch.long)
        # One advanced-index gather: rows are never materialized, and the page
        # id is the slot's integer quotient (static pool: slot == address).
        slots = self.req_to_token_pool.req_to_token[
            req_idx.unsqueeze(1), offsets.unsqueeze(0)
        ]
        key = (bucket, width, device)
        table = None if _TL_PREFILL_NO_REUSE else self._tl_table_buffers.get(key)
        if table is None:
            table = torch.zeros(bucket, width, dtype=torch.int32, device=device)
            if not _TL_PREFILL_NO_REUSE:
                self._tl_table_buffers[key] = table
        # Clear the regions the kernel may read but this batch does not fill.
        if pages < width:
            table[:bs, pages:] = 0
        if bucket > bs:
            table[bs:] = 0
        table[:bs, :pages] = (slots // self.page_size).to(torch.int32)
        if _TL_PREFILL_VERIFY_PAGES:
            _TL_PREFILL_STATS["ctx_sync_calls"] += 1
            if int(table.max().item()) >= num_pages:
                return None
        elif not self._tl_prefill_pages_proven:
            # Invariant that makes the per-forward check unnecessary: every page
            # id is a token slot of this pool divided by page_size, and the page
            # count is derived from the same pool's K buffer. Prove it once; if
            # the pool is larger than the arena, keep the syncing check instead.
            size = getattr(self.token_to_kv_pool, "size", None)
            if size is None or int(size) > num_pages * self.page_size:
                _TL_PREFILL_STATS["ctx_sync_calls"] += 1
                if int(table.max().item()) >= num_pages:
                    return None
            else:
                self._tl_prefill_pages_proven = True
        return table

    def _tl_prefill_check_equivalence(self, forward_batch, bucket, width,
                                      num_pages, table, plan):
        """Debug: the gathered metadata must equal the legacy builder's exactly."""
        legacy_table = self._tl_prefill_page_table_legacy(
            forward_batch, bucket, width, num_pages
        )
        legacy_plan = self._tl_prefill_padding_plan_legacy(
            forward_batch, bucket, table.device
        )
        if legacy_table is None or legacy_plan is None:
            return
        bs = forward_batch.batch_size
        pages = self._tl_prefill_host_pages(forward_batch) or 0
        checks = {
            "table_rows": torch.equal(
                legacy_table[:bs, :pages], table[:bs, :pages]
            ),
            "table_pad_cols": torch.equal(
                legacy_table[:bs, pages:], table[:bs, pages:]
            ),
            "table_pad_rows": torch.equal(legacy_table[bs:], table[bs:]),
            "seq": torch.equal(legacy_plan[0][:bs], plan[0][:bs]),
            "prefix": torch.equal(legacy_plan[1][:bs], plan[1][:bs]),
            "qsl": torch.equal(legacy_plan[2][:bs + 1], plan[2][:bs + 1]),
        }
        _TL_PREFILL_STATS["equiv_checks"] = (
            _TL_PREFILL_STATS.get("equiv_checks", 0) + 1
        )
        if not all(checks.values()):
            _TL_PREFILL_STATS["equiv_failures"] = (
                _TL_PREFILL_STATS.get("equiv_failures", 0) + 1
            )
            logger.warning("TLPREFILL ctx mismatch bs=%d pages=%d %s",
                           bs, pages, {k: v for k, v in checks.items() if not v})

    def _tl_prefill_host_pages(self, forward_batch):
        """Page count for this extend batch, from host sequence lengths."""
        bs = forward_batch.batch_size
        if bs == 0:
            return 0
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        if seq_lens_cpu is not None and len(seq_lens_cpu) >= bs:
            max_len = int(seq_lens_cpu[:bs].max())
        else:
            # Defensive fallback for extend batches built without host lens.
            _TL_PREFILL_STATS["ctx_sync_calls"] += 1
            max_len = int(forward_batch.seq_lens[:bs].max().item())
        return (max_len + self.page_size - 1) // self.page_size

    def _tl_prefill_page_table_legacy(self, forward_batch, bucket, width, num_pages):
        """The pre-E064-B builder: full token address table plus two readbacks."""
        bs = forward_batch.batch_size
        seq_lens = forward_batch.seq_lens[:bs].to(torch.int32)
        _TL_PREFILL_STATS["ctx_sync_calls"] += 1
        max_len = int(seq_lens.max().item())
        pages = (max_len + self.page_size - 1) // self.page_size
        if pages > width:
            return None
        # Static pool: the token slot id is the physical address, so the page is
        # its integer quotient. Nothing to translate, nothing to copy.
        rows = self.req_to_token_pool.req_to_token[
            forward_batch.req_pool_indices[:bs], : pages * self.page_size
        ].to(torch.int32)
        table = torch.zeros(bucket, width, dtype=torch.int32, device=rows.device)
        # every token of a page maps to the same physical page; take the first
        table[:bs, :pages] = (rows // self.page_size).view(
            bs, pages, self.page_size
        )[:, :, 0]
        _TL_PREFILL_STATS["ctx_sync_calls"] += 1
        if int(table.max().item()) >= num_pages:
            return None
        return table

    def _tl_prefill_forward(self, q, layer, forward_batch, o) -> bool:
        ctx = self._tl_prefill_ctx
        if ctx is None or self._tl_prefill_ctx_batch is not forward_batch:
            ctx = self._tl_prefill_build_ctx(q, layer, forward_batch)
            if ctx is None:
                self._tl_prefill_disabled = True
                return False
            self._tl_prefill_ctx = ctx
            self._tl_prefill_ctx_batch = forward_batch
        heads, dim, heads_kv, num_pages, table, seq, qsl, pref = ctx
        if layer.tp_q_head_num != heads:
            return False
        # Every layer reads its own cache: the context carries only metadata
        # that is shared across layers (page table, padding plan, geometry).
        k_buf, v_buf = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        if k_buf.dtype != torch.float16:
            return False
        # Zero-copy four-dimensional views of this layer's physical pool.
        k4 = k_buf.view(num_pages, self.page_size, heads_kv, dim)
        v4 = v_buf.view(num_pages, self.page_size, heads_kv, dim)
        if _TL_PREFILL_DEBUG:
            logger.warning(
                "TLPREFILL layer=%d k_ptr=%d v_ptr=%d heads=%d dim=%d bs=%d",
                layer.layer_id, k_buf.data_ptr(), v_buf.data_ptr(),
                heads, dim, int(table.shape[0]),
            )
        q3 = q.view(-1, heads, dim)
        # The kernel writes into the layer's own output buffer; without this the
        # adapter allocates a full [tokens, heads, dim] tensor and this path
        # copies it again (8 MB per layer for a 2048-token chunk).
        if _TL_PREFILL_NO_INPLACE:
            out, _ = paged_forward(
                q3, k4, v4, table, seq, qsl, pref,
                block_size=self.page_size,
                num_kv_heads=heads_kv,
                softmax_scale=layer.scaling,
                causal=True,
                max_tokens_hint=int(self.forward_metadata.max_extend_len),
            )
            o.view(-1, heads, dim).copy_(out[: q3.shape[0]])
        else:
            paged_forward(
                q3, k4, v4, table, seq, qsl, pref,
                out=o.view(-1, heads, dim),
                block_size=self.page_size,
                num_kv_heads=heads_kv,
                softmax_scale=layer.scaling,
                causal=True,
                max_tokens_hint=int(self.forward_metadata.max_extend_len),
            )
        _TL_PREFILL_STATS["calls"] += 1
        if _TL_PREFILL_DEBUG and _TL_PREFILL_STATS["calls"] % 64 == 0:
            calls = max(_TL_PREFILL_STATS["ctx_calls"], 1)
            logger.warning(
                "TLPREFILL calls=%d ctx=%d ctx_avg_us=%.1f "
                "table_avg_us=%.1f plan_avg_us=%.1f ctx_sync_calls=%d "
                "legacy_ctx=%s verify_calls=%d equiv=%s/%s",
                _TL_PREFILL_STATS["calls"], _TL_PREFILL_STATS["ctx_calls"],
                _TL_PREFILL_STATS["ctx_us"] / calls,
                _TL_PREFILL_STATS.get("ctx_table_us", 0.0) / calls,
                _TL_PREFILL_STATS.get("ctx_plan_us", 0.0) / calls,
                _TL_PREFILL_STATS["ctx_sync_calls"], _TL_PREFILL_LEGACY_CTX,
                _TL_PREFILL_STATS["verify_calls"],
                _TL_PREFILL_STATS.get("equiv_checks", 0),
                _TL_PREFILL_STATS.get("equiv_failures", 0),
            )
        return True

    def _tl_verify_forward(self, q, layer, forward_batch, o) -> bool:
        """Grouped split-KV attention for a 1..10 token FULL-layer extend."""
        ctx = self._tl_prefill_ctx
        if ctx is None or self._tl_prefill_ctx_batch is not forward_batch:
            ctx = self._tl_prefill_build_ctx(q, layer, forward_batch)
            if ctx is None:
                return False
            self._tl_prefill_ctx = ctx
            self._tl_prefill_ctx_batch = forward_batch
        heads, dim, heads_kv, num_pages, table, seq, qsl, pref = ctx
        if layer.tp_q_head_num != heads:
            return False
        if table.shape[0] not in _TL_VERIFY_BUCKETS:
            return False
        k_buf, v_buf = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        if k_buf.dtype != torch.float16:
            return False
        k4 = k_buf.view(num_pages, self.page_size, heads_kv, dim)
        v4 = v_buf.view(num_pages, self.page_size, heads_kv, dim)
        if _TL_PREFILL_DEBUG:
            logger.warning(
                "TLVERIFY layer=%d k_ptr=%d v_ptr=%d heads=%d bs=%d",
                layer.layer_id, k_buf.data_ptr(), v_buf.data_ptr(),
                heads, int(table.shape[0]),
            )
        q3 = q.view(-1, heads, dim)
        paged_forward(
            q3,
            k4,
            v4,
            table,
            seq,
            qsl,
            pref,
            out=o.view(-1, heads, dim),
            block_size=self.page_size,
            num_kv_heads=heads_kv,
            softmax_scale=layer.scaling,
            causal=True,
            linear_verify=True,
            max_tokens_hint=int(self.forward_metadata.max_extend_len),
        )
        _TL_PREFILL_STATS["verify_calls"] += 1
        return True

    def _tl_prefill_build_ctx(self, q, layer, forward_batch):
        """Page table + padding plan for this forward, built once."""
        import time as _time

        # The one-off JIT warmup below takes seconds; it must not be charged to
        # the steady-state per-forward cost, so only warmed builds are timed.
        was_warm = self._tl_prefill_warmed
        started = _time.perf_counter()
        pool = self.token_to_kv_pool
        k_buf = pool.get_key_buffer(layer.layer_id)
        v_buf = pool.get_value_buffer(layer.layer_id)
        heads_kv, dim = k_buf.shape[-2], k_buf.shape[-1]
        page = self.page_size
        num_pages = k_buf.numel() // (page * heads_kv * dim)
        bs = forward_batch.batch_size
        bucket = next((b for b in _TL_PREFILL_BUCKETS if b >= bs), None)
        if bucket is None or forward_batch.forward_mode.is_extend() is False:
            return None
        table = self._tl_prefill_page_table(
            forward_batch, bucket, _TL_PREFILL_TABLE_WIDTH, num_pages
        )
        if table is None:
            return None
        mid = _time.perf_counter()
        plan = self._tl_prefill_padding_plan(forward_batch, bucket, q.device)
        if plan is None:
            return None
        if was_warm:
            _TL_PREFILL_STATS["ctx_table_us"] = (
                _TL_PREFILL_STATS.get("ctx_table_us", 0.0) + (mid - started) * 1e6
            )
            _TL_PREFILL_STATS["ctx_plan_us"] = (
                _TL_PREFILL_STATS.get("ctx_plan_us", 0.0)
                + (_time.perf_counter() - mid) * 1e6
            )
        seq, pref, qsl = plan
        heads = layer.tp_q_head_num
        if _TL_PREFILL_VERIFY_PAGES:
            self._tl_prefill_check_equivalence(
                forward_batch, bucket, _TL_PREFILL_TABLE_WIDTH, num_pages,
                table, plan,
            )
        if not self._tl_prefill_warmed:
            self._tl_prefill_warm_all(heads, heads_kv, dim, num_pages)
        if was_warm:
            _TL_PREFILL_STATS["ctx_calls"] += 1
            _TL_PREFILL_STATS["ctx_us"] += (_time.perf_counter() - started) * 1e6
        return (heads, dim, heads_kv, num_pages, table, seq, qsl, pref)

    def _tl_prefill_padding_plan(self, forward_batch, bucket, device):
        """seq / prefix / qo_indptr, as int32 rows of one reused device buffer.

        Padding rows repeat the final offset so ``q_len`` is 0 there and the
        kernel's own ``bx * block_M < q_len`` guard skips them. Everything is
        computed from the host sequence lengths and uploaded once, instead of
        being materialised on the device with zeros + scatter + copy kernels.
        """
        bs = forward_batch.batch_size
        extend_lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        if extend_lens_cpu is None or seq_lens_cpu is None:
            # Batches built without host lens keep the device-side plan: the
            # fast path must never silently drop out of the TileLang kernel.
            return self._tl_prefill_padding_plan_legacy(forward_batch, bucket, device)
        lens = [int(x) for x in extend_lens_cpu[:bs]]
        totals = [int(x) for x in seq_lens_cpu[:bs]]
        qsl = [0] * (bucket + 1)
        plan = [0] * (2 * bucket)  # [seq | prefix], the shapes the kernel declares
        acc = 0
        for index in range(bs):
            acc += lens[index]
            qsl[index + 1] = acc
            plan[index] = totals[index]
            plan[bucket + index] = totals[index] - lens[index]
        for index in range(bs, bucket + 1):
            qsl[index] = acc
        key = (bucket, str(device))
        buffers = None if _TL_PREFILL_NO_REUSE else self._tl_plan_buffers.get(key)
        if buffers is None:
            # Pinned staging + async copy: a pageable H2D copy synchronizes with
            # the stream, which on a busy stream cost milliseconds per forward.
            buffers = (
                torch.zeros(bucket + 1, dtype=torch.int32, device=device),
                torch.zeros(2, bucket, dtype=torch.int32, device=device),
                torch.empty(bucket + 1, dtype=torch.int32, pin_memory=True),
                torch.empty(2, bucket, dtype=torch.int32, pin_memory=True),
            )
            if not _TL_PREFILL_NO_REUSE:
                self._tl_plan_buffers[key] = buffers
        qsl_buf, sp_buf, qsl_host, sp_host = buffers
        qsl_host.copy_(torch.tensor(qsl, dtype=torch.int32))
        sp_host.copy_(torch.tensor(plan, dtype=torch.int32).view(2, bucket))
        qsl_buf.copy_(qsl_host, non_blocking=True)
        sp_buf.copy_(sp_host, non_blocking=True)
        return sp_buf[0], sp_buf[1], qsl_buf

    def _tl_prefill_padding_plan_legacy(self, forward_batch, bucket, device):
        """Device-side plan: zeros + scatter for seq/prefix/qo_indptr."""
        bs = forward_batch.batch_size
        qo_indptr = self.forward_metadata.qo_indptr
        if qo_indptr is None:
            return None
        qsl = torch.full(
            (bucket + 1,), int(qo_indptr[-1]), dtype=torch.int32, device=device
        )
        qsl[: bs + 1] = qo_indptr[: bs + 1].to(torch.int32)
        seq = torch.zeros(bucket, dtype=torch.int32, device=device)
        seq[:bs] = forward_batch.seq_lens[:bs].to(torch.int32)
        pref = torch.zeros(bucket, dtype=torch.int32, device=device)
        pref[:bs] = forward_batch.extend_prefix_lens[:bs].to(torch.int32)
        return seq, pref, qsl

    def _tl_prefill_warm_all(self, heads, heads_kv, dim, num_pages) -> None:
        """Compile every bucket once so steady state never recompiles."""
        if self._tl_prefill_warmed:
            return
        import time as _time

        started = _time.perf_counter()
        for bucket in _TL_PREFILL_BUCKETS:
            get_paged_kernel(
                batch=bucket,
                heads=heads,
                heads_kv=heads_kv,
                dim=dim,
                block_size=self.page_size,
                num_pages=num_pages,
                max_blocks=_TL_PREFILL_TABLE_WIDTH,
                causal=True,
            )
        if _TL_VERIFY_ENABLED:
            from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_verify import (
                get_paged_verify_kernels,
            )

            for bucket in _TL_VERIFY_BUCKETS:
                get_paged_verify_kernels(
                    batch=bucket,
                    heads=heads,
                    heads_kv=heads_kv,
                    dim=dim,
                    block_size=self.page_size,
                    num_pages=num_pages,
                    max_blocks=_TL_PREFILL_TABLE_WIDTH,
                    causal=True,
                )
        self._tl_prefill_warmed = True
        logger.info(
            "TileLang prefill warmed %d buckets (heads=%d kv_heads=%d dim=%d "
            "pages=%d width=%d) in %.1fs",
            len(_TL_PREFILL_BUCKETS), heads, heads_kv, dim, num_pages,
            _TL_PREFILL_TABLE_WIDTH, _time.perf_counter() - started,
        )

    def _forward_extend_kernel(self, layer, *args, **kwargs):
        if self.dllm_attention is not None:
            return self.dllm_attention.forward_extend(layer, *args, **kwargs)
        return self.extend_attention_fwd(*args, **kwargs)

    # ---- TileLang SM70 FP16 FULL decode (E061) -------------------------
    def _tl_decode_ready(self, layer, forward_batch, q) -> bool:
        """Whether this call is a plain full-context FULL-layer decode."""
        reason = self._tl_decode_blocker(layer, forward_batch, q)
        if reason is not None:
            _TL_DECODE_STATS["skipped"] += 1
            if _TL_DECODE_DEBUG and _TL_DECODE_STATS["skipped"] % 64 == 1:
                logger.warning(
                    "TLDECODE skip layer=%d reason=%s", layer.layer_id, reason
                )
        return reason is None

    def _tl_decode_blocker(self, layer, forward_batch, q):
        """Why this decode may not use the TileLang kernel, or None if it may."""
        if not self._tl_decode_ok:
            return "disabled"
        if self.forward_metadata is None:
            return "meta"
        if not forward_batch.forward_mode.is_decode():
            return "not-decode"
        if layer.qk_head_dim != layer.v_head_dim:
            return "mla"
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            return "window"
        if layer.logit_cap is not None and layer.logit_cap > 0:
            return "logit-cap"
        spec = getattr(self, "spec_algorithm", None)
        if spec is not None and not spec.is_none():
            return "spec"
        if getattr(self, "enable_deterministic", False):
            return "deterministic"
        rows = int(q.shape[0])
        if rows not in _TL_DECODE_BATCHES:
            return "batch"
        pool = self.token_to_kv_pool
        if not hasattr(pool, "get_key_buffer"):
            return "no-kv-buffer"
        # Only the static page-first pool: the kernel bakes the page identity.
        if getattr(pool, "page_size", self.page_size) != self.page_size:
            return "page-size"
        if self.page_size <= 1:
            return "page-size-1"
        k_buf = pool.get_key_buffer(layer.layer_id)
        if k_buf.dtype != torch.float16 or k_buf.element_size() != 2:
            return "dtype"
        if self.req_to_token.shape[1] < self._tl_decode_page_width() * self.page_size:
            return "req-to-token"
        return None

    def _tl_decode_page_width(self) -> int:
        """Page-table width: the whole context, so one kernel fits every step."""
        if self._tl_decode_width is None:
            page = self.page_size
            self._tl_decode_width = -(-int(self.max_context_len) // page)
        return self._tl_decode_width

    def _tl_decode_build_metadata(self, forward_batch):
        """Build this step's page table once, outside the captured region.

        A captured graph cannot refresh it: the buffers it would write are the
        graph's own, so the decode step must publish the table from the live
        per-step hook instead and let the captured kernels read the persistent
        buffers. Every FULL layer shares one build; each still reads its own KV.
        Only the first token slot of each page is gathered: with a static pool a
        token slot is its own physical address, so the page id is that slot //
        page_size and copying the full 36K-wide token table is waste.
        """
        rows = int(forward_batch.batch_size)
        if rows not in _TL_DECODE_BATCHES:
            return
        page = self.page_size
        width = self._tl_decode_page_width()
        table, seq, kv_start = self._tl_decode_state(rows, self.device)
        if self._tl_decode_offsets is None or self._tl_decode_offsets.numel() != width:
            self._tl_decode_offsets = torch.arange(
                0, width * page, page, dtype=torch.int64, device=self.device
            )
        row_index = forward_batch.req_pool_indices[:rows]
        pages = self.req_to_token[
            row_index[:, None], self._tl_decode_offsets[None, :]
        ]
        table.copy_((pages // page).to(torch.int32))
        seq.copy_(forward_batch.seq_lens[:rows].to(torch.int32))
        if self._tl_shared_batch_ok(rows):
            state = self._tl_shared_state[rows]
            from sglang.srt.layers.attention.tilelang_fa_v100._kernels_shared_decode import (
                group_shared_pages,
            )

            groups = rows // _TL_SHARE_GROUP
            if _TL_SHARED_SORT_ROWS:
                self._tl_shared_pack_rows(state, table, seq, page, groups)
                table_sorted = state["table"]
                seq_sorted = state["seq"]
            else:
                table_sorted = table
                seq_sorted = seq
            shared_pages = group_shared_pages(
                table_sorted, seq_sorted, groups, _TL_SHARE_GROUP, page
            )
            state["shared_tokens"].copy_(shared_pages * page)
            # Page indices, not tokens: the forward multiplies by page_size to
            # get the page-aligned suffix start.
            state["start_pages"].copy_(
                shared_pages.repeat_interleave(_TL_SHARE_GROUP)
            )
            state["suffix_lens"].copy_(
                seq_sorted - shared_pages.repeat_interleave(_TL_SHARE_GROUP) * page
            )

    def _tl_shared_pack_rows(self, state, table, seq, page, groups):
        """Order rows so each 8-row group holds one prefix family.

        The key is the page id at the first ``_TL_SHARED_SORT_LEVELS`` page
        offsets where the batch differs at all: two rows only share a physical
        page when their prefixes coincide, so sorting by the shallowest
        discriminator (then the next ones) packs each family together. Padded
        rows decode seq_len<=1 and sort last, where a zero-length shared range is
        harmless. Every step here is fixed-shape and device-side — the ranks come
        from a cumsum and a scatter, so no ``nonzero``/``tolist`` host sync is
        introduced into the per-step path.
        """
        rows, width = table.shape
        device = table.device
        padded = seq <= 1
        # Which page offsets separate the batch at all. Padding must not perturb
        # this, so those rows are compared as if they were row 0 (a device-side
        # where, not a branch on a device scalar).
        masked = torch.where(padded[:, None], table[0:1], table)
        varies = (masked != masked[0:1]).any(dim=0)
        rank = torch.cumsum(varies.to(torch.int64), dim=0) - 1
        slot = torch.where(
            varies & (rank < _TL_SHARED_SORT_LEVELS),
            rank,
            torch.full_like(rank, _TL_SHARED_SORT_LEVELS),
        )
        levels = torch.zeros(
            _TL_SHARED_SORT_LEVELS + 1, dtype=torch.int64, device=device
        )
        levels.scatter_(0, slot, torch.arange(width, dtype=torch.int64, device=device))
        levels = levels[:_TL_SHARED_SORT_LEVELS]
        base = int(self.token_to_kv_pool.size) // page + 1
        # One advanced-index gather for every level, then a Horner evaluation.
        columns = table.index_select(1, levels).to(torch.int64)
        key = torch.zeros(rows, dtype=torch.int64, device=device)
        for level in range(_TL_SHARED_SORT_LEVELS):
            key = key * base + columns[:, level]
        key = torch.where(
            padded, torch.full_like(key, torch.iinfo(torch.int64).max), key
        )
        order = torch.argsort(key, stable=True).to(torch.int32)
        state["order"].copy_(order)
        state["inverse"].copy_(torch.argsort(order).to(torch.int32))
        state["table"].copy_(table.index_select(0, order))
        state["seq"].copy_(seq.index_select(0, order))

    def _tl_decode_measure_sharing(self, forward_batch):
        """Log the real in-batch physical page sharing of this decode batch.

        Measurement only: it copies the page table to the host, so it runs from
        the out-of-graph metadata hook (once per decode step, never during
        capture) and only for SGLANG_TL_DECODE_SHARE_STEPS steps.
        """
        rows = int(forward_batch.batch_size)
        padding = int(getattr(forward_batch, "num_padding", 0) or 0)
        rows = max(rows - padding, 0)
        # Below one group there is nothing to measure (and warm-up decodes are
        # single-request steps).
        if rows < _TL_SHARE_GROUP:
            return
        page = self.page_size
        width = self._tl_decode_page_width()
        if self._tl_decode_offsets is None or self._tl_decode_offsets.numel() != width:
            self._tl_decode_offsets = torch.arange(
                0, width * page, page, dtype=torch.int64, device=self.device
            )
        row_index = forward_batch.req_pool_indices[:rows]
        pages = (
            self.req_to_token[row_index[:, None], self._tl_decode_offsets[None, :]]
            // page
        ).cpu().tolist()
        lens = forward_batch.seq_lens[:rows].to("cpu").tolist()
        logical = 0
        seen = set()
        per_row_pages = []
        for row in range(rows):
            used = -(-int(lens[row]) // page)
            row_pages = pages[row][:used]
            per_row_pages.append(row_pages)
            logical += used
            seen.update(row_pages)
        groups = -(-rows // _TL_SHARE_GROUP)
        shared_pages = []
        for group in range(groups):
            members = [
                per_row_pages[row]
                for row in range(
                    group * _TL_SHARE_GROUP,
                    min((group + 1) * _TL_SHARE_GROUP, rows),
                )
                if lens[row] > 0
            ]
            if not members:
                shared_pages.append(0)
                continue
            base = members[0]
            shortest = min(len(member) for member in members)
            common = 0
            for index in range(shortest):
                if all(member[index] == base[index] for member in members):
                    common += 1
                else:
                    break
            shared_pages.append(common)
        shared_tokens = [count * page for count in shared_pages]
        dedupable_reads = 0
        total_reads = 0
        for group in range(groups):
            members = list(
                range(
                    group * _TL_SHARE_GROUP,
                    min((group + 1) * _TL_SHARE_GROUP, rows),
                )
            )
            for row in members:
                total_reads += -(-int(lens[row]) // page)
            # The shared prefix is one read per group instead of one per member.
            dedupable_reads += shared_pages[group] * max(len(members) - 1, 0)
        # What the kernels actually used this step: with row packing the groups
        # are not the fixed consecutive rows above, so the achieved sharing has
        # to be reported separately from the fixed-group estimate.
        packed_tokens = None
        shared_state = self._tl_shared_state.get(rows)
        if shared_state is not None and self._tl_shared_ok:
            packed_tokens = shared_state["shared_tokens"].tolist()
        logger.warning(
            "TLDECODE_SHARE %s",
            {
                "rows": rows,
                "packed_group_shared_tokens": packed_tokens,
                "seq_tokens": sum(int(length) for length in lens),
                "logical_pages": logical,
                "distinct_pages": len(seen),
                "page_reuse_ratio": round(1.0 - len(seen) / logical, 4)
                if logical
                else 0.0,
                "group_size": _TL_SHARE_GROUP,
                "groups": groups,
                "group_shared_pages": shared_pages,
                "group_shared_tokens": shared_tokens,
                "group_coverage": round(
                    sum(1 for count in shared_pages if count > 0) / groups, 3
                ),
                "shared_page_fraction_of_reads": round(
                    dedupable_reads / total_reads, 4
                )
                if total_reads
                else 0.0,
            },
        )
        self._tl_decode_share_left -= 1

    def _tl_decode_state(self, rows, device):
        """Persistent page table + seq lengths for one decode batch size."""
        state = self._tl_decode_states.get(rows)
        if state is None:
            width = self._tl_decode_page_width()
            state = (
                torch.zeros(rows, width, dtype=torch.int32, device=device),
                torch.zeros(rows, dtype=torch.int32, device=device),
                torch.zeros(rows, dtype=torch.int32, device=device),
            )
            self._tl_decode_states[rows] = state
        return state

    def _tl_shared_batch_ok(self, rows) -> bool:
        """Shared-prefix grouping needs a whole number of 8-request groups."""
        return (
            self._tl_shared_ok
            and rows >= _TL_SHARE_GROUP
            and rows % _TL_SHARE_GROUP == 0
        )

    def _tl_shared_kernels_for(self, rows):
        kernels = self._tl_shared_kernels.get(rows)
        if kernels is not None:
            return kernels
        pool = self.token_to_kv_pool
        page = self.page_size
        heads = self.num_head
        heads_kv = self.num_kv_head
        dim = getattr(pool, "head_dim", self.v_head_dim)
        num_pages = (int(pool.size) + page) // page
        from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
            _min_tokens_per_split,
        )
        from sglang.srt.layers.attention.tilelang_fa_v100._kernels_shared_decode import (
            get_shared_decode_kernels,
        )

        # Private-suffix tuning is independent from the shared-prefix kernel.
        # These static shapes are compiled during backend warm-up, before graph
        # capture; no TileLang specialization is created in a captured step.
        suffix_splits = int(os.environ.get("SGLANG_V100_SHARED_SUFFIX_SPLITS", "1"))
        suffix_block_m = int(os.environ.get("SGLANG_V100_SHARED_SUFFIX_BLOCK_M", "32"))
        suffix_threads = int(os.environ.get("SGLANG_V100_SHARED_SUFFIX_THREADS", "256"))
        suffix_block_n = int(os.environ.get("SGLANG_V100_SHARED_SUFFIX_BLOCK_N", "64"))
        if suffix_splits not in (1, 2, 4, 8):
            raise ValueError("SGLANG_V100_SHARED_SUFFIX_SPLITS must be 1, 2, 4, or 8")
        if (suffix_block_m, suffix_threads) not in ((32, 256), (16, 64), (16, 128)):
            raise ValueError("unsupported shared suffix block_m/threads configuration")
        if suffix_block_n not in (32, 64, 128):
            raise ValueError("SGLANG_V100_SHARED_SUFFIX_BLOCK_N must be 32, 64, or 128")
        kernels = get_shared_decode_kernels(
            batch=rows,
            group_rows=_TL_SHARE_GROUP,
            heads=heads,
            heads_kv=heads_kv,
            dim=dim,
            page_size=page,
            max_blocks=self._tl_decode_page_width(),
            num_pages=num_pages,
            suffix_splits=suffix_splits,
            min_tokens_per_split=_min_tokens_per_split(),
            suffix_block_m=suffix_block_m,
            suffix_block_n=suffix_block_n,
            suffix_threads=suffix_threads,
        )
        self._tl_shared_kernels[rows] = kernels
        logger.info(
            "TileLang shared decode compiled batches=%d groups=%d heads=%d "
            "kv_heads=%d dim=%d pages=%d width=%d suffix=%d/%d/%d/%d",
            rows, rows // _TL_SHARE_GROUP, heads, heads_kv, dim, num_pages,
            self._tl_decode_page_width(), suffix_splits, suffix_block_m,
            suffix_threads, suffix_block_n,
        )
        return kernels

    def _tl_shared_forward(self, q, o, layer, forward_batch, rows, page, width):
        """Hydragen path: grouped shared prefix + private suffix + FP32 merge.

        The shared range is evaluated once per 8-request group over the pages all
        members own; each member then decodes only its private suffix through the
        E061 kernel; the two are combined with an exact FP32 log2-LSE merge.
        """
        _ = width
        table, _seq, _kv_start = self._tl_decode_state(rows, q.device)
        state = self._tl_shared_state[rows]
        order = state["order"] if _TL_SHARED_SORT_ROWS else None
        if order is not None:
            # The kernels read the packed page table, so they must read the
            # matching packed queries; the merged output is scattered back below.
            table = state["table"]
        start_pages = state["start_pages"]
        suffix_lens = state["suffix_lens"]
        shared_tokens = state["shared_tokens"]
        k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buf = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        heads, dim, heads_kv = (
            layer.tp_q_head_num,
            layer.qk_head_dim,
            layer.tp_k_head_num,
        )
        num_pages = k_buf.numel() // (page * heads_kv * dim)
        prefix, suffix, merge = self._tl_shared_kernels_for(rows)
        if self._tl_decode_lut is None:
            self._tl_decode_lut = torch.empty(
                256, dtype=torch.float16, device=q.device
            )
        k4 = k_buf.view(num_pages, page, heads_kv, dim)
        v4 = v_buf.view(num_pages, page, heads_kv, dim)
        q3 = q.view(rows, heads, dim)
        if order is not None:
            q3 = q3.index_select(0, order)
        scale = float(layer.scaling)
        # Page-aligned suffix start in tokens: the prefix kernel owns [0, start).
        start_tokens = (start_pages * page).to(torch.int32)
        prefix_o, prefix_lse = prefix(q3, k4, v4, table, shared_tokens, scale)
        suffix_o, suffix_lse = suffix(
            q3, k4, v4, self._tl_decode_lut, table, suffix_lens, start_tokens,
            scale, 1.0, 1.0,
        )
        out = merge(
            prefix_o,
            prefix_lse,
            suffix_o,
            suffix_lse,
            suffix_lens,
            shared_tokens,
        )
        if order is not None:
            out = out.index_select(0, state["inverse"])
        if _TL_SHARED_VERIFY and not torch.cuda.is_current_stream_capturing():
            self._tl_shared_verify(
                q.view(rows, heads, dim), o, layer, forward_batch, rows, out, state
            )
        o.view(rows, heads, dim).copy_(out)
        _TL_DECODE_STATS["calls"] += 1
        return True

    def _tl_shared_verify(self, q3, o, layer, forward_batch, rows, out, state):
        """Debug-only: run the E061 kernel on the same layer and compare."""
        page = self.page_size
        heads, dim, heads_kv = (
            layer.tp_q_head_num,
            layer.qk_head_dim,
            layer.tp_k_head_num,
        )
        k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buf = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        num_pages = k_buf.numel() // (page * heads_kv * dim)
        table, seq, kv_start = self._tl_decode_state(rows, q3.device)
        base, combine = self._tl_decode_kernels[
            (rows, heads, heads_kv, dim, num_pages)
        ]
        if self._tl_decode_lut is None:
            self._tl_decode_lut = torch.empty(
                256, dtype=torch.float16, device=q3.device
            )
        k4 = k_buf.view(num_pages, page, heads_kv, dim)
        v4 = v_buf.view(num_pages, page, heads_kv, dim)
        partial_o, partial_lse = base(
            q3, k4, v4, self._tl_decode_lut, table, seq, kv_start,
            float(layer.scaling), 1.0, 1.0,
        )
        ref = combine(partial_o, partial_lse, seq)
        delta = (out.float() - ref.float()).abs().max().item()
        logger.info(
            "TLDECODE_VERIFY layer=%d rows=%d shared=%s suffix=%s seq=%s maxdiff=%.5f",
            layer.layer_id, rows,
            state["shared_tokens"][:2].tolist(),
            state["suffix_lens"][:2].tolist(),
            seq[:2].tolist(), delta,
        )

    def _tl_decode_forward(self, q, o, layer, forward_batch) -> bool:
        """Grouped exact split-KV decode over this layer's own KV pool."""
        rows = int(q.shape[0])
        page = self.page_size
        width = self._tl_decode_page_width()
        if self._tl_shared_batch_ok(rows):
            return self._tl_shared_forward(
                q, o, layer, forward_batch, rows, page, width
            )
        table, seq, kv_start = self._tl_decode_state(rows, q.device)

        k_buf = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buf = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        heads, dim, heads_kv = layer.tp_q_head_num, layer.qk_head_dim, layer.tp_k_head_num
        num_pages = k_buf.numel() // (page * heads_kv * dim)
        key = (rows, heads, heads_kv, dim, num_pages)
        kernels = self._tl_decode_kernels.get(key)
        if kernels is None:
            from sglang.srt.layers.attention.tilelang_fa_v100._kernels_paged_decode import (
                get_paged_decode_kernels,
            )

            # 32 query rows x 256 threads is the measured V100 optimum: 64
            # wastes twice the tensor-core M tiles, 16 cannot fill the warps.
            partial, combine, _max_splits = get_paged_decode_kernels(
                batch=rows,
                heads=heads,
                heads_kv=heads_kv,
                dim=dim,
                page_size=page,
                num_pages=num_pages,
                max_blocks=width,
                block_m=32,
                threads=256,
            )
            kernels = (partial, combine)
            self._tl_decode_kernels[key] = kernels
            logger.info(
                "TileLang decode compiled batches=%d heads=%d kv_heads=%d dim=%d "
                "pages=%d width=%d (missed warm-up)",
                rows, heads, heads_kv, dim, num_pages, width,
            )
        partial, combine = kernels
        if self._tl_decode_lut is None:
            # ABI placeholder in the FP16 specialization.
            self._tl_decode_lut = torch.empty(
                256, dtype=torch.float16, device=q.device
            )
        k4 = k_buf.view(num_pages, page, heads_kv, dim)
        v4 = v_buf.view(num_pages, page, heads_kv, dim)
        partial_o, partial_lse = partial(
            q.view(rows, heads, dim),
            k4,
            v4,
            self._tl_decode_lut,
            table,
            seq,
            kv_start,
            float(layer.scaling),
            1.0,
            1.0,
        )
        out = combine(partial_o, partial_lse, seq)
        o.view(rows, heads, dim).copy_(out[:rows])
        _TL_DECODE_STATS["calls"] += 1
        return True

    def _dense_one_shot_kv_indptr_for(self, forward_batch: ForwardBatch):
        """Cumulative full sequence lengths addressing the one-shot K/V rows.

        The MHA one-shot K/V is gathered with fetch_mha_one_shot_kv_indices(),
        which lays sequences out back to back at their full seq_len -- so the
        row offsets are cumsum(seq_lens), not the prefix-only kv_indptr that
        forward_metadata carries for the paged extend path.
        """
        if self._dense_one_shot_kv_indptr is None:
            bs = forward_batch.batch_size
            kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=self.device)
            kv_indptr[1:] = torch.cumsum(forward_batch.seq_lens[:bs], dim=0)
            self._dense_one_shot_kv_indptr = kv_indptr
        return self._dense_one_shot_kv_indptr

    def _forward_extend_dense_one_shot(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
        logits_soft_cap: float,
        sinks: Optional[torch.Tensor] = None,
        score_mod=None,
    ):
        # Guarded rather than silently fallen back on: dropping to
        # extend_attention_fwd with a longer-than-q k/v would read the wrong
        # rows and quietly return wrong numbers.
        if sinks is not None or score_mod is not None:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support sinks/score_mod"
            )
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support sliding windows"
            )
        if layer.k_scale is not None or layer.v_scale is not None:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support KV descales"
            )
        if layer.xai_temperature_len is not None and layer.xai_temperature_len > 0:
            raise NotImplementedError(
                "Triton dense one-shot prefill does not support xai temperature"
            )

        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view(-1, layer.tp_k_head_num, layer.v_head_dim)

        if self.can_use_dense_prefill_fp8(
            q, k, v, is_causal=causal, logit_cap=logits_soft_cap
        ):
            # Cast Q, K and V separately, matching the zero-prefix FP8 gate in
            # extend_attention_fwd (and Aiter's opt-in behavior).
            q = q.to(torch.float8_e4m3fn)
            k = k.to(torch.float8_e4m3fn)
            v = v.to(torch.float8_e4m3fn)

        self.dense_prefill_attention_fwd(
            q,
            k.contiguous(),
            v.contiguous(),
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            self.forward_metadata.qo_indptr,
            self._dense_one_shot_kv_indptr_for(forward_batch),
            self.forward_metadata.max_extend_len,
            sm_scale=layer.scaling,
            logit_cap=logits_soft_cap,
            is_causal=causal,
        )
        return o

    def _forward_extend_dcp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
        logits_soft_cap: float,
        sinks: Optional[torch.Tensor],
    ):
        if sinks is not None:
            raise NotImplementedError("DCP Triton extend does not support sinks")
        if self.forward_metadata.custom_mask is not None:
            raise NotImplementedError("DCP Triton extend does not support custom masks")
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            raise NotImplementedError(
                "DCP Triton extend does not support sliding window"
            )

        group = get_parallel().dcp_group
        q_local = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous()
        total_tokens, local_heads, _ = q_local.shape

        kv_indptr = self.forward_metadata.kv_indptr
        kv_indices = self.forward_metadata.kv_indices
        max_extend_len = self.forward_metadata.max_extend_len

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        k_buffer = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buffer = self.token_to_kv_pool.get_value_buffer(layer.layer_id)

        current_out = torch.zeros(
            (total_tokens, local_heads, layer.v_head_dim),
            device=q.device,
            dtype=torch.float32,
        )
        current_lse = torch.full(
            (total_tokens, local_heads),
            -float("inf"),
            device=q.device,
            dtype=torch.float32,
        )

        # Select the replicated K/V heads matching this rank's Q shard.
        if k.numel() > 0:
            if layer.tp_k_head_num > 1:
                kv_head_start = (
                    group.rank_in_group * layer.tp_k_head_num // group.world_size
                )
                kv_head_end = max(
                    (group.rank_in_group + 1) * layer.tp_k_head_num // group.world_size,
                    kv_head_start + 1,
                )
                k = k[:, kv_head_start:kv_head_end]
                v = v[:, kv_head_start:kv_head_end]

            empty_kv_indptr = torch.zeros_like(kv_indptr)
            self.extend_attention_fwd(
                q_local,
                k.contiguous(),
                v.contiguous(),
                current_out,
                k_buffer,
                v_buffer,
                self.forward_metadata.qo_indptr,
                empty_kv_indptr,
                kv_indices[:0],
                None,
                causal,
                None,
                max_extend_len,
                1.0,
                1.0,
                sm_scale=layer.scaling,
                logit_cap=logits_soft_cap,
                xai_temperature_len=layer.xai_temperature_len,
                lse_extend=current_lse,
                skip_prefix=True,
            )

        if kv_indices.numel() == 0:
            return current_out.reshape(-1, layer.tp_q_head_num * layer.v_head_dim).to(
                q.dtype
            )

        # Prefix KV is sharded across DCP ranks, so compute each rank's
        # partial attention with all gathered query heads and merge by LSE.
        q_all = group.all_gather(q_local, dim=1).contiguous()
        total_heads = q_all.shape[1]
        prefix_out = torch.zeros(
            (total_tokens, total_heads, layer.v_head_dim),
            device=q.device,
            dtype=torch.float32,
        )
        prefix_lse = torch.full(
            (total_tokens, total_heads),
            -float("inf"),
            device=q.device,
            dtype=torch.float32,
        )
        empty_k = k[:0].contiguous()
        empty_v = v[:0].contiguous()
        self.extend_attention_fwd(
            q_all,
            empty_k,
            empty_v,
            prefix_out,
            k_buffer,
            v_buffer,
            self.forward_metadata.qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            False,
            None,
            max_extend_len,
            k_descale,
            v_descale,
            sm_scale=layer.scaling,
            logit_cap=logits_soft_cap,
            xai_temperature_len=layer.xai_temperature_len,
            lse_extend=prefix_lse,
            skip_extend=True,
        )

        prefix_out, prefix_lse = cp_lse_ag_out_rs_mha(
            prefix_out, prefix_lse, group, return_lse=True
        )
        final_lse = torch.logaddexp(prefix_lse, current_lse)
        prefix_scale = torch.exp(prefix_lse - final_lse).unsqueeze(-1)
        current_scale = torch.exp(current_lse - final_lse).unsqueeze(-1)
        prefix_scale = torch.nan_to_num(prefix_scale, nan=0.0, posinf=0.0, neginf=0.0)
        current_scale = torch.nan_to_num(current_scale, nan=0.0, posinf=0.0, neginf=0.0)
        out = prefix_out * prefix_scale + current_out * current_scale
        return out.reshape(-1, layer.tp_q_head_num * layer.v_head_dim).to(q.dtype)

    def _forward_extend_unified(
        self,
        q: torch.Tensor,
        o: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
        logits_soft_cap: float,
        sinks: Optional[torch.Tensor],
        score_mod=None,
        aux_tensors=None,
    ):
        """
        Unified 1-stage extend attention for deterministic inference.
        Both prefix and extend KV are accessed through unified kv_indices.
        """
        bs = forward_batch.batch_size

        # Determine sliding window settings
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            bidirectional_extend = (
                layer.attn_type == AttentionType.DECODER_BIDIRECTIONAL
            )
            sliding_window_size = (
                -1 if bidirectional_extend else layer.sliding_window_size
            )
            # Note: for unified kernel, we use full kv_indptr (not window)
            prefix_kv_indptr = self.forward_metadata.window_kv_indptr
            prefix_kv_indices = self.forward_metadata.window_kv_indices
            # Compute window start positions (absolute position of first key in window)
            # window_start_pos = seq_len - window_len
            window_kv_lens = prefix_kv_indptr[1 : bs + 1] - prefix_kv_indptr[:bs]
            if forward_batch.extend_prefix_lens is not None:
                window_start_pos = (
                    forward_batch.extend_prefix_lens[:bs] - window_kv_lens
                )
            elif forward_batch.forward_mode.is_target_verify():
                window_start_pos = forward_batch.seq_lens[:bs] - window_kv_lens
            else:
                window_start_pos = None
            # The padding is masked only by the sliding-window mask, so a layer
            # that attends bidirectionally keeps the unpadded list.
            if (
                sliding_window_size > 0
                and self.forward_metadata.aligned_window_kv_indptr is not None
            ):
                prefix_kv_indptr = self.forward_metadata.aligned_window_kv_indptr
                prefix_kv_indices = self.forward_metadata.aligned_window_kv_indices
                window_start_pos = forward_batch.extend_prefix_lens[:bs] - (
                    prefix_kv_indptr[1 : bs + 1] - prefix_kv_indptr[:bs]
                )
        else:
            sliding_window_size = -1
            prefix_kv_indptr = self.forward_metadata.kv_indptr
            prefix_kv_indices = self.forward_metadata.kv_indices
            window_start_pos = None

        extend_kv_indices = forward_batch.out_cache_loc
        pool = self.token_to_kv_pool
        if (
            layer.sliding_window_size is not None
            and layer.sliding_window_size > -1
            and isinstance(pool, SWAKVPool)
            and pool.layers_mapping[layer.layer_id][1]
        ):
            extend_kv_indices = self.forward_metadata.swa_out_cache_loc
            assert extend_kv_indices is not None, (
                "window-layer extend before the metadata carried a "
                "sliding-window write loc"
            )

        # Capture batches may not have a spec_info, so use the attention
        # metadata's resolved uniform verify width when extend lengths are absent.
        if forward_batch.extend_seq_lens is None:
            if not forward_batch.forward_mode.is_target_verify():
                raise RuntimeError(
                    "extend_seq_lens is None outside TARGET_VERIFY mode."
                )
            extend_seq_lens = torch.full(
                (bs,),
                self.forward_metadata.max_extend_len,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            extend_seq_lens = forward_batch.extend_seq_lens

        if forward_batch.extend_start_loc is None:
            extend_start_loc = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=self.device),
                    torch.cumsum(extend_seq_lens[:-1], dim=0),
                ]
            )
        else:
            extend_start_loc = forward_batch.extend_start_loc

        unified_kv_indptr, unified_kv_indices, prefix_lens = (
            self.build_unified_kv_indices(
                prefix_kv_indptr,
                prefix_kv_indices,
                extend_start_loc,
                extend_seq_lens,
                extend_kv_indices,
                bs,
            )
        )

        # Convert prefix_lens to int32 for the kernel
        prefix_lens = prefix_lens.to(torch.int32)

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        # Call unified kernel
        self.extend_attention_fwd_unified(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            k_descale,
            v_descale,
            self.forward_metadata.qo_indptr,
            unified_kv_indptr,
            unified_kv_indices,
            prefix_lens,
            self.forward_metadata.max_extend_len,
            custom_mask=self.forward_metadata.custom_mask,
            mask_indptr=self.forward_metadata.mask_indptr,
            sm_scale=layer.scaling,
            logit_cap=logits_soft_cap,
            is_causal=causal,
            sliding_window_size=sliding_window_size,
            sinks=sinks,
            window_start_pos=window_start_pos,
            xai_temperature_len=layer.xai_temperature_len,
            page_size=self.page_size,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
        )

        return o

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
        score_mod=None,
        aux_tensors=None,
    ):
        # During torch.compile, there is a bug in rotary_emb that causes the
        # output value to have a 3D tensor shape. This reshapes the output correctly.
        q = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)

        # TODO: reuse the buffer across layers
        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        logits_soft_cap = logit_capping_mod(layer.logit_capping_method, layer.logit_cap)

        if save_kv_cache:
            swa_loc = self.forward_metadata.swa_out_cache_loc
            if (
                self.is_draft_runner
                and forward_batch.spec_info is not None
                and swa_loc is not None
            ):
                # KVWriteLoc keeps a longer swa_loc's prefix, but a draft step's
                # slice of the window is not a prefix of it.
                assert swa_loc.shape[0] == forward_batch.out_cache_loc.shape[0], (
                    f"draft step swa_out_cache_loc has {swa_loc.shape[0]} "
                    f"entries for {forward_batch.out_cache_loc.shape[0]} tokens"
                )
            if self.use_mla:
                if layer.k_scale is not None:
                    # MLATokenToKVPool doesn't accept scale parameters; k is unused
                    # after this point in decode, so scale in place.
                    k.div_(layer.k_scale)
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc.for_batch(
                        forward_batch,
                        swa_loc=self.forward_metadata.swa_out_cache_loc,
                    ),
                    k,
                    v,
                )
            else:
                self._set_kv_buffer(
                    forward_batch,
                    layer,
                    KVWriteLoc.for_batch(
                        forward_batch,
                        swa_loc=self.forward_metadata.swa_out_cache_loc,
                    ),
                    k,
                    v,
                    layer.k_scale,
                    layer.v_scale,
                )

        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            kv_indptr = self.forward_metadata.window_kv_indptr
            kv_indices = self.forward_metadata.window_kv_indices
            # A null read rail reaches Triton as `None + offsets` and fails as
            # an unreadable IR-build error; say what is actually missing.
            assert kv_indices is not None, (
                f"layer {layer.layer_id} is a sliding-window layer but this "
                "forward built no window_kv_indices; a multi-step draft gets the "
                "per-step window rail whenever its model has a window "
                "(TritonMultiStepDraftBackend.window_rail)."
            )
        else:
            kv_indptr = self.forward_metadata.kv_indptr
            kv_indices = self.forward_metadata.kv_indices

        if layer.k_scale is not None and layer.v_scale is not None:
            k_descale = layer.k_scale_float
            v_descale = layer.v_scale_float
        else:
            k_descale = 1.0
            v_descale = 1.0

        # Select the correctly-sized attn_logits buffer for this layer.
        # The triton kernel's // Lv stride trick requires attn_logits.shape[-1]
        # to exactly match the layer's v_head_dim.
        attn_logits = self.forward_metadata.attn_logits
        if (
            self.forward_metadata.swa_attn_logits is not None
            and layer.v_head_dim == self.swa_v_head_dim
        ):
            attn_logits = self.forward_metadata.swa_attn_logits

        # Resolve Work-Centric (Lean) Attention activation. In auto mode (None) the decision
        # depends on whether this forward is a CUDA-graph capture: during capture seq_lens are
        # the fill value (1), so the seq-len gate would always bake the standard kernel and Lean
        # would never activate on the default path. There we key the bake on capture-time-known
        # signals (batch, head-tiles, is_mla) via lean_capture_policy -- Lean's fixed persistent
        # grid still adapts to raggedness on-device at replay. In eager decode, real seq_lens
        # are known, so lean_decode_seqlen_gate uses them. Deterministic inference requires
        # the batch-invariant standard path; the SGLANG_DISABLE_LEAN_ATTENTION kill-switch
        # also forces that path. Otherwise, an explicit True/False override is respected.
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if self.enable_deterministic or envs.SGLANG_DISABLE_LEAN_ATTENTION.get():
            enable_lean = False
        else:
            enable_lean = self.enable_lean_attention
            if enable_lean is None:
                kv_group_num = layer.tp_q_head_num // layer.tp_k_head_num
                is_mla = layer.qk_head_dim != layer.v_head_dim
                if get_is_capture_mode():
                    enable_lean = self._lean_capture_policy(
                        layer.tp_q_head_num,
                        kv_group_num,
                        forward_batch.batch_size,
                        is_mla,
                    )
                else:
                    enable_lean = self._lean_decode_seqlen_gate(
                        layer.tp_q_head_num,
                        kv_group_num,
                        forward_batch.batch_size,
                        forward_batch.seq_lens_sum,
                        is_mla,
                    )

        if self.dcp_size > 1:
            if score_mod is not None:
                raise NotImplementedError(
                    "DCP Triton decode does not support score_mod"
                )
            group = get_parallel().dcp_group
            with use_symmetric_memory(group):
                q_for_decode = q.view(
                    -1, layer.tp_q_head_num, layer.qk_head_dim
                ).contiguous()
            q_for_decode = group.all_gather(q_for_decode, dim=1).contiguous()
            o_for_decode = torch.empty(
                (q_for_decode.shape[0], q_for_decode.shape[1], layer.v_head_dim),
                dtype=torch.float32,
                device=q.device,
            )
            self.forward_metadata.attn_lse.fill_(-float("inf"))
            self.decode_attention_fwd(
                q_for_decode,
                self.token_to_kv_pool.get_key_buffer(layer.layer_id),
                self.token_to_kv_pool.get_value_buffer(layer.layer_id),
                o_for_decode,
                kv_indptr,
                kv_indices,
                attn_logits,
                self.forward_metadata.attn_lse,
                self.forward_metadata.num_kv_splits,
                self.max_kv_splits,
                layer.scaling,
                k_descale,
                v_descale,
                logit_cap=logits_soft_cap,
                sinks=sinks,
                xai_temperature_len=layer.xai_temperature_len,
                enable_lean=enable_lean,
                lean_Mp=self.forward_metadata.lean_Mp,
                lean_Lp=self.forward_metadata.lean_Lp,
                lean_Op=self.forward_metadata.lean_Op,
                lean_locks=self.forward_metadata.lean_locks,
                uneven_batch=self.forward_metadata.uneven_batch,
            )
            local_lse = torch.logsumexp(
                self.forward_metadata.attn_lse[
                    : q_for_decode.shape[0], : q_for_decode.shape[1], :
                ],
                dim=-1,
            )
            o = cp_lse_ag_out_rs_mha(o_for_decode, local_lse, group)
            return o.reshape(-1, layer.tp_q_head_num * layer.v_head_dim).to(q.dtype)

        if self._tl_decode_ok and self._tl_decode_ready(layer, forward_batch, q):
            if self._tl_decode_forward(q, o, layer, forward_batch):
                return o

        self.decode_attention_fwd(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            self.token_to_kv_pool.get_key_buffer(layer.layer_id),
            self.token_to_kv_pool.get_value_buffer(layer.layer_id),
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            kv_indptr,
            kv_indices,
            attn_logits,
            self.forward_metadata.attn_lse,
            self.forward_metadata.num_kv_splits,
            self.max_kv_splits,
            layer.scaling,
            k_descale,
            v_descale,
            logit_cap=logits_soft_cap,
            sinks=sinks,
            xai_temperature_len=layer.xai_temperature_len,
            has_mla=self.use_mla,
            use_pdl=self.use_pdl,
            page_size=self.page_size,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            enable_lean=enable_lean,
            lean_Mp=self.forward_metadata.lean_Mp,
            lean_Lp=self.forward_metadata.lean_Lp,
            lean_Op=self.forward_metadata.lean_Op,
            lean_locks=self.forward_metadata.lean_locks,
            uneven_batch=self.forward_metadata.uneven_batch,
        )
        return o


class TritonMultiStepDraftBackend:
    """
    Wrap multiple triton attention backends as one for multiple consecutive
    draft decoding steps.
    """

    needs_cpu_seq_lens: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        max_bs = model_runner.req_to_token_pool.size * self.topk
        self.kv_indptr = torch.zeros(
            (
                self.speculative_num_steps,
                max_bs + 1,
            ),
            dtype=torch.int32,
            device=model_runner.device,
        )
        self.attn_backends: List[TritonAttnBackend] = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                TritonAttnBackend(
                    model_runner,
                    skip_prefill=True,
                    kv_indptr_buf=self.kv_indptr[i],
                )
            )
        self.max_context_len = self.attn_backends[0].max_context_len
        self.num_head = (
            model_runner.model_config.get_max_num_attention_heads()
            // get_parallel().attn_tp_size
        )
        self.device = model_runner.device
        # Cached variables for generate_draft_decode_kv_indices
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.pool_len = model_runner.req_to_token_pool.req_to_token.shape[1]
        self.page_size = get_schedule().page_size
        self.draft_window_size, self.draft_sink_size = resolve_draft_decode_window(
            model_runner
        )
        self.kv_index_translator = model_runner.kv_index_translator
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        # Each draft step's window layers read a window-clipped rail of their
        # own: the draft's chain is not part of the committed prefix yet.
        self.sliding_window_size = model_runner.sliding_window_size
        self.window_rail = (
            self.sliding_window_size is not None and self.sliding_window_size > 0
        )
        self.window_kv_indptr = (
            torch.zeros(
                (self.speculative_num_steps, max_bs + 1),
                dtype=torch.int32,
                device=model_runner.device,
            )
            if self.window_rail
            else None
        )
        self.cuda_graph_window_kv_indices = None

    def common_template(
        self,
        forward_batch: ForwardBatch,
        kv_indices_buffer: Optional[torch.Tensor],
        call_fn: int,
        window_kv_indices_buffer: Optional[torch.Tensor] = None,
    ):
        if kv_indices_buffer is None:
            kv_indices_buffer = self.cuda_graph_kv_indices
        if window_kv_indices_buffer is None:
            window_kv_indices_buffer = self.cuda_graph_window_kv_indices

        num_seqs = forward_batch.batch_size
        bs = self.topk * num_seqs
        seq_lens_sum = forward_batch.seq_lens_sum
        if seq_lens_sum is None:
            # seq_lens_sum here only slice-clamps a preallocated kv_indices buffer;
            # over-estimate is safe. Use a static UB to skip the per-iter .sum().item() D2H.
            seq_lens_sum = num_seqs * self.max_context_len

        src = self.kv_index_translator.read_source(
            forward_batch.kv_loc_plan,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=num_seqs,
        )
        generate_draft_decode_kv_indices[
            (self.speculative_num_steps, num_seqs, self.topk)
        ](
            src.row_ids,
            src.ids,
            forward_batch.seq_lens,
            kv_indices_buffer,
            self.kv_indptr,
            forward_batch.positions,
            src.row_stride,
            kv_indices_buffer.shape[1],
            self.kv_indptr.shape[1],
            next_power_of_2(num_seqs),
            next_power_of_2(self.speculative_num_steps),
            next_power_of_2(bs),
            self.page_size,
            self.draft_window_size,
            self.draft_sink_size,
            ENTRY_PAGE_SIZE=src.entry_page_size,
            v2p=src.v2p,
            TRANSLATE=src.v2p is not None,
        )
        if self.window_rail:
            self._fill_window_rail(forward_batch, window_kv_indices_buffer, bs)

        if call_fn is None:
            return

        for i in range(self.speculative_num_steps - 1):
            forward_batch.spec_info.kv_indptr = self.kv_indptr[i, : bs + 1]
            forward_batch.spec_info.kv_indices = kv_indices_buffer[i][
                : draft_kv_indices_used_len(seq_lens_sum, self.topk, bs, i + 1)
            ]
            if self.window_rail:
                forward_batch.spec_info.window_kv_indptr = self.window_kv_indptr[
                    i, : bs + 1
                ]
                forward_batch.spec_info.window_kv_indices = window_kv_indices_buffer[i][
                    : bs * self.sliding_window_size
                ]
            call_fn(i, forward_batch)

    @contextlib.contextmanager
    def _step_writes(self, forward_batch, step: int):
        """Bind draft step ``step``'s slice of the batch's write ids, as
        `EagleWorkerV2.draft_forward` slices them, and its columns of the
        iteration's write window, while a per-step backend derives its write
        targets (the swa ids included) from the batch."""
        loc, cols = forward_batch.out_cache_loc, forward_batch.kv_loc_cols
        if loc is None or not self.attn_backends[step].use_sliding_window_kv_pool:
            yield
            return
        num_steps = self.speculative_num_steps
        if cols is None:
            # The draft's own window, each row laid out (topk, num_steps).
            step_cols = slice(step, None, num_steps)
        else:
            # A chain draft writes the leading columns of the verify window.
            assert self.topk == 1 and isinstance(cols, slice) and cols.step is None
            step_cols = slice(cols.start + step, cols.start + step + 1)
        forward_batch.out_cache_loc = per_step_draft_out_cache_loc(
            loc, forward_batch.batch_size, self.topk, num_steps
        )[step]
        forward_batch.kv_loc_cols = step_cols
        try:
            yield
        finally:
            forward_batch.out_cache_loc, forward_batch.kv_loc_cols = loc, cols

    def _fill_window_rail(
        self,
        forward_batch: ForwardBatch,
        window_kv_indices_buffer: torch.Tensor,
        bs: int,
    ) -> None:
        """Emit every step's window-clipped read ids into the per-step rows
        of ``window_kv_indices_buffer`` and their indptr into
        ``self.window_kv_indptr``. The reader selects FULL or SWA storage;
        the layer's window determines which positions to gather."""
        num_seqs = forward_batch.batch_size
        width = bs * self.sliding_window_size
        assert window_kv_indices_buffer.shape[1] >= width, (
            f"window rail row {window_kv_indices_buffer.shape[1]} < "
            f"{bs} branch(es) x window {self.sliding_window_size}"
        )
        src = self.kv_index_translator.read_source(
            forward_batch.kv_loc_plan,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=num_seqs,
            kind=self.kv_index_translator.window_kv_kind,
        )
        generate_draft_decode_window_kv_indices[
            (self.speculative_num_steps, num_seqs, self.topk)
        ](
            src.row_ids,
            src.ids,
            forward_batch.seq_lens,
            window_kv_indices_buffer,
            self.window_kv_indptr,
            forward_batch.positions,
            src.row_stride,
            window_kv_indices_buffer.shape[1],
            self.window_kv_indptr.shape[1],
            next_power_of_2(num_seqs),
            next_power_of_2(self.speculative_num_steps),
            next_power_of_2(bs),
            self.page_size,
            self.sliding_window_size,
            ENTRY_PAGE_SIZE=src.entry_page_size,
            v2p=src.v2p,
            TRANSLATE=src.v2p is not None,
        )
        if (
            not src.is_translated
            and self.kv_index_translator.window_kv_kind == IdSpaceKind.SLIDING_WINDOW
        ):
            # Static pool: the legacy full->swa translate, as
            # update_sliding_window_buffer applies it to the target's window.
            for i in range(self.speculative_num_steps):
                row = window_kv_indices_buffer[i][:width]
                row.copy_(self.token_to_kv_pool.translate_loc_from_full_to_swa(row))

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        kv_indices_width = draft_kv_indices_buffer_width(
            forward_batch.batch_size, self.topk, self.max_context_len
        )
        kv_indices = torch.empty(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int64,
            device=self.device,
        )
        window_kv_indices = None
        if self.window_rail:
            # zeros, not empty: a static pool translates the whole row.
            window_kv_indices = torch.zeros(
                (
                    self.speculative_num_steps,
                    forward_batch.batch_size * self.topk * self.sliding_window_size,
                ),
                dtype=torch.int64,
                device=self.device,
            )

        def call_fn(i, forward_batch):
            forward_batch.spec_info.kv_indptr = (
                forward_batch.spec_info.kv_indptr.clone()
            )
            forward_batch.spec_info.kv_indices = (
                forward_batch.spec_info.kv_indices.clone()
            )
            if self.window_rail:
                forward_batch.spec_info.window_kv_indptr = (
                    forward_batch.spec_info.window_kv_indptr.clone()
                )
                forward_batch.spec_info.window_kv_indices = (
                    forward_batch.spec_info.window_kv_indices.clone()
                )
            with self._step_writes(forward_batch, i):
                self.attn_backends[i].init_forward_metadata(forward_batch)

        self.common_template(
            forward_batch,
            kv_indices,
            call_fn,
            window_kv_indices_buffer=window_kv_indices,
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        kv_indices_width = draft_kv_indices_buffer_width(
            max_bs, self.topk, self.max_context_len
        )
        self.cuda_graph_kv_indices = torch.zeros(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int64,
            device=self.device,
        )
        self.cuda_graph_num_kv_splits = torch.full(
            (max_num_tokens,),
            self.attn_backends[0].max_kv_splits,
            dtype=torch.int32,
            device=self.device,
        )
        if self.window_rail:
            self.cuda_graph_window_kv_indices = torch.zeros(
                (
                    self.speculative_num_steps,
                    max_bs * self.topk * self.sliding_window_size,
                ),
                dtype=torch.int64,
                device=self.device,
            )

        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(
                max_bs,
                max_num_tokens,
                kv_indices_buf=self.cuda_graph_kv_indices[i],
                cuda_graph_num_kv_splits_buf=self.cuda_graph_num_kv_splits,
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        if in_capture:
            inner_fb = build_inner_fb_view(
                forward_batch,
                bs=forward_batch.batch_size,
                forward_mode=ForwardMode.DECODE,
            )

            def call_fn(i, _forward_batch):
                with self._step_writes(inner_fb, i):
                    self.attn_backends[i].init_forward_metadata_out_graph(
                        inner_fb, in_capture=True
                    )

            self.common_template(forward_batch, None, call_fn)
        else:
            bs = forward_batch.batch_size
            self.common_template(forward_batch, None, None)

            # NOTE: Multi-step's attention backends use the slice of
            # - kv_indptr buffer (cuda graph and non-cuda graph)
            # - kv_indices buffer (cuda graph only)
            # So we don't need to assign the KV indices inside the attention backend.

            # Compute num_kv_splits only once
            num_token = bs * self.topk
            self.attn_backends[-1].get_num_kv_splits(
                self.attn_backends[-1].cuda_graph_num_kv_splits[:num_token],
                forward_batch.seq_lens[:bs],
            )
            if self.attn_backends[0].use_sliding_window_kv_pool:
                # Each captured step writes its window layers through its own
                # backend's swa buffer: refill it from that step's columns.
                for i in range(self.speculative_num_steps - 1):
                    with self._step_writes(forward_batch, i):
                        self.attn_backends[i]._fill_cuda_graph_swa_out_cache_loc(
                            forward_batch
                        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)


def update_sliding_window_buffer(
    window_kv_indptr,
    translator,
    plan,
    req_pool_indices,
    sliding_window_size,
    seq_lens,
    bs,
    device=None,
    token_to_kv_pool=None,
    window_kv_indices=None,
):
    """Fill window KV buffers for sliding-window attention.

    Pass ``window_kv_indices`` to write into a pre-allocated buffer (CUDA-graph
    path); omit it (or pass ``None``) to allocate a fresh tensor (eager path,
    requires ``device``).

    Unified pool: the gather reads the swa sub-pool's own id space (built
    directly from virtual ids through the swa side's own v2p), so the window
    indices come out already swa-side ids -- no translate here, eager or
    captured. Static SWA pools gather full-token ids from req_to_token and keep
    the legacy full->swa translate below.
    """
    window_kv_lens = torch.minimum(
        seq_lens,
        torch.tensor(sliding_window_size),
    )
    window_kv_indptr[1 : bs + 1] = torch.cumsum(window_kv_lens, dim=0)
    window_kv_indptr = window_kv_indptr[: bs + 1]
    if window_kv_indices is None:
        window_kv_indices = torch.empty(
            window_kv_indptr[-1], dtype=torch.int64, device=device
        )
    window_kv_start_idx = seq_lens - window_kv_lens
    token_mapping = (
        token_to_kv_pool.full_to_swa_index_mapping
        if isinstance(token_to_kv_pool, SWAKVPool)
        else None
    )
    translated = translator.pack_read_stream(
        plan,
        req_pool_indices=req_pool_indices,
        seq_lens=window_kv_lens,
        indptr=window_kv_indptr,
        out=window_kv_indices,
        kv_start_idx=window_kv_start_idx,
        kind=translator.window_kv_kind,
        token_mapping=token_mapping,
    )
    if not translated and isinstance(token_to_kv_pool, BaseSWAKVPool):
        kv_last_index = window_kv_indptr[-1]
        window_kv_indices[:kv_last_index] = (
            token_to_kv_pool.translate_loc_from_full_to_swa(
                window_kv_indices[:kv_last_index]
            )
        )
    return window_kv_indptr, window_kv_indices, window_kv_lens, window_kv_start_idx
