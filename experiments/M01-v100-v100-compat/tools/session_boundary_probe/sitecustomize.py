"""Opt-in, process-local request/session boundary trace for M01 diagnosis.

Enabled only when M01_SESSION_BOUNDARY_TRACE points to a JSONL path. This
observer does not change return values or scheduling behavior.
"""
import json
import os
import threading
import time
import traceback

import torch

_path = os.environ.get("M01_SESSION_BOUNDARY_TRACE")
_state_tensor_path = os.environ.get("M01_SESSION_BOUNDARY_STATE_TENSORS")
if _path:
    _lock = threading.Lock()

    def _emit(boundary, **fields):
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "process": __import__("multiprocessing").current_process().name,
            "boundary": boundary,
            **fields,
        }
        data = (json.dumps(record, default=str, separators=(",", ":")) + "\n").encode()
        with _lock:
            fd = os.open(_path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)

    try:
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.managers.scheduler_components.request_receiver import (
            SchedulerRequestReceiver,
        )
        from sglang.srt.session.session_controller import Session, SessionController
        from sglang.srt.mem_cache.base_prefix_cache import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        _dispatch = TokenizerManager._dispatch_to_scheduler
        _async_dispatch = TokenizerManager._async_dispatch_to_scheduler
        _send_one = TokenizerManager._send_one_request
        _recv = SchedulerRequestReceiver._pull_raw_reqs
        _open = SessionController.open
        _create_req = Session.create_req
        _finish_req = Session.finish_req
        _abort_req = Session.abort_req
        _allocatable = Scheduler.get_num_allocatable_reqs
        _execute_deferred_mamba = ModelRunner._maybe_execute_deferred_mamba_cow_and_clear
        _decode_graph_execute = DecodeCudaGraphRunner.execute
        _triton_forward_decode = TritonAttnBackend.forward_decode
        _triton_tilelang_decode = TritonAttnBackend._m01_tl_decode_forward
        _triton_backend_init = TritonAttnBackend.__init__
        _checkpoint_into_tree = UnifiedRadixCache._checkpoint_into_tree
        _insert = UnifiedRadixCache.insert
        _match = UnifiedRadixCache._match_tree
        _finalize_match_result = UnifiedRadixCache._finalize_match_result

        def _row_storage(self, row):
            pool = self.req_to_token_pool
            state = self.token_to_kv_pool_allocator.state
            if state is None:
                return None, None, None
            row_idx = torch.tensor([row], dtype=torch.int64, device=pool.device)
            virtual = pool.get_mamba_indices(row_idx).to(torch.int64)
            space = self.token_to_kv_pool_allocator.state_ids(state.sub_pool)
            read_mapping = space.read_mapping()
            physical = virtual if read_mapping is None else read_mapping[virtual]
            physical_cpu = physical.detach().cpu().tolist()
            conv_layers = state.short_conv_pool.conv_state
            conv = None
            if conv_layers is not None:
                conv = conv_layers.index_select(
                    1, torch.as_tensor(physical_cpu, device=conv_layers.device)
                )
            temporal_layers = state.pool.mamba2_layer_cache(4).conv[0]
            temporal = temporal_layers.index_select(
                0, torch.as_tensor(physical_cpu, device=temporal_layers.device)
            )
            return (int(virtual.item()), int(physical.item())), conv, temporal

        def _tree_mamba_snapshot(cache):
            allocator = cache.token_to_kv_pool_allocator
            state = allocator.state
            space = allocator.state_ids(state.sub_pool)
            read_mapping = space.read_mapping()
            nodes = []
            for item in cache.tree_core._collect_all_nodes():
                cd = item.component_data[ComponentType.MAMBA]
                if cd.value is None:
                    continue
                virtual = cd.value.reshape(-1).to(torch.int64)
                physical = virtual if read_mapping is None else read_mapping[virtual]
                nodes.append({
                    "node_id": item.id,
                    "mamba_virtual_slot": int(virtual[0].item()),
                    "mamba_physical_slot": int(physical[0].item()),
                    "key_len": len(item.key.token_ids),
                })
            return nodes

        def _insert_tree(self, params):
            key_len = 0 if params.key is None else len(params.key.token_ids)
            mamba_slot = (
                None
                if params.mamba_value is None
                else int(params.mamba_value.reshape(-1)[0].item())
            )
            result = _insert(self, params)
            try:
                node_data = None
                if result.last_device_node is not None:
                    node_data = self.tree_core.node_by_id(
                        result.last_device_node
                    ).component_data[ComponentType.MAMBA]
                cache_state = self.token_to_kv_pool_allocator.state
                read_mapping = self.token_to_kv_pool_allocator.state_ids(
                    cache_state.sub_pool
                ).read_mapping()
                tree_mamba_slots = []
                for item in self.tree_core._collect_all_nodes():
                    cd = item.component_data[ComponentType.MAMBA]
                    if cd.value is None:
                        continue
                    virtual = cd.value.reshape(-1).to(torch.int64)
                    physical = virtual if read_mapping is None else read_mapping[virtual]
                    tree_mamba_slots.append({
                        "node_id": item.id,
                        "mamba_virtual_slot": int(virtual[0].item()),
                        "mamba_physical_slot": int(physical[0].item()),
                        "key_len": len(item.key.token_ids),
                    })
                _emit(
                    "tree_insert_state",
                    key_len=key_len,
                    mamba_value=mamba_slot,
                    result_node_id=result.last_device_node,
                    result_node_has_mamba=(
                        node_data is not None and node_data.value is not None
                    ),
                    result_node_mamba_value=(
                        None
                        if node_data is None or node_data.value is None
                        else int(node_data.value.reshape(-1)[0].item())
                    ),
                    tree_mamba_slots=tree_mamba_slots,
                )
            except BaseException as exc:
                _emit("tree_insert_snapshot_error", error=traceback.format_exc())
            return result

        def _match_tree(self, params):
            result = _match(self, params)
            try:
                req = params.req
                row = None if req is None else req.kv.req_pool_idx
                if row is None:
                    best_node = result.best_match_node
                    _emit("tree_match_state", req_rid=None if req is None else req.rid,
                          device_prefix_len=result.device_prefix_len,
                          best_match_node=best_node)
                    return result
                state_slots, conv, temporal = _row_storage(self, row)
                best_node = result.best_match_node
                _emit("tree_match_state", req_rid=req.rid, row=row,
                      req_state_virtual_slot=state_slots[0],
                      req_state_physical_slot=state_slots[1],
                      device_prefix_len=result.device_prefix_len,
                      full_kv_hit_length=result.full_kv_hit_length,
                      best_match_node=best_node,
                      mamba_slot_values=_tree_mamba_snapshot(self),
                      short_conv_layer4=None if conv is None else conv.detach().cpu().tolist(),
                      temporal_layer4=None if temporal is None else temporal.detach().cpu().tolist())
            except BaseException as exc:
                _emit("tree_match_snapshot_error", error=traceback.format_exc())
            return result

        def _finalize_match_state(self, params, result):
            result = _finalize_match_result(self, params, result)
            req = params.req
            if req is None or req.kv.req_pool_idx is None:
                return result
            try:
                row = req.kv.req_pool_idx
                state_slots, conv, temporal = _row_storage(self, row)
                node_value = self.tree_core.get_component_device_value(
                    result.best_match_node, ComponentType.MAMBA
                )
                if node_value is None:
                    _emit(
                        "cache_hit_state_compare",
                        rid=req.rid,
                        row=row,
                        best_match_node=result.best_match_node,
                        device_prefix_len=result.device_prefix_len,
                        state_available=False,
                    )
                    return result
                state = self.token_to_kv_pool_allocator.state
                mapping = self.token_to_kv_pool_allocator.state_id_spaces().get(
                    state.sub_pool
                )
                mapping = None if mapping is None else mapping.read_mapping()
                node_virtual = node_value.reshape(-1).to(torch.int64)
                node_physical = (
                    node_virtual
                    if mapping is None
                    else mapping[node_virtual]
                )
                node_slots = node_physical.detach().cpu().tolist()
                temporal_pool = state.pool.mamba2_layer_cache(4).conv[0]
                node_temporal = temporal_pool.index_select(
                    0, torch.as_tensor(node_slots, device=temporal_pool.device)
                )
                node_conv = state.short_conv_pool.conv_state
                if node_conv is not None:
                    node_conv = node_conv.index_select(
                        1, torch.as_tensor(node_slots, device=node_conv.device)
                    )
                torch.cuda.synchronize(device=temporal.device)
                _emit(
                    "cache_hit_state_compare",
                    rid=req.rid,
                    row=row,
                    best_match_node=result.best_match_node,
                    device_prefix_len=result.device_prefix_len,
                    full_kv_hit_length=result.full_kv_hit_length,
                    req_state_virtual_slot=state_slots[0],
                    req_state_physical_slot=state_slots[1],
                    tree_state_virtual_slot=int(node_virtual[0].item()),
                    tree_state_physical_slot=int(node_physical[0].item()),
                    same_physical_slot=state_slots[1] == int(node_physical[0].item()),
                    temporal_layer4_equal=torch.equal(temporal, node_temporal),
                    short_conv_layer4_equal=(
                        None
                        if conv is None or node_conv is None
                        else torch.equal(conv, node_conv)
                    ),
                    temporal_layer4_max_abs_delta=float(
                        (temporal - node_temporal).abs().max().item()
                    ),
                    short_conv_layer4_max_abs_delta=(
                        None
                        if conv is None or node_conv is None
                        else float((conv - node_conv).abs().max().item())
                    ),
                )
            except BaseException:
                _emit("cache_hit_state_compare_error", error=traceback.format_exc())
            return result

        def _checkpoint_tree(self, req, *, up_to, **kwargs):
            result = _checkpoint_into_tree(self, req, up_to=up_to, **kwargs)
            try:
                row = req.kv.req_pool_idx
                state_slots, conv, temporal = _row_storage(self, row)
                node_id = req.last_node
                node = self.tree_core.node_by_id(node_id)
                mamba_nodes = _tree_mamba_snapshot(self)
                _emit("checkpoint_state_snapshot", rid=req.rid, row=row,
                      req_state_virtual_slot=state_slots[0],
                      req_state_physical_slot=state_slots[1],
                      checkpoint_node=node_id,
                      checkpoint_key_len=len(node.key.token_ids),
                      short_conv_layer4=None if conv is None else conv.detach().cpu().tolist(),
                      temporal_layer4=None if temporal is None else temporal.detach().cpu().tolist(),
                      tree_mamba_slots=mamba_nodes)
            except BaseException as exc:
                _emit("checkpoint_snapshot_error", rid=req.rid, error=traceback.format_exc())
            return result

        _physical_map_out = os.environ.get("M01_PHYSICAL_MAP_OUT")
        _physical_shared_tokens = int(
            os.environ.get("M01_PHYSICAL_SHARED_TOKENS", "8192")
        )
        _physical_map_written = False
        _diag_capture_dir = os.environ.get("M01_DIVERGENCE_CAPTURE_DIR")
        _diag_target_layer = int(os.environ.get("M01_DIVERGENCE_LAYER", "22"))
        _diag_context = int(os.environ.get("M01_DIVERGENCE_CONTEXT", "16384"))
        _diag_fresh = int(os.environ.get("M01_DIVERGENCE_FRESH", "1"))
        _diag_page_size = int(os.environ.get("M01_DIVERGENCE_PAGE_SIZE", "256"))
        _diag_spec = None
        if _diag_capture_dir and os.environ.get("M01_DIVERGENCE_SPEC"):
            with open(os.environ["M01_DIVERGENCE_SPEC"]) as stream:
                _diag_spec = json.load(stream)
        _diag_arm = os.environ.get("SGLANG_TL_DECODE", "0") == "1"
        _diag_targets = [] if _diag_spec is None else _diag_spec["targets"]
        _diag_cap_tokens = max(
            [_diag_context + _diag_fresh]
            + [_diag_context + _diag_fresh + int(target["target_offset"]) for target in _diag_targets]
        )
        _diag_histories = {}
        _diag_req_rows = {}
        _diag_fresh_tokens = (
            {} if _diag_spec is None else
            {int(row): int(token) for row, token in _diag_spec["fresh_tokens"].items()}
        )
        _diag_request_fresh_tokens = (
            {} if _diag_spec is None else
            {int(row): int(token) for row, token in _diag_spec["fresh_tokens"].items()}
        )
        _diag_progress = {}
        _diag_captured = set()
        _diag_capture_output = False
        _diag_first_graph_written = False
        _diag_heads = 16
        _diag_kv_heads = 4
        _diag_dim = 128

        if _physical_map_out:
            _physical_decode_execute = DecodeCudaGraphRunner.execute

            def physical_map_execute(self, forward_batch, *args, **kwargs):
                global _physical_map_written
                backend = self.attn_backend
                if hasattr(backend, "full_attn_backend"):
                    backend = backend.full_attn_backend
                if (
                    not _physical_map_written
                    and forward_batch.forward_mode.is_decode()
                    and int(forward_batch.batch_size) == 32
                ):
                    _physical_map_written = True
                    batch_size = int(forward_batch.batch_size)
                    seq_lens = (
                        forward_batch.seq_lens[:batch_size].detach().cpu().tolist()
                    )
                    rows = (
                        forward_batch.req_pool_indices[:batch_size]
                        .detach()
                        .cpu()
                        .tolist()
                    )
                    table = backend.req_to_token_pool.req_to_token
                    width = int(min(seq_lens))
                    slots = table[
                        torch.tensor(rows, device=table.device), :width
                    ].to(torch.int64)
                    shared = min(_physical_shared_tokens, width)
                    prefix = slots[:, :shared]
                    suffix = slots[:, shared:]
                    prefix_equal = bool(
                        (prefix == prefix[0:1]).all().item()
                    )
                    suffix_flat = suffix.reshape(-1)
                    suffix_disjoint = (
                        int(torch.unique(suffix_flat).numel())
                        == int(suffix_flat.numel())
                    )
                    record = {
                        "batch_size": batch_size,
                        "seq_lens": seq_lens,
                        "req_pool_rows": rows,
                        "shared_tokens": shared,
                        "distinct_slots_all_rows": int(
                            torch.unique(slots).numel()
                        ),
                        "logical_tokens_all_rows": int(slots.numel()),
                        "shared_prefix_physically_equal": prefix_equal,
                        "shared_prefix_first_slots": prefix[0, :8].tolist(),
                        "private_suffix_pairwise_disjoint": bool(
                            suffix_disjoint
                        ),
                        "row_distinct_private_slots": [
                            int(torch.unique(suffix[i]).numel())
                            for i in range(batch_size)
                        ],
                    }
                    os.makedirs(
                        os.path.dirname(os.path.abspath(_physical_map_out))
                        or ".",
                        exist_ok=True,
                    )
                    with open(_physical_map_out, "w") as stream:
                        json.dump(record, stream, indent=2)
                return _physical_decode_execute(
                    self, forward_batch, *args, **kwargs
                )

            DecodeCudaGraphRunner.execute = physical_map_execute

        if _diag_capture_dir:
            import triton
            import triton.language as tl

            @triton.jit
            def _capture_attention_kernel(
                Q, O, K, V, KvIndptr, KvIndices, PageTable, SeqLens, Active,
                CapturedQ, CapturedO, CapturedK, CapturedV, CapturedIds,
                CapturedSeqLen,
                q_s0: tl.constexpr, q_s1: tl.constexpr, q_s2: tl.constexpr,
                o_s0: tl.constexpr, o_s1: tl.constexpr, o_s2: tl.constexpr,
                k_s0: tl.constexpr, k_s1: tl.constexpr, k_s2: tl.constexpr,
                k_s3: tl.constexpr, v_s0: tl.constexpr, v_s1: tl.constexpr,
                v_s2: tl.constexpr, v_s3: tl.constexpr,
                CAP_TOKENS: tl.constexpr, HEADS: tl.constexpr,
                KV_HEADS: tl.constexpr, DIM: tl.constexpr,
                PAGE_SIZE: tl.constexpr, TABLE_WIDTH: tl.constexpr,
                PAGE_LAYOUT: tl.constexpr, BLOCK: tl.constexpr,
            ):
                offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                active_value = tl.load(Active)
                if active_value != 0:
                    target_row = active_value - 1
                    q_count = HEADS * DIM
                    q_value = tl.load(
                        Q + target_row * q_s0 + (offsets // DIM) * q_s1 + offsets % DIM * q_s2,
                        mask=offsets < q_count,
                        other=0,
                    )
                    tl.store(
                        CapturedQ + target_row * q_count + offsets,
                        q_value,
                        mask=offsets < q_count,
                    )
                    o_value = tl.load(
                        O + target_row * o_s0 + (offsets // DIM) * o_s1 + offsets % DIM * o_s2,
                        mask=offsets < q_count,
                        other=0,
                    )
                    tl.store(
                        CapturedO + target_row * q_count + offsets,
                        o_value,
                        mask=offsets < q_count,
                    )

                    if PAGE_LAYOUT:
                        seq_len = tl.load(SeqLens + target_row)
                        token_pos = offsets // (KV_HEADS * DIM)
                        physical_page = tl.load(
                            PageTable + target_row * TABLE_WIDTH + token_pos // PAGE_SIZE,
                            mask=token_pos < CAP_TOKENS,
                            other=0,
                        )
                        token_id = physical_page * PAGE_SIZE + token_pos % PAGE_SIZE
                        cache_offset = (
                            physical_page * k_s0
                            + (token_pos % PAGE_SIZE) * k_s1
                            + (offsets // DIM % KV_HEADS) * k_s2
                            + offsets % DIM * k_s3
                        )
                        value_offset = (
                            physical_page * v_s0
                            + (token_pos % PAGE_SIZE) * v_s1
                            + (offsets // DIM % KV_HEADS) * v_s2
                            + offsets % DIM * v_s3
                        )
                    else:
                        start = tl.load(KvIndptr + target_row)
                        end = tl.load(KvIndptr + target_row + 1)
                        seq_len = end - start
                        token_pos = offsets // (KV_HEADS * DIM)
                        token_id = tl.load(
                            KvIndices + start + token_pos,
                            mask=token_pos < seq_len,
                            other=0,
                        )
                        cache_offset = (
                            token_id * k_s0
                            + (offsets // DIM % KV_HEADS) * k_s1
                            + offsets % DIM * k_s2
                        )
                        value_offset = (
                            token_id * v_s0
                            + (offsets // DIM % KV_HEADS) * v_s1
                            + offsets % DIM * v_s2
                        )

                    kv_count = CAP_TOKENS * KV_HEADS * DIM
                    live = offsets < kv_count
                    key_value = tl.load(
                        K + cache_offset,
                        mask=live & (token_pos < seq_len),
                        other=0,
                    )
                    val_value = tl.load(
                        V + value_offset,
                        mask=live & (token_pos < seq_len),
                        other=0,
                    )
                    tl.store(CapturedK + offsets, key_value, mask=live)
                    tl.store(CapturedV + offsets, val_value, mask=live)
                    id_mask = (offsets < CAP_TOKENS) & (offsets < seq_len)
                    tl.store(CapturedIds + offsets, token_id, mask=id_mask)
                    if tl.program_id(0) == 0:
                        tl.store(CapturedSeqLen, seq_len)

            def _ensure_diag_buffers(backend, device, dtype):
                if getattr(backend, "_m01_divergence_buffers", None) is not None:
                    return
                cap = _diag_cap_tokens
                backend._m01_divergence_buffers = {
                    "active": torch.zeros((), dtype=torch.int32, device=device),
                    "q": torch.empty((32, _diag_heads, _diag_dim), dtype=dtype, device=device),
                    "o": torch.empty((32, _diag_heads, _diag_dim), dtype=dtype, device=device),
                    "tl_o": torch.empty((32, _diag_heads, _diag_dim), dtype=dtype, device=device),
                    "k": torch.empty((cap, _diag_kv_heads, _diag_dim), dtype=dtype, device=device),
                    "v": torch.empty((cap, _diag_kv_heads, _diag_dim), dtype=dtype, device=device),
                    "ids": torch.full((cap,), -1, dtype=torch.int64, device=device),
                    "seq_len": torch.zeros((), dtype=torch.int32, device=device),
                }

            def _capture_attention(backend, q, k, v, o, *, kv_indptr=None,
                                   kv_indices=None, page_table=None, seq_lens=None,
                                   page_layout=False):
                if not _diag_capture_dir or getattr(backend, "_m01_capture_layer", -1) != _diag_target_layer:
                    return
                if page_layout and not _diag_arm:
                    return
                if not page_layout and _diag_arm:
                    return
                if not page_layout:
                    buffers = backend._m01_divergence_buffers
                    rows = int(q.shape[0])
                    buffers["q"][:rows].copy_(q)
                    buffers["o"][:rows].copy_(o)
                buffers = backend._m01_divergence_buffers
                if page_layout:
                    table_width = page_table.shape[1]
                    k_strides = k.stride()[:4]
                    v_strides = v.stride()[:4]
                else:
                    table_width = 0
                    k_strides = (*k.stride(), 0)
                    v_strides = (*v.stride(), 0)
                _capture_attention_kernel[(triton.cdiv(max(_diag_cap_tokens * _diag_kv_heads * _diag_dim, 32 * _diag_heads * _diag_dim), 512),)](
                    q, o, k, v,
                    kv_indptr if kv_indptr is not None else q,
                    kv_indices if kv_indices is not None else q,
                    page_table if page_table is not None else q,
                    seq_lens if seq_lens is not None else q,
                    buffers["active"], buffers["q"], buffers["o"],
                    buffers["k"], buffers["v"], buffers["ids"], buffers["seq_len"],
                    q.stride(0), q.stride(1), q.stride(2),
                    o.stride(0), o.stride(1), o.stride(2),
                    *k_strides, *v_strides,
                    _diag_cap_tokens, _diag_heads, _diag_kv_heads, _diag_dim,
                    _diag_page_size, table_width, page_layout, 512,
                )

            def triton_backend_init(self, *args, **kwargs):
                _triton_backend_init(self, *args, **kwargs)
                _ensure_diag_buffers(self, self.device, torch.float16)

            def triton_forward_decode(self, q, k, v, layer, forward_batch, *args, **kwargs):
                result = _triton_forward_decode(self, q, k, v, layer, forward_batch, *args, **kwargs)
                if _diag_capture_dir and layer.layer_id == _diag_target_layer and not _diag_arm:
                    buffers = self._m01_divergence_buffers
                    rows = int(q.shape[0])
                    buffers["q"][:rows].copy_(q.reshape(rows, _diag_heads, _diag_dim))
                    buffers["o"][:rows].copy_(result.reshape(rows, _diag_heads, _diag_dim))
                return result

            def triton_tilelang_decode(self, q, o, layer, forward_batch, *, enable_lean,
                                       sinks, score_mod, aux_tensors, k_descale, v_descale):
                _ensure_diag_buffers(self, self.device, torch.float16)
                result = _triton_tilelang_decode(
                    self, q, o, layer, forward_batch,
                    enable_lean=enable_lean, sinks=sinks, score_mod=score_mod,
                    aux_tensors=aux_tensors, k_descale=k_descale, v_descale=v_descale,
                )
                if result and layer.layer_id == _diag_target_layer:
                    rows = int(q.shape[0])
                    self._m01_divergence_buffers["tl_o"][:rows].copy_(o[:rows])
                    self._m01_capture_layer = layer.layer_id
                    page_table = self._m01_tl_decode_page_tables[rows]
                    seq_lens = self._m01_tl_decode_seq_lens[rows]
                    pool = self.kv_layers.read(layer.layer_id)
                    _capture_attention(
                        self, q, pool.key().view(-1, self.page_size, _diag_kv_heads, _diag_dim),
                        pool.value().view(-1, self.page_size, _diag_kv_heads, _diag_dim),
                        o, page_table=page_table, seq_lens=seq_lens, page_layout=True,
                    )
                else:
                    self._m01_capture_layer = -1
                return result

            def decode_attention_with_capture(self, original, *args, **kwargs):
                if getattr(self, "_m01_capture_layer", -1) == _diag_target_layer:
                    q, k, v, o, kv_indptr, kv_indices = args[:6]
                    result = original(*args, **kwargs)
                    _capture_attention(
                        self, q, k, v, o,
                        kv_indptr=kv_indptr, kv_indices=kv_indices,
                    )
                    return result
                return original(*args, **kwargs)

            TritonAttnBackend.__init__ = triton_backend_init
            TritonAttnBackend.forward_decode = triton_forward_decode
            TritonAttnBackend._m01_tl_decode_forward = triton_tilelang_decode

            def decode_graph_execute(self, forward_batch, *args, **kwargs):
                global _diag_capture_output, _diag_first_graph_written
                diag = bool(
                    _diag_capture_dir
                    and _diag_targets
                    and forward_batch.forward_mode.is_decode()
                    and forward_batch.batch_size == 32
                )
                backend = self.attn_backend
                if hasattr(backend, "full_attn_backend"):
                    backend = backend.full_attn_backend
                selected = []
                if diag:
                    batch_size = int(forward_batch.batch_size)
                    req_rows = forward_batch.req_pool_indices[:batch_size].detach().cpu().tolist()
                    input_ids = forward_batch.input_ids[:batch_size].detach().cpu().tolist()
                    seq_lens = forward_batch.seq_lens[:batch_size].detach().cpu().tolist()
                    if not _diag_first_graph_written:
                        os.makedirs(_diag_capture_dir, exist_ok=True)
                        with open(
                            os.path.join(_diag_capture_dir, "first-decode-forward.json"),
                            "w",
                        ) as stream:
                            json.dump(
                                {
                                    "batch_size": batch_size,
                                    "rows": [
                                        {
                                            "batch_row": index,
                                            "req_pool_row": int(req_rows[index]),
                                            "input_id": int(input_ids[index]),
                                            "seq_len": int(seq_lens[index]),
                                        }
                                        for index in range(batch_size)
                                    ],
                                    "target_contexts": {
                                        str(target["row"]): int(target["context"])
                                        for target in _diag_targets
                                    },
                                    "target_first_ids": {
                                        str(target["row"]): int(target["reference_ids"][0])
                                        for target in _diag_targets
                                    },
                                },
                                stream,
                                indent=2,
                            )
                        _diag_first_graph_written = True
                    row_kv_slots = backend.req_to_token_pool.req_to_token[
                        forward_batch.req_pool_indices[:batch_size].long(), : max(seq_lens)
                    ].detach()
                    valid_req_rows = backend.req_to_token_pool.req_to_token.shape[0]
                    for batch_row, (req_row, token) in enumerate(zip(req_rows, input_ids)):
                        req_row = int(req_row)
                        token = int(token)
                        if not 0 <= req_row < valid_req_rows:
                            continue
                        history = _diag_histories.setdefault(req_row, [])
                        history.append(token)
                        seq_len = int(seq_lens[batch_row])
                        target = next(
                            (
                                candidate
                                for candidate in _diag_targets
                                if seq_len == int(candidate["context"]) + 1
                                and token == int(candidate["reference_ids"][0])
                            ),
                            None,
                        )
                        if target is not None:
                            _diag_req_rows[req_row] = target
                            _diag_progress[req_row] = 0
                        else:
                            target = _diag_req_rows.get(req_row)
                        if target is None:
                            continue
                        progress = _diag_progress.get(req_row, 0)
                        if seq_len == int(target["context"]):
                            continue
                        if (
                            progress >= len(target["reference_ids"])
                            or token != int(target["reference_ids"][progress])
                        ):
                            _diag_req_rows.pop(req_row, None)
                            _diag_progress.pop(req_row, None)
                            continue
                        progress += 1
                        _diag_progress[req_row] = progress
                        target_index = _diag_targets.index(target)
                        offset = int(target["target_offset"])
                        target_seq_len = int(target["context"]) + offset
                        if (
                            target_index not in _diag_captured
                            and progress == offset
                            and seq_len == target_seq_len
                            and not selected
                        ):
                            selected.append((target_index, target, batch_row, req_row))
                    if selected:
                        capture_state = backend._m01_divergence_buffers
                        capture_state["active"].fill_(selected[0][2] + 1)
                        torch.cuda.synchronize(device=backend.device)
                    else:
                        backend._m01_divergence_buffers["active"].zero_()
                    _diag_debug = {
                        "selected": [
                            {"index": item[0], "target": item[1]["name"],
                             "logical_row": int(item[1]["row"]),
                             "offset": int(item[1]["target_offset"]),
                             "batch_row": item[2], "req_pool_row": item[3],
                             "history_tail": _diag_histories[item[3]][-int(item[1]["target_offset"]):]}
                            for item in selected
                        ],
                        "target_rows": {
                            str(_diag_req_rows[row]["row"]): {
                                "req_pool_row": row,
                                "batch_row": req_rows.index(row),
                                "token": input_ids[req_rows.index(row)],
                                "history_len": len(_diag_histories[row]),
                                "seq_len": int(seq_lens[req_rows.index(row)]),
                            }
                            for row in req_rows if row in _diag_req_rows
                        },
                    }
                    if selected:
                        with open(os.path.join(_diag_capture_dir, "graph-inputs.jsonl"), "a") as stream:
                            stream.write(json.dumps(_diag_debug, separators=(",", ":")) + "\\n")
                    elif _diag_req_rows:
                        _target_history = {
                            str(_diag_req_rows[row]["row"]): {
                                "req_pool_row": row,
                                "batch_row": req_rows.index(row),
                                "input_id": input_ids[req_rows.index(row)],
                                "history_len": len(_diag_histories[row]),
                                "history_tail": _diag_histories[row][-4:],
                                "expected_tail": _diag_req_rows[row]["reference_ids"][max(0, len(_diag_histories[row]) - 4):len(_diag_histories[row])],
                                "offset": int(_diag_req_rows[row]["target_offset"]),
                            }
                            for row in req_rows if row in _diag_req_rows
                        }
                        with open(os.path.join(_diag_capture_dir, "target-histories.jsonl"), "a") as stream:
                            stream.write(json.dumps(_target_history, separators=(",", ":")) + "\\n")
                result = _decode_graph_execute(self, forward_batch, *args, **kwargs)
                if selected:
                    torch.cuda.synchronize(device=backend.device)
                    os.makedirs(_diag_capture_dir, exist_ok=True)
                    capture_state = backend._m01_divergence_buffers
                    target_index, target, batch_row, req_row = selected[0]
                    if _diag_arm:
                        table = backend._m01_tl_decode_page_tables[32]
                        lengths = backend._m01_tl_decode_seq_lens[32]
                        table_row = 0 if table.shape[0] == 1 else batch_row
                        seq_len = int(lengths[table_row].item())
                        num_pages = (seq_len + _diag_page_size - 1) // _diag_page_size
                        page_ids = table[table_row, :num_pages].to(torch.int64)
                        page_table = page_ids.detach().cpu().tolist()
                        slots = (
                            page_ids[:, None] * _diag_page_size
                            + torch.arange(_diag_page_size, device=page_ids.device)[None, :]
                        ).reshape(-1)[:seq_len]
                        mapping = {"kind": "page_table", "page_ids": page_table,
                                   "page_table_row": table_row}
                    else:
                        seq_len = int(target["context"]) + int(target["target_offset"])
                        slots = row_kv_slots[batch_row, :seq_len].to(torch.int64)
                        mapping = {
                            "kind": "req_to_token_pool",
                            "req_pool_row": req_row,
                            "physical_slots_source": "production_request_to_token_mapping",
                        }
                        capture_state["seq_len"].fill_(seq_len)
                    physical_slots = slots.detach().cpu()
                    mapping.update({
                        "first_slots": physical_slots[:8].tolist(),
                        "first_kv_pool_values": backend.kv_layers.read(_diag_target_layer).key().index_select(0, slots[:8]).float().cpu().tolist(),
                    })
                    pool = backend.kv_layers.read(_diag_target_layer)
                    keys = pool.key().index_select(0, slots).detach().cpu()
                    values = pool.value().index_select(0, slots).detach().cpu()
                    record = {
                        "q": capture_state["q"][batch_row].detach().cpu(),
                        "o": (
                            capture_state["tl_o"][batch_row].detach().cpu()
                            if _diag_arm
                            else capture_state["o"][batch_row].detach().cpu()
                        ),
                        "k": keys,
                        "v": values,
                        "physical_token_slots": physical_slots,
                        "mapping": mapping,
                        "seq_len": seq_len,
                        "target": target,
                        "logical_row": int(target["row"]),
                        "batch_row": batch_row,
                        "req_pool_row": req_row,
                        "replay_offset": int(target["target_offset"]),
                        "layer": _diag_target_layer,
                        "scale": float(_diag_spec.get("scale", _diag_dim**-0.5)),
                        "arm": "tl" if _diag_arm else "native",
                        "graph_batch_size": int(forward_batch.batch_size),
                        "forward_mode": str(forward_batch.forward_mode),
                    }
                    torch.save(record, os.path.join(_diag_capture_dir, target["name"] + ".pt"))
                    capture_state["active"].zero_()
                    _diag_captured.add(target_index)
                    if len(_diag_captured) == len(_diag_targets):
                        _diag_capture_output = True
                    _emit("attention_capture", replay_offset=record["replay_offset"],
                          layer=_diag_target_layer, logical_row=record["logical_row"],
                          batch_row=batch_row, seq_len=seq_len,
                          q_shape=list(record["q"].shape), kv_shape=list(record["k"].shape))
                return result

            DecodeCudaGraphRunner.execute = decode_graph_execute

        def execute_deferred_mamba(self, forward_batch):
            source = forward_batch.mamba_cow_src_indices
            destination = forward_batch.mamba_cow_dst_indices
            source_cpu = None if source is None else source.detach().cpu().tolist()
            destination_cpu = (
                None if destination is None else destination.detach().cpu().tolist()
            )
            result = _execute_deferred_mamba(self, forward_batch)
            if not source_cpu or not destination_cpu:
                return result
            try:
                allocator = self.token_to_kv_pool_allocator
                state = allocator.state
                state_ids = self.runner_ids.state_ids(
                    self.req_to_token_pool.state_sub_pool
                )
                source_physical = state_ids.ids(
                    torch.as_tensor(source_cpu, dtype=torch.int64, device=source.device)
                )
                destination_physical = state_ids.ids(
                    torch.as_tensor(
                        destination_cpu, dtype=torch.int64, device=destination.device
                    )
                )
                torch.cuda.synchronize(device=source.device)
                temporal = state.pool.mamba_cache.temporal
                source_temporal = temporal.index_select(1, source_physical.to(torch.int64))
                destination_temporal = temporal.index_select(
                    1, destination_physical.to(torch.int64)
                )
                state_tensors = {
                    "source_temporal": source_temporal.detach().cpu().clone(),
                    "destination_temporal": destination_temporal.detach().cpu().clone(),
                    "source_conv": {},
                    "destination_conv": {},
                }
                temporal_delta = (source_temporal - destination_temporal).abs()
                temporal_max_abs_delta = (
                    float(temporal_delta.max().item())
                    if temporal_delta.numel()
                    else None
                )
                temporal_equal = (
                    torch.equal(source_temporal, destination_temporal)
                    if temporal_delta.numel()
                    else None
                )
                conv_deltas = []
                for layer, conv in enumerate(state.pool.mamba_cache.conv):
                    source_conv = conv.index_select(1, source_physical.to(torch.int64))
                    destination_conv = conv.index_select(
                        1, destination_physical.to(torch.int64)
                    )
                    state_tensors["source_conv"][layer] = (
                        source_conv.detach().cpu().clone()
                    )
                    state_tensors["destination_conv"][layer] = (
                        destination_conv.detach().cpu().clone()
                    )
                    conv_delta = (source_conv - destination_conv).abs()
                    conv_deltas.append({
                        "state_tensor": layer,
                        "equal": torch.equal(source_conv, destination_conv),
                        "max_abs_delta": (
                            float(conv_delta.max().item()) if conv_delta.numel() else None
                        ),
                    })
                short_conv = state.short_conv_pool.conv_state
                short_conv_result = None
                if short_conv is not None:
                    source_short = short_conv.index_select(
                        1, source_physical.to(torch.int64)
                    )
                    destination_short = short_conv.index_select(
                        1, destination_physical.to(torch.int64)
                    )
                    short_delta = (source_short - destination_short).abs()
                    state_tensors["source_short_conv"] = (
                        source_short.detach().cpu().clone()
                    )
                    state_tensors["destination_short_conv"] = (
                        destination_short.detach().cpu().clone()
                    )
                    short_conv_result = {
                        "equal": torch.equal(source_short, destination_short),
                        "max_abs_delta": (
                            float(short_delta.max().item()) if short_delta.numel() else None
                        ),
                    }
                state_tensor_file = None
                if _state_tensor_path:
                    directory = os.path.dirname(_state_tensor_path)
                    if directory:
                        os.makedirs(directory, exist_ok=True)
                    torch.save(state_tensors, _state_tensor_path)
                    state_tensor_file = _state_tensor_path
                _emit(
                    "deferred_mamba_cow_content",
                    source_virtual_slots=source_cpu,
                    destination_virtual_slots=destination_cpu,
                    source_physical_slots=source_physical.detach().cpu().tolist(),
                    destination_physical_slots=destination_physical.detach().cpu().tolist(),
                    temporal_equal=temporal_equal,
                    temporal_max_abs_delta=temporal_max_abs_delta,
                    conv_states=conv_deltas,
                    short_conv=short_conv_result,
                    state_tensor_file=state_tensor_file,
                )
            except BaseException:
                _emit("deferred_mamba_cow_content_error", error=traceback.format_exc())
            return result

        def _describe(obj):
            kind = type(obj).__name__
            params = getattr(obj, "session_params", None)
            return {
                "kind": kind,
                "rid": getattr(obj, "rid", None),
                "session_id": getattr(obj, "session_id", None)
                or getattr(params, "id", None),
                "input_tokens": len(getattr(obj, "input_ids", ()) or ()),
            }

        def dispatch(self, obj):
            result = _dispatch(self, obj)
            if type(obj).__name__ in ("TokenizedGenerateReqInput", "BatchTokenizedGenerateReqInput"):
                _emit("tokenizer_dispatch_return", **_describe(obj))
            return result

        async def send_one(self, obj):
            try:
                result = await _send_one(self, obj)
            except BaseException as exc:
                _emit("tokenizer_send_one_error", **_describe(obj), error=repr(exc))
                raise
            state = self.rid_to_state.get(getattr(obj, "rid", None))
            _emit("tokenizer_send_one_complete", **_describe(obj),
                  state_type=type(state).__name__ if state is not None else None,
                  state_fields=list(vars(state)) if state is not None else [])
            return result

        async def async_dispatch(self, obj):
            result = await _async_dispatch(self, obj)
            _emit("tokenizer_async_dispatch_return", **_describe(obj))
            return result

        def pull(self):
            result = _recv(self)
            if result:
                _emit("scheduler_pull", count=len(result),
                      requests=[_describe(item) for item in result])
            return result

        def open_session(self, req):
            result = _open(self, req)
            _emit("scheduler_session_open", session_id=getattr(req, "session_id", None),
                  success=getattr(result, "success", None))
            return result

        def create_req(self, req, *args, **kwargs):
            params = req.session_params
            before = self._inflight
            try:
                result = _create_req(self, req, *args, **kwargs)
            except BaseException as exc:
                _emit("scheduler_session_create_error", session_id=params.id,
                      rid=req.rid, inflight_before=before, error=repr(exc))
                raise
            _emit("scheduler_session_create", session_id=params.id, rid=req.rid,
                  inflight_before=before, inflight_after=self._inflight,
                  turns=len(self.turns), aborted=result.finished(),
                  input_tokens=len(result.origin_input_ids))
            return result

        def finish_req(self, req):
            _finish_req(self, req)
            _emit("scheduler_session_finish", session_id=getattr(self, "session_id", None),
                  rid=req.rid, inflight_after=self._inflight, turns=len(self.turns))

        def abort_req(self):
            _abort_req(self)
            _emit("scheduler_session_abort", inflight_after=self._inflight,
                  turns=len(self.turns))

        _last_sched_snapshot = [None]

        def allocatable(self, running_bs, *args, **kwargs):
            result = _allocatable(self, running_bs, *args, **kwargs)
            pool = self.req_to_token_pool
            sessions = getattr(self.session_controller, "sessions", {})
            turn_reqs = [req for session in sessions.values() for req in session.turns.values()]
            snapshot = {
                "allocatable": result,
                "req_rows_available": pool.available_size(),
                "waiting": len(self.waiting_queue),
                "running": len(self.running_batch.reqs),
                "session_count": len(sessions),
                "session_turn_count": len(turn_reqs),
                "session_turns_holding_kv": sum(req.kv.holds_kv for req in turn_reqs),
            }
            if snapshot != _last_sched_snapshot[0]:
                _emit("scheduler_capacity_snapshot", **snapshot)
                _last_sched_snapshot[0] = snapshot
            return result

        UnifiedRadixCache.insert = _insert_tree
        UnifiedRadixCache._match_tree = _match_tree
        UnifiedRadixCache._finalize_match_result = _finalize_match_state
        UnifiedRadixCache._checkpoint_into_tree = _checkpoint_tree
        TokenizerManager._dispatch_to_scheduler = dispatch
        TokenizerManager._async_dispatch_to_scheduler = async_dispatch
        TokenizerManager._send_one_request = send_one
        SchedulerRequestReceiver._pull_raw_reqs = pull
        Scheduler.get_num_allocatable_reqs = allocatable
        ModelRunner._maybe_execute_deferred_mamba_cow_and_clear = execute_deferred_mamba
        SessionController.open = open_session
        Session.create_req = create_req
        Session.finish_req = finish_req
        Session.abort_req = abort_req
        _emit("observer_installed")
    except Exception as exc:
        _emit("observer_install_error", error=repr(exc))
