"""Capture production Q/K/V and page mapping at selected CUDA Graph replays.

The graph-inserted Triton probe is cheap when inactive: it only saves Q/O,
sequence length and one physical token slot per token. After a matched replay,
the outer hook gathers K/V through those exact production slots and saves the
complete record on the host. Enabled only by explicit M01_* environment vars.
"""
import json
import os
import threading

import torch

_spec_path = os.environ.get("M01_DIVERGENCE_SPEC")
if _spec_path:
    with open(_spec_path) as _stream:
        _spec = json.load(_stream)
    _targets = _spec["targets"]
    _capture_layer = int(os.environ.get("M01_DIVERGENCE_CAPTURE_LAYER", "2"))
    _capture_dir = os.environ["M01_DIVERGENCE_CAPTURE_DIR"]
    os.makedirs(_capture_dir, exist_ok=True)
    _lock = threading.Lock()
    _histories = {}
    _req_logical_rows = {}
    _prefix_len = 32
    _request_prefixes = {
        int(target["row"]): target["request_prefix"]
        for target in _targets
    }
    _req_targets = {}
    _captured = set()

    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    _decode_execute = DecodeCudaGraphRunner.execute
    _backend_init = TritonAttnBackend.__init__
    _forward_decode = TritonAttnBackend.forward_decode
    _tl_decode = TritonAttnBackend._m01_tl_decode_forward

    import triton
    import triton.language as tl

    @triton.jit
    def _capture_metadata_kernel(
        Q, O, KvIndptr, KvIndices, PageTable, SeqLens, Active,
        CapturedQ, CapturedO, CapturedIds, CapturedSeq,
        q_s0: tl.constexpr, q_s1: tl.constexpr, q_s2: tl.constexpr,
        o_s0: tl.constexpr, o_s1: tl.constexpr, o_s2: tl.constexpr,
        CAP: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
        PAGE: tl.constexpr, TABLE_WIDTH: tl.constexpr,
        PAGED: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = tl.load(Active)
        if active != 0:
            row = active - 1
            q_count = HEADS * DIM
            q = tl.load(Q + row * q_s0 + (offsets // DIM) * q_s1 + offsets % DIM * q_s2,
                        mask=offsets < q_count, other=0)
            o = tl.load(O + row * o_s0 + (offsets // DIM) * o_s1 + offsets % DIM * o_s2,
                        mask=offsets < q_count, other=0)
            tl.store(CapturedQ + offsets, q, mask=offsets < q_count)
            tl.store(CapturedO + offsets, o, mask=offsets < q_count)
            if PAGED:
                seq = tl.load(SeqLens + row)
                page_id = tl.load(PageTable + row * TABLE_WIDTH + offsets // PAGE,
                                  mask=offsets < CAP, other=0)
                slot = page_id * PAGE + offsets % PAGE
            else:
                start = tl.load(KvIndptr + row)
                end = tl.load(KvIndptr + row + 1)
                seq = end - start
                slot = tl.load(KvIndices + start + offsets, mask=offsets < seq, other=0)
            tl.store(CapturedIds + offsets, slot, mask=(offsets < seq) & (offsets < CAP))
            if tl.program_id(0) == 0:
                tl.store(CapturedSeq, seq)

    def _ensure_capture_state(backend, device, dtype, page_size, kv_heads, dim):
        if hasattr(backend, "_m01_attention_capture"):
            return backend._m01_attention_capture
        cap = max(int(item["context"]) + int(item["target_offset"]) + 2 for item in _targets)
        state = {
            "active": torch.zeros((), dtype=torch.int32, device=device),
            "q": torch.empty((32, 16, dim), dtype=dtype, device=device),
            "o": torch.empty((32, 16, dim), dtype=dtype, device=device),
            "native_o": torch.empty((32, 16, dim), dtype=dtype, device=device),
            "tl_o": torch.empty((32, 16, dim), dtype=dtype, device=device),
            "ids": torch.full((cap,), -1, dtype=torch.int64, device=device),
            "seq": torch.zeros((), dtype=torch.int32, device=device),
            "cap": cap,
            "page_size": page_size,
        }
        backend._m01_attention_capture = state
        return state

    def _enqueue_capture(backend, q, o, *, indptr=None, indices=None, table=None, lens=None):
        state = backend._m01_attention_capture
        paged = table is not None
        width = int(table.shape[1]) if paged else 0
        cap = state["cap"]
        dim = int(q.shape[-1])
        heads = int(q.shape[1])
        grid = (triton.cdiv(max(cap, heads * dim), 512),)
        _capture_metadata_kernel[grid](
            q, o,
            indptr if indptr is not None else q,
            indices if indices is not None else q,
            table if table is not None else q,
            lens if lens is not None else q,
            state["active"], state["q"], state["o"], state["ids"], state["seq"],
            q.stride(0), q.stride(1), q.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            CAP=cap, HEADS=heads, DIM=dim, PAGE=state["page_size"],
            TABLE_WIDTH=width, PAGED=paged, BLOCK=512, num_warps=4,
        )

    def _new_backend(self, *args, **kwargs):
        _backend_init(self, *args, **kwargs)
        self._m01_original_decode_attention_fwd = self.decode_attention_fwd
        layer_ids = self.kv_layers.layer_ids()
        if not layer_ids:
            return
        pool = self.kv_layers.read(layer_ids[0])
        key = pool.key()
        _ensure_capture_state(self, self.device, key.dtype, self.page_size, key.shape[-2], key.shape[-1])
        self._m01_capture_output = torch.empty(
            (32, 16, key.shape[-1]), dtype=key.dtype, device=self.device
        )


    def _wrapped_forward_decode(self, q, k, v, layer, forward_batch, *args, **kwargs):
        self._m01_capture_layer = int(layer.layer_id)
        if int(layer.layer_id) == _capture_layer:
            state = self._m01_attention_capture
            original_output = self._m01_original_decode_attention_fwd

            def capture_native(*call_args, **call_kwargs):
                result = original_output(*call_args, **call_kwargs)
                query, _key, _value, out = call_args[:4]
                state["native_o"][: int(query.shape[0])].copy_(out[: int(query.shape[0])])
                return result

            self.decode_attention_fwd = torch.compiler.disable(capture_native)
        try:
            return _forward_decode(self, q, k, v, layer, forward_batch, *args, **kwargs)
        finally:
            self._m01_capture_layer = None
            if int(layer.layer_id) == _capture_layer:
                self.decode_attention_fwd = torch.compiler.disable(
                    self._m01_original_decode_attention_fwd
                )

    def _wrapped_tl(self, q, o, layer, forward_batch, *, enable_lean, sinks, score_mod, aux_tensors, k_descale, v_descale):
        state = self._m01_attention_capture
        original_o = o
        capture_o = state["tl_o"] if int(layer.layer_id) == _capture_layer else o
        if capture_o is not o:
            capture_o = capture_o[: int(q.shape[0])]
        result = _tl_decode(self, q, capture_o, layer, forward_batch, enable_lean=enable_lean,
                           sinks=sinks, score_mod=score_mod, aux_tensors=aux_tensors,
                           k_descale=k_descale, v_descale=v_descale)
        if result and int(layer.layer_id) == _capture_layer:
            self._m01_capture_output[: int(q.shape[0])].copy_(capture_o[: int(q.shape[0])])
        if result and capture_o is not original_o:
            original_o.copy_(capture_o)
        if result and int(layer.layer_id) == _capture_layer:
            state["tl_table"] = self._m01_tl_decode_page_tables[int(q.shape[0])]
            state["tl_lens"] = self._m01_tl_decode_seq_lens[int(q.shape[0])]
            _enqueue_capture(
                self, q, state["tl_o"],
                table=state["tl_table"], lens=state["tl_lens"],
            )
        return result

    TritonAttnBackend.__init__ = _new_backend
    TritonAttnBackend.forward_decode = _wrapped_forward_decode
    TritonAttnBackend._m01_tl_decode_forward = _wrapped_tl

    def _decode_graph(self, forward_batch, *args, **kwargs):
        batch_size = int(forward_batch.batch_size)
        req_rows = forward_batch.req_pool_indices[:batch_size].detach().cpu().tolist()
        input_ids = forward_batch.input_ids[:batch_size].detach().cpu().tolist()
        seq_lens = forward_batch.seq_lens[:batch_size].detach().cpu().tolist()
        graph_rows = getattr(self, "mamba_graph_runner", self).bs
        decode_rows = self.model_runner.req_to_token_pool.req_to_token.shape[0]
        # CUDA Graph buffers can contain padded rows with no live request ID; leave
        # those rows disabled until the scheduler activates their real req_pool row.
        backend = getattr(self.attn_backend, "full_attn_backend", self.attn_backend)
        state = backend._m01_attention_capture
        active_rows = set(map(int, req_rows))
        for stale in set(_histories) - active_rows:
            del _histories[stale]
            _req_targets.pop(stale, None)
        selected = []
        if not getattr(_decode_graph, "_prefix_probe_written", False):
            os.makedirs(_capture_dir, exist_ok=True)
            with open(os.path.join(_capture_dir, "first-graph-inputs.json"), "w") as stream:
                json.dump({"rows": req_rows, "tokens": input_ids,
                           "pool_history": {str(r): int(forward_batch.seq_lens[i])
                                            for i, r in enumerate(req_rows)}}, stream)
            with open(os.path.join(_capture_dir, "loaded-hook.txt"), "w") as stream:
                stream.write(__file__)
            _decode_graph._prefix_probe_written = True
        max_offset = max(int(target["target_offset"]) for target in _targets)
        for batch_row, (req_row, token) in enumerate(zip(req_rows, input_ids)):
            req_row = int(req_row)
            history = _histories.setdefault(req_row, [])
            was_at_request_end = req_row in _req_targets
            history.append(int(token))
            if not was_at_request_end:
                for candidate_row, prefix in _request_prefixes.items():
                    if len(history) >= len(prefix) and history[-len(prefix):] == prefix:
                        _req_logical_rows[req_row] = candidate_row
                        _req_targets[req_row] = next(
                            i for i, target in enumerate(_targets)
                            if int(target["row"]) == candidate_row
                        )
                        del history[:-len(prefix)]
                        break
            for target_idx, target in enumerate(_targets):
                if target_idx in _captured or _req_targets.get(req_row) != target_idx:
                    continue
                target_seq_len = int(target["context"]) + int(target["target_offset"])
                if int(seq_lens[batch_row]) == target_seq_len:
                    selected.append((target_idx, batch_row, req_row))
                    break
        if selected:
            for _, batch_row, _ in selected:
                state["active"].fill_(batch_row + 1)
            torch.cuda.synchronize(device=self.model_runner.device)
        result = _decode_execute(self, forward_batch, *args, **kwargs)
        if selected:
            torch.cuda.synchronize(device=self.model_runner.device)
            for target_idx, batch_row, req_row in selected:
                target = _targets[target_idx]
                if "tl_table" in state and "tl_lens" in state:
                    table_row = 0 if state["tl_table"].shape[0] == 1 else batch_row
                    seq = int(state["tl_lens"][table_row].item())
                    page_ids = state["tl_table"][table_row, : (seq + state["page_size"] - 1) // state["page_size"]].to(torch.int64)
                    slots = (page_ids[:, None] * state["page_size"] + torch.arange(state["page_size"], device=page_ids.device)[None, :]).reshape(-1)[:seq]
                    slots = slots.clone()
                else:
                    seq = int(state["seq"].item())
                    slots = state["ids"][:seq].clone()
                pool = backend.kv_layers.read(_capture_layer)
                k = pool.key().index_select(0, slots).detach().cpu()
                v = pool.value().index_select(0, slots).detach().cpu()
                if "tl_table" in state and "tl_lens" in state:
                    table_row = 0 if state["tl_table"].shape[0] == 1 else batch_row
                    tl_pages = state["tl_table"][table_row, : (seq + state["page_size"] - 1) // state["page_size"]]
                    tl_slots = (
                        tl_pages[:, None] * state["page_size"]
                        + torch.arange(state["page_size"], device=tl_pages.device)[None, :]
                    ).reshape(-1)[:seq]
                    record_page_table = state["tl_table"].detach().cpu()
                    record_tl_slots = tl_slots.detach().cpu()
                else:
                    record_page_table = None
                    record_tl_slots = None
                record = {
                    "q": state["q"][batch_row].detach().cpu(),
                    "o": state["o"][batch_row].detach().cpu(),
                    "native_o": state["native_o"][batch_row].detach().cpu(),
                    "tilelang_o": backend._m01_capture_output[batch_row].detach().cpu()
                    if "tl_table" in state else None,
                    "k": k,
                    "v": v,
                    "physical_token_slots": slots.detach().cpu(),
                    "seq_len": seq,
                    "target": target,
                    "logical_row": int(target["row"]),
                    "replay_offset": int(target["target_offset"]),
                    "arm": "tilelang" if "tl_table" in state else "native",
                    "mapping": {
                        "kind": "tilelang_page_table" if "tl_table" in state else "native_kv_indices",
                        "page_table": record_page_table,
                        "physical_slots": slots.detach().cpu(),
                    },
                    "logits_reference_candidates": target["candidates"],
                    "context_tokens": int(target["context"]),
                    "batch_row": batch_row,
                    "req_pool_row": req_row,
                    "attention_layer": _capture_layer,
                    "scale": float(_spec.get("scale", 0.08838834764831845)),
                    "path": "tilelang" if os.environ.get("SGLANG_TL_DECODE") == "1" else "native",
                    "graph_batch_size": batch_size,
                    "native_kv_indptr": backend.forward_metadata.kv_indptr.detach().cpu()
                    if hasattr(backend, "forward_metadata") else None,
                    "native_kv_indices": backend.forward_metadata.kv_indices.detach().cpu()
                    if hasattr(backend, "forward_metadata") else None,
                    "tilelang_page_table": record_page_table,
                    "tilelang_physical_token_slots": record_tl_slots,
                    "tilelang_seq_lens": state["tl_lens"].detach().cpu()
                    if "tl_lens" in state else None,
                }
                with _lock:
                    torch.save(record, os.path.join(_capture_dir, target["name"] + ".pt"))
                state["active"].zero_()
                _captured.add(target_idx)
        return result

    DecodeCudaGraphRunner.execute = _decode_graph
