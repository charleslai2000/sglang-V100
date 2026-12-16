"""Opt-in capture of hidden states and logits consumed by Extend logprobs."""
from __future__ import annotations

import json
import os
import threading
import types
from pathlib import Path

_installed = False
_lock = threading.Lock()
_call_id = 0


def install_logprob_diagnostic(output_path: str | None = None) -> None:
    global _installed
    if _installed:
        return
    output_path = output_path or os.environ.get("E067_CAPTURE_LOGPROB_TENSORS_FILE")
    if not output_path:
        return

    import torch
    from sglang.srt.layers.logprob_processor import InputLogprobProcessor

    original_forward = InputLogprobProcessor.forward

    def capture_forward(
        self,
        pruned_states,
        sample_indices,
        input_logprob_indices,
        token_to_seq_idx,
        lm_head,
        get_logits_fn,
        logits_metadata,
        skip_chunking_for_dp_attn=False,
    ):
        global _call_id
        mode = logits_metadata.forward_mode
        if (
            input_logprob_indices is None
            or not mode.is_extend()
            or logits_metadata.extend_input_logprob_token_ids_gpu is None
        ):
            return original_forward(
                self,
                pruned_states,
                sample_indices,
                input_logprob_indices,
                token_to_seq_idx,
                lm_head,
                get_logits_fn,
                logits_metadata,
                skip_chunking_for_dp_attn=skip_chunking_for_dp_attn,
            )

        indices = [int(x) for x in input_logprob_indices.detach().cpu().tolist()]
        targets = [
            int(x)
            for x in logits_metadata.extend_input_logprob_token_ids_gpu.detach()
            .cpu()
            .tolist()
        ]
        if len(indices) != len(targets):
            raise RuntimeError("logprob diagnostic target/index count mismatch")
        positions_in_seq = []
        seen = {}
        for seq_index in token_to_seq_idx:
            position = seen.get(seq_index, 0)
            positions_in_seq.append(position)
            seen[seq_index] = position + 1
        captured_logits = {}
        base_ptr = pruned_states.data_ptr()
        stride_bytes = pruned_states.stride(0) * pruned_states.element_size()

        def tap_get_logits(states, head, metadata, **kwargs):
            logits = get_logits_fn(states, head, metadata, **kwargs)
            offset = (states.data_ptr() - base_ptr) // stride_bytes
            stop = offset + states.shape[0]
            matches = [
                (slot, index)
                for slot, index in enumerate(indices)
                if offset <= index < stop
            ]
            if matches:
                local = torch.tensor(
                    [index - offset for _, index in matches],
                    dtype=torch.long,
                    device=logits.device,
                )
                rows = logits.index_select(0, local).detach().float().cpu().clone()
                for (slot, _), row in zip(matches, rows):
                    captured_logits[slot] = row
            return logits

        hidden = pruned_states.index_select(
            0,
            torch.as_tensor(indices, dtype=torch.long, device=pruned_states.device),
        ).detach().cpu().clone()
        result = original_forward(
            self,
            pruned_states,
            sample_indices,
            input_logprob_indices,
            token_to_seq_idx,
            lm_head,
            tap_get_logits,
            logits_metadata,
            skip_chunking_for_dp_attn=skip_chunking_for_dp_attn,
        )
        if result[0].input_copy_done is not None:
            result[0].input_copy_done.synchronize()
        if len(captured_logits) != len(indices):
            raise RuntimeError(
                f"logprob diagnostic captured {len(captured_logits)}/{len(indices)} logits rows"
            )
        logits_tensor = torch.stack([captured_logits[i] for i in range(len(indices))])
        target_tensor = torch.tensor(targets, dtype=torch.long)
        row_ids = [int(token_to_seq_idx[index]) for index in indices]
        row_positions = [positions_in_seq[index] for index in indices]
        target_logits = logits_tensor.gather(1, target_tensor[:, None]).squeeze(1)
        logsumexp = torch.logsumexp(logits_tensor, dim=1)
        fp32_logprobs = target_logits - logsumexp
        index_to_row = []
        cursor = 0
        for length in logits_metadata.extend_seq_lens_cpu or []:
            index_to_row.append((cursor, cursor + int(length)))
            cursor += int(length)
        records = []
        for i, (token_index, row, position, target) in enumerate(
            zip(indices, row_ids, row_positions, targets)
        ):
            records.append({
                "token_index": token_index,
                "sequence_index": row,
                "position_in_sequence": position,
                "target_token_id": target,
                "target_logit_fp32": float(target_logits[i].item()),
                "logsumexp_fp32": float(logsumexp[i].item()),
                "fp32_logprob": float(fp32_logprobs[i].item()),
                "native_logprob": float(result[0].token_logprobs[i].item()),
                "logits_tensor_row": i,
            })
        with _lock:
            _call_id += 1
            call_id = _call_id
            tensor_path = f"{output_path}.{call_id:04d}.pt"
            Path(tensor_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"hidden_states": hidden, "logits": logits_tensor}, tensor_path)
            metadata = {
                "call_id": call_id,
                "forward_mode": str(mode),
                "extend_seq_lens": logits_metadata.extend_seq_lens_cpu,
                "extend_logprob_start_lens": logits_metadata.extend_logprob_start_lens_cpu,
                "indices": indices,
                "rows": records,
                "tensor_file": tensor_path,
            }
            with open(output_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(metadata, separators=(",", ":")) + "\n")
        return result

    InputLogprobProcessor.forward = capture_forward
    _installed = True


def install_layer_diagnostic(runner) -> None:
    """Capture per-layer Extend activations for opt-in fixed-history probes."""
    output_path = os.environ.get("E067_CAPTURE_LAYER_TENSORS_FILE")
    if not output_path or getattr(runner, "_e067_layer_diagnostic_installed", False):
        return

    import torch

    original_forward = runner.forward
    context = {
        "active": False,
        "layers": {},
        "components": {},
        "component_inputs": {},
        "conv_prefill": None,
        "metadata": None,
        "layer_count": 0,
    }
    handles = []

    def make_hook(index):
        def hook(_module, _inputs, output):
            if not context["active"]:
                return
            value = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(value, torch.Tensor):
                context["layers"][index] = value.detach().to("cpu").clone()
        return hook

    def make_component_hook(name):
        def hook(_module, _inputs, output):
            if not context["active"]:
                return
            value = output
            while isinstance(value, (tuple, list)):
                value = next((x for x in value if isinstance(x, torch.Tensor)), None)
                if value is None:
                    return
            if isinstance(value, torch.Tensor):
                context["components"][name] = value.detach().to("cpu").clone()
        return hook

    def make_component_pre_hook(name):
        def hook(_module, inputs):
            if not context["active"] or not inputs:
                return
            value = inputs[0]
            if isinstance(value, torch.Tensor):
                context["component_inputs"][name] = value.detach().to("cpu").clone()
        return hook

    def ensure_hooks():
        if handles:
            return
        model = getattr(runner.model, "model", None)
        layers = getattr(model, "layers", None)
        if layers is None:
            raise RuntimeError("LFM model layer list unavailable for layer diagnostic")
        for index, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_hook(index)))
        context["layer_count"] = len(layers)
        for name, module in runner.model.named_modules():
            if name in (
                "model.layers.0.conv.in_proj",
                "model.layers.0.conv.out_proj",
                "model.layers.0.conv",
                "model.layers.0.feed_forward",
                "model.layers.0",
            ):
                handles.append(module.register_forward_hook(make_component_hook(name)))
            if name in (
                "model.layers.0.conv.in_proj",
                "model.layers.0.conv.out_proj",
            ):
                handles.append(module.register_forward_pre_hook(make_component_pre_hook(name)))
        conv = dict(runner.model.named_modules()).get("model.layers.0.conv")
        if conv is not None and not getattr(conv, "_e067_prefill_state_capture", False):
            original_conv_prefill = conv._conv_prefill

            def capture_conv_prefill(self, proj, conv_state, mamba_indices,
                                     query_start_loc, *args, **kwargs):
                if context["active"]:
                    indices = mamba_indices.detach().to("cpu").clone()
                    slots = mamba_indices.to(device=conv_state.device, dtype=torch.long)
                    context["conv_prefill"] = {
                        "proj": proj.detach().to("cpu").clone(),
                        "mamba_indices": indices,
                        "initial_state": conv_state.index_select(0, slots).detach().to("cpu").clone(),
                        "query_start_loc": query_start_loc.detach().to("cpu").clone(),
                    }
                    output = original_conv_prefill(
                        proj, conv_state, mamba_indices, query_start_loc, *args, **kwargs
                    )
                    context["conv_prefill"]["output"] = output.detach().to("cpu").clone()
                    context["conv_prefill"]["final_state"] = (
                        conv_state.index_select(0, slots).detach().to("cpu").clone()
                    )
                    return output
                return original_conv_prefill(
                    proj, conv_state, mamba_indices, query_start_loc, *args, **kwargs
                )

            conv._conv_prefill = types.MethodType(capture_conv_prefill, conv)
            conv._e067_prefill_state_capture = True

    def forward_with_layer_trace(self, forward_batch, *args, **kwargs):
        ensure_hooks()
        mode = getattr(forward_batch, "forward_mode", None)
        lengths = None
        if mode is not None and mode.is_extend():
            raw = getattr(forward_batch, "extend_seq_lens", None)
            if raw is not None:
                lengths = [int(x) for x in raw.detach().cpu().tolist()]
        # The batch probe has a unique reviewed shape. Single-row oracles have
        # one 2- or 3-token transaction span. Ordinary prompt extends are longer.
        selected_prefill = (
            os.environ.get("E067_LAYER_TRACE_PREFILL") == "1"
            and mode is not None
            and mode.is_extend()
            and lengths is not None
            and len(lengths) > 0
            and min(lengths) >= 8
            and sum(lengths) <= 256
        )
        selected = selected_prefill or (
            lengths is not None
            and len(lengths) == 8
            and sum(lengths) == 20
            and all(length in (2, 3) for length in lengths)
        ) or (
            os.environ.get("E067_LAYER_TRACE_SINGLETON") == "1"
            and lengths is not None
            and len(lengths) == 1
            and lengths[0] in (2, 3)
        )
        if not selected:
            return original_forward(forward_batch, *args, **kwargs)

        input_ids = getattr(forward_batch, "input_ids", None)
        positions = getattr(forward_batch, "positions", None)
        context["layers"] = {}
        context["components"] = {}
        context["component_inputs"] = {}
        context["conv_prefill"] = None
        context["metadata"] = {
            "forward_mode": str(mode),
            "extend_seq_lens": lengths,
            "input_ids": input_ids.detach().cpu().tolist() if input_ids is not None else None,
            "positions": positions.detach().cpu().tolist() if positions is not None else None,
            "extend_start_loc": (
                getattr(forward_batch, "extend_start_loc", None).detach().cpu().tolist()
                if getattr(forward_batch, "extend_start_loc", None) is not None else None
            ),
            "req_pool_indices": (
                getattr(forward_batch, "req_pool_indices", None).detach().cpu().tolist()
                if getattr(forward_batch, "req_pool_indices", None) is not None else None
            ),
        }
        context["active"] = True
        try:
            result = original_forward(forward_batch, *args, **kwargs)
        finally:
            context["active"] = False
            missing = sorted(set(range(context["layer_count"])) - set(context["layers"]))
            if missing:
                raise RuntimeError(f"layer diagnostic missed model layers: {missing}")
            capture_path = (
                os.environ.get("E067_CAPTURE_PREFILL_LAYER_TENSORS_FILE")
                if selected_prefill else output_path
            )
            if not capture_path:
                raise RuntimeError("prefill layer trace selected without an output file")
            tensor_path = f"{capture_path}.{time_id():06d}.pt"
            Path(tensor_path).parent.mkdir(parents=True, exist_ok=True)
            captured = {
                "layers": context["layers"],
                "components": context["components"],
                "component_inputs": context["component_inputs"],
                "fp32_component_references": {},
                "conv_prefill": context["conv_prefill"],
            }
            modules = dict(runner.model.named_modules())
            for name in (
                "model.layers.0.conv.in_proj",
                "model.layers.0.conv.out_proj",
            ):
                linear_input = context["component_inputs"].get(name)
                module = modules.get(name)
                if linear_input is None or module is None or not hasattr(module, "weight"):
                    continue
                weight = module.weight.detach().float().cpu()
                bias = getattr(module, "bias", None)
                captured["fp32_component_references"][name] = torch.nn.functional.linear(
                    linear_input.float(),
                    weight,
                    bias.detach().float().cpu() if bias is not None else None,
                )
            torch.save(captured, tensor_path)
            row = {**context["metadata"], "tensor_file": tensor_path}
            with _lock, open(capture_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        return result

    def time_id():
        # Monotonic nanoseconds avoid collisions across calls without a shared
        # counter between the service and isolated singleton-oracle processes.
        import time

        return time.monotonic_ns()

    runner.forward = types.MethodType(forward_with_layer_trace, runner)
    runner._e067_layer_diagnostic_handles = handles
    runner._e067_layer_diagnostic_installed = True


def capture_req_mamba_state(
    runner,
    req,
    output_path: str | None = None,
    *,
    prefix_len_override: int | None = None,
    context: dict | None = None,
    next_token_logits: torch.Tensor | None = None,
) -> None:
    """Capture one fixed-history request's recurrent state at its KV boundary."""
    output_path = output_path or os.environ.get("E067_CAPTURE_SINGLETON_STATE_FILE")
    if not output_path:
        return
    import torch

    pool = runner.req_to_token_pool
    allocator = runner.token_to_kv_pool_allocator
    virtual = int(req.kv.mamba_pool_idx.item())
    slot = torch.tensor([virtual], dtype=torch.int64, device=runner.device)
    physical = allocator.state_ids(pool.state_sub_pool).ids(slot)
    state = allocator.state
    cache = state.pool.mamba_cache
    tensors = {
        f"conv_{index}": value.index_select(1, physical).detach().cpu().clone()
        for index, value in enumerate(cache.conv)
    }
    tensors["temporal"] = cache.temporal.index_select(1, physical).detach().cpu().clone()
    short_conv_pool = getattr(state, "short_conv_pool", None)
    short_conv = getattr(short_conv_pool, "conv_state", None)
    if short_conv is not None:
        tensors["short_conv"] = short_conv.index_select(1, physical).detach().cpu().clone()
    torch.cuda.synchronize(runner.device)
    table = pool.req_to_token
    row = int(req.kv.req_pool_idx)
    prefix_len = (
        int(req.kv.kv_committed_len)
        if prefix_len_override is None
        else int(prefix_len_override)
    )
    prefix_map = [
        int(x) for x in table[row, :prefix_len].detach().cpu().tolist()
    ]
    kv_layer_ids = os.environ.get("E067_CAPTURE_KV_LAYER_IDS")
    swa_layer_ids = {
        int(x) for x in os.environ.get("E067_CAPTURE_KV_SWA_LAYER_IDS", "").split(",") if x
    }
    if kv_layer_ids:
        kv_pool = allocator.get_kvcache()
        indices = torch.as_tensor(
            prefix_map, dtype=torch.int64, device=table.device
        )
        for layer_id in (int(x) for x in kv_layer_ids.split(",")):
            key_cache, value_cache = kv_pool.get_kv_buffer(layer_id)
            layer_indices = (
                allocator.translate_loc_from_full_to_swa(indices)
                if layer_id in swa_layer_ids else indices
            )
            tensors[f"k_{layer_id}"] = key_cache.index_select(0, layer_indices).detach().cpu().clone()
            tensors[f"v_{layer_id}"] = value_cache.index_select(0, layer_indices).detach().cpu().clone()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, path)
    metadata = {
        "rid": str(req.rid),
        "req_row": row,
        "prefix_len": prefix_len,
        "prefix_cache_indices": prefix_map,
        "mamba_virtual_slot": virtual,
        "mamba_physical_slot": int(physical.item()),
        "tensor_file": str(path),
        "state_shapes": {name: list(value.shape) for name, value in tensors.items()},
        "request_history_token_ids": [
            int(x) for x in req.origin_input_ids
        ] + [int(x) for x in req.output_ids],
    }
    if context:
        metadata.update(context)
    if next_token_logits is not None:
        logits_path = path.with_suffix(".logits.pt")
        torch.save(next_token_logits.detach().cpu().clone(), logits_path)
        metadata["next_token_logits_file"] = str(logits_path)
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
