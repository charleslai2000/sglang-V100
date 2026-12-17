"""One-shot empirical capture of native Micro-Extend EXTEND forwards."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import torch

_ARM = os.environ.get("E067_BATCH_FORWARD_ARM_FILE")
_OUT = os.environ.get("E067_BATCH_FORWARD_CAPTURE_FILE")
_TARGETS = os.environ.get("E067_BATCH_FORWARD_TARGET_RIDS_FILE")
_DECODE_OUT = os.environ.get("E067_BATCH_DECODE_CAPTURE_DIR")
_FORMAL_STATE_DIR = os.environ.get("E067_BATCH_FORMAL_STATE_TRACE_DIR")
_FORMAL_STATE_BOUNDARIES = os.environ.get("E067_FORMAL_STATE_TRACE_BOUNDARIES_FILE")
_POOL_SNAPSHOT = os.environ.get("E067_POOL_SNAPSHOT_FILE")
_RAW_LOGITS = os.environ.get("E067_BATCH_FORWARD_RAW_LOGITS_FILE")
_TRANSACTION_STATE_DIR = os.environ.get("E067_BATCH_TRANSACTION_STATE_DIR")
if _ARM and _OUT and _TARGETS:
    from sglang.srt.model_executor.model_runner import ModelRunner

    from e067_logprob_diagnostic import (
        install_layer_diagnostic,
        install_logprob_diagnostic,
        capture_req_mamba_state,
    )

    install_logprob_diagnostic()

    _lock = threading.Lock()
    _decode_captured = set()
    _original_init = ModelRunner.__init__

    def _as_plain(value):
        if value is None:
            return None
        if hasattr(value, "detach"):
            return value.detach().cpu().tolist()
        if hasattr(value, "tolist"):
            return value.tolist()
        if isinstance(value, (tuple, list)):
            return [_as_plain(item) for item in value]
        return value

    def _pool_snapshot(runner, batch=None):
        pool = getattr(runner, "req_to_token_pool", None)
        if pool is None and batch is not None:
            pool = getattr(batch, "req_to_token_pool", None)
        if pool is None:
            return None
        free_slots = list(getattr(pool, "free_slots", ()))
        alloc_size = int(getattr(pool, "_alloc_size", 0))
        allocated = sorted(
            set(range(1, alloc_size)) - {int(row) for row in free_slots}
        )
        return {
            "size": int(getattr(pool, "size", 0)),
            "transaction_reserved_rows": int(
                getattr(pool, "transaction_reserved_rows", 0)
            ),
            "alloc_size": alloc_size,
            "physical_rows": max(alloc_size - 1, 0),
            "free_row_count": len(free_slots),
            "free_row_min": min(free_slots) if free_slots else None,
            "free_row_max": max(free_slots) if free_slots else None,
            "allocated_rows": allocated,
            "allocated_row_max": max(allocated) if allocated else None,
            "transaction_capacity_in_use": int(
                getattr(pool, "_transaction_capacity_in_use", 0)
            ),
            "transaction_rows_in_use": int(
                getattr(pool, "_transaction_rows_in_use", 0)
            ),
            "schedulable_available_size": (
                int(pool.schedulable_available_size())
                if hasattr(pool, "schedulable_available_size")
                else None
            ),
        }

    class _BatchForwardObserver:
        def __init__(self, runner):
            self.runner = runner
            self.raw_logits_capture_count = 0

        def _write_pool_snapshot_once(self, batch=None):
            if not _POOL_SNAPSHOT or Path(_POOL_SNAPSHOT).exists():
                return
            snapshot = _pool_snapshot(self.runner, batch)
            if snapshot is None:
                return
            snapshot["captured_at_monotonic"] = time.monotonic()
            path = Path(_POOL_SNAPSHOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(snapshot, indent=2))

        def after_forward(self, batch, forward_batch, logits_output, *, can_run_graph):
            self._write_pool_snapshot_once(batch)
            if not Path(_ARM).exists():
                return None
            reqs = list(getattr(batch, "reqs", None) or [])
            if _FORMAL_STATE_DIR and reqs:
                self._capture_formal_boundary(
                    batch, forward_batch, logits_output, reqs, can_run_graph
                )
            if _DECODE_OUT and forward_batch.forward_mode.is_decode():
                try:
                    decode_targets = set(Path(_TARGETS).read_text().splitlines())
                except FileNotFoundError:
                    decode_targets = set()
                for req in reqs:
                    rid = str(req.rid)
                    runtime = getattr(req, "cognitive_runtime", None)
                    capture_key = (
                        (rid, int(runtime.operation_seq))
                        if runtime is not None
                        else None
                    )
                    # Capture only a resumed native Decode, after a transaction
                    # reached its terminal decision. Initial Decode is not
                    # recovery evidence; completed/aborted requests are excluded.
                    if (
                        rid not in decode_targets
                        or capture_key in _decode_captured
                        or runtime is None
                        or runtime.operation_seq < 1
                        or runtime.phase.name != "DECODE"
                        or runtime.pending_operation is not None
                        or req.finished()
                    ):
                        continue
                    logits = logits_output.next_token_logits
                    if logits is None:
                        continue
                    pos = reqs.index(req)
                    logits_cpu = logits[pos : pos + 1].detach().float().cpu().clone()
                    output_dir = Path(_DECODE_OUT)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    capture_name = f"{rid}-seq{capture_key[1]:03d}"
                    payload = {
                        "rid": rid,
                        "forward_mode": str(forward_batch.forward_mode),
                        "runtime_phase_at_observer": runtime.phase.name,
                        "pending_operation_at_observer": runtime.pending_operation,
                        "operation_seq_at_observer": runtime.operation_seq,
                        "is_decode": True,
                        "can_run_graph": bool(can_run_graph),
                        "origin_input_ids": [int(x) for x in req.origin_input_ids],
                        "output_ids": [int(x) for x in req.output_ids],
                        "request_history_token_ids": [int(x) for x in req.origin_input_ids] + [int(x) for x in req.output_ids],
                        "forward_input_ids": [int(x) for x in forward_batch.input_ids.detach().cpu().tolist()][pos : pos + 1],
                        "positions": [int(x) for x in forward_batch.positions.detach().cpu().tolist()][pos : pos + 1],
                        "seq_lens": [int(x) for x in forward_batch.seq_lens.detach().cpu().tolist()][pos : pos + 1],
                        "pending_token_id": int(forward_batch.input_ids[pos].item()),
                        "logits_shape": list(logits_cpu.shape),
                        "logits_file": str(output_dir / f"{capture_name}.logits.pt"),
                        "pool_snapshot": _pool_snapshot(self.runner, batch),
                    }
                    torch.save(logits_cpu, payload["logits_file"])
                    (output_dir / f"{capture_name}.json").write_text(json.dumps(payload, indent=2))
                    if capture_key[1] == 1:
                        (output_dir / f"{rid}.json").write_text(json.dumps(payload, indent=2))
                    _decode_captured.add(capture_key)
                return None
            if not forward_batch.forward_mode.is_extend():
                return None
            if not reqs:
                return None
            try:
                targets = set(Path(_TARGETS).read_text().splitlines())
            except FileNotFoundError:
                return None
            rids = [str(req.rid) for req in reqs]
            if not set(rids).issubset(targets):
                return None
            starts = [int(x) for x in forward_batch.extend_start_loc.detach().cpu().tolist()]
            lens = [int(x) for x in forward_batch.extend_seq_lens.detach().cpu().tolist()]
            cache_locs = batch.out_cache_loc.detach().cpu().tolist()
            logits = logits_output.next_token_logits
            logprobs = logits_output.input_token_logprobs
            transaction_batch = (
                len(reqs) == 8
                and len(batch.input_ids) == 16
                and all(
                    getattr(req, "_micro_extend_transaction", False)
                    for req in reqs
                )
            )
            raw_logits_file = None
            if _RAW_LOGITS and logits is not None and transaction_batch:
                raw_path = Path(_RAW_LOGITS)
                raw_logits_path = raw_path.with_name(
                    f"{raw_path.stem}-{self.raw_logits_capture_count:03d}{raw_path.suffix}"
                )
                self.raw_logits_capture_count += 1
                raw_logits_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(logits.detach().float().cpu().clone(), raw_logits_path)
                raw_logits_file = str(raw_logits_path)
            record = {
                "captured_at_monotonic": time.monotonic(),
                "forward_mode": str(forward_batch.forward_mode),
                "can_run_graph": bool(can_run_graph),
                "batch_size": len(reqs),
                "forward_kind": (
                    "transaction"
                    if all(getattr(req, "_micro_extend_transaction", False) for req in reqs)
                    else "ordinary_prefill"
                    if not any(getattr(req, "_micro_extend_transaction", False) for req in reqs)
                    else "mixed"
                ),
                "rids": rids,
                "transaction_req_rows": [int(x) for x in batch.req_pool_indices_cpu.tolist()],
                "pool_snapshot": _pool_snapshot(self.runner, batch),
                "transaction_mamba_slots": [
                    None if req.kv.mamba_pool_idx is None else int(req.kv.mamba_pool_idx.item())
                    for req in reqs
                ],
                "full_req_to_token_mapping": self._transaction_req_mapping(
                    batch, forward_batch, reqs
                )
                if transaction_batch
                else None,
                "extend_start_loc": starts,
                "extend_seq_lens": lens,
                "extend_seq_lens_cpu": _as_plain(
                    getattr(forward_batch, "extend_seq_lens_cpu", None)
                ),
                "e067_transaction_marker": getattr(
                    forward_batch, "_e067_micro_extend_transaction", None
                ),
                "e067_micro_extend_modes": _as_plain(
                    getattr(forward_batch, "_e067_micro_extend_modes", None)
                ),
                "e067_micro_extend_span_lengths": _as_plain(
                    getattr(forward_batch, "_e067_micro_extend_span_lengths", None)
                ),
                "input_token_ids": [int(x) for x in batch.input_ids.detach().cpu().tolist()],
                "positions": [int(x) for x in forward_batch.positions.detach().cpu().tolist()],
                "out_cache_loc": [int(x) for x in cache_locs],
                "next_token_logits_shape": None if logits is None else list(logits.shape),
                "raw_logits_file": raw_logits_file,
                "input_token_logprobs": (
                    None if logprobs is None else [float(x) for x in logprobs.detach().float().cpu().tolist()]
                ),
                "row_slices": [],
            }
            for i, (req, start, length) in enumerate(zip(reqs, starts, lens)):
                cache_start = sum(lens[:i])
                record["row_slices"].append({
                    "rid": str(req.rid),
                    "row": int(batch.req_pool_indices_cpu[i]),
                    "start": start,
                    "stop": start + length,
                    "token_ids": record["input_token_ids"][start : start + length],
                    "positions": record["positions"][start : start + length],
                    "out_cache_loc": record["out_cache_loc"][cache_start : cache_start + length],
                    "input_token_logprobs": (
                        None if logprobs is None else record["input_token_logprobs"][start : start + length]
                    ),
                    "next_token_logits": None,
                })
            encoded = json.dumps(record, separators=(",", ":"))
            with _lock:
                fd = os.open(_OUT, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
                try:
                    os.write(fd, (encoded + "\n").encode())
                finally:
                    os.close(fd)
            if _TRANSACTION_STATE_DIR:
                for index, req in enumerate(reqs):
                    if not getattr(req, "_micro_extend_transaction", False):
                        continue
                    from e067_logprob_diagnostic import capture_req_mamba_state

                    state_path = Path(_TRANSACTION_STATE_DIR) / (
                        f"{req.rid}-transaction-{index:02d}.pt"
                    )
                    capture_req_mamba_state(
                        self.runner,
                        req,
                        str(state_path),
                        context={
                            "phase": "micro_extend_transaction_after_forward",
                            "batch_rids": rids,
                            "batch_size": len(reqs),
                            "batch_row": index,
                            "forward_mode": str(forward_batch.forward_mode),
                        },
                    )
            return None

        def _transaction_req_mapping(self, batch, forward_batch, reqs):
            pool = getattr(self.runner, "req_to_token_pool", None)
            if pool is None:
                return None
            row_ids = [int(value) for value in batch.req_pool_indices_cpu.tolist()]
            seq_lens = _as_plain(getattr(forward_batch, "seq_lens_cpu", None))
            if seq_lens is None:
                return None
            table = pool.req_to_token
            return [
                table[row, : int(seq_len)].detach().cpu().tolist()
                for row, seq_len in zip(row_ids, seq_lens)
            ]

        def _capture_formal_boundary(
            self, batch, forward_batch, logits_output, reqs, can_run_graph
        ):
            mode = forward_batch.forward_mode
            if not (mode.is_decode() or mode.is_extend()):
                return
            if not _FORMAL_STATE_BOUNDARIES:
                raise RuntimeError("formal state trace requires the approved plan file")
            plans = json.loads(Path(_FORMAL_STATE_BOUNDARIES).read_text())
            positions = [int(x) for x in forward_batch.positions.detach().cpu().tolist()]
            inputs = [int(x) for x in forward_batch.input_ids.detach().cpu().tolist()]
            if mode.is_decode():
                starts = list(range(len(reqs)))
                lengths = [1] * len(reqs)
            else:
                starts = [int(x) for x in forward_batch.extend_start_loc.detach().cpu().tolist()]
                lengths = [int(x) for x in forward_batch.extend_seq_lens.detach().cpu().tolist()]
            logits = logits_output.next_token_logits
            for index, (req, start, length) in enumerate(zip(reqs, starts, lengths)):
                rid = str(req.rid)
                if rid not in plans or getattr(req, "_micro_extend_transaction", False):
                    continue
                if not plans[rid]:
                    continue
                prompt_len = len(req.origin_input_ids)
                target_prefix = prompt_len + int(plans[rid][0]["after_output_tokens"]) - 1
                stop = start + length
                if not length or stop > len(positions):
                    continue
                prefix_len = positions[stop - 1] + 1
                if mode.is_extend():
                    if req.output_ids or prefix_len != prompt_len:
                        continue
                    phase, decode_step = "prefill", 0
                else:
                    decode_step = prefix_len - prompt_len
                    if not 1 <= decode_step < int(plans[rid][0]["after_output_tokens"]):
                        continue
                    phase = "decode"
                    selected_step = os.environ.get(
                        "E067_FORMAL_STATE_TRACE_DECODE_STEP"
                    )
                if prefix_len > target_prefix:
                    continue
                selected_step = os.environ.get(
                    "E067_FORMAL_STATE_TRACE_DECODE_STEP"
                )
                if selected_step and (
                    phase != "decode" or decode_step != int(selected_step)
                ):
                    continue
                suffix = "prefill" if phase == "prefill" else f"decode-{decode_step:03d}"
                output_path = Path(_FORMAL_STATE_DIR) / f"{rid}-{suffix}.pt"
                context = {
                    "phase": phase,
                    "decode_step": decode_step,
                    "processed_positions": positions[start:stop],
                    "forward_input_token_ids": inputs[start:stop],
                    "forward_mode": str(mode),
                    "forward_batch_size": len(reqs),
                    "forward_batch_rids": [str(x.rid) for x in reqs],
                    "can_run_graph": bool(can_run_graph),
                }
                row_logits = None if logits is None else logits[index : index + 1]
                capture_req_mamba_state(
                    self.runner,
                    req,
                    str(output_path),
                    prefix_len_override=prefix_len,
                    context=context,
                    next_token_logits=row_logits,
                )

    def _init_with_batch_observer(self, *args, **kwargs):
        _original_init(self, *args, **kwargs)
        install_layer_diagnostic(self)
        if self.supports_forward_observer():
            self.forward_observer = _BatchForwardObserver(self)
        if os.environ.get("E067_D2_TRACE_FILE"):
            from e067_decode_trace import install_decode_trace

            install_decode_trace(self)

    ModelRunner.__init__ = _init_with_batch_observer

if os.environ.get("M01_SESSION_BOUNDARY_TRACE"):
    import runpy

    _root = Path(__file__).resolve().parents[4]
    _state_probe = (
        _root
        / "experiments/M01-v100-v100-compat/tools/session_boundary_probe/sitecustomize.py"
    )
    runpy.run_path(str(_state_probe))
