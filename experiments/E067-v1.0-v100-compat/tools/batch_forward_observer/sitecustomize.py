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
if _ARM and _OUT and _TARGETS:
    from sglang.srt.model_executor.model_runner import ModelRunner

    _lock = threading.Lock()
    _original_initialize = ModelRunner.initialize

    class _BatchForwardObserver:
        def after_forward(self, batch, forward_batch, logits_output, *, can_run_graph):
            if not Path(_ARM).exists() or not forward_batch.forward_mode.is_extend():
                return None
            reqs = list(getattr(batch, "reqs", None) or [])
            if not reqs:
                return None
            try:
                targets = set(Path(_TARGETS).read_text().splitlines())
            except FileNotFoundError:
                return None
            rids = [str(req.rid) for req in reqs]
            if len(reqs) != 2 or set(rids) != targets:
                return None
            with _lock:
                if Path(_OUT).exists() and Path(_OUT).stat().st_size:
                    return None
            starts = [int(x) for x in forward_batch.extend_start_loc.detach().cpu().tolist()]
            lens = [int(x) for x in forward_batch.extend_seq_lens.detach().cpu().tolist()]
            cache_locs = batch.out_cache_loc.detach().cpu().tolist()
            logits = logits_output.next_token_logits
            logprobs = logits_output.input_token_logprobs
            record = {
                "captured_at_monotonic": time.monotonic(),
                "forward_mode": str(forward_batch.forward_mode),
                "can_run_graph": bool(can_run_graph),
                "batch_size": len(reqs),
                "rids": rids,
                "transaction_req_rows": [int(x) for x in batch.req_pool_indices_cpu.tolist()],
                "transaction_mamba_slots": [
                    None if req.kv.mamba_pool_idx is None else int(req.kv.mamba_pool_idx.item())
                    for req in reqs
                ],
                "extend_start_loc": starts,
                "extend_seq_lens": lens,
                "input_token_ids": [int(x) for x in batch.input_ids.detach().cpu().tolist()],
                "positions": [int(x) for x in forward_batch.positions.detach().cpu().tolist()],
                "out_cache_loc": [int(x) for x in cache_locs],
                "next_token_logits_shape": None if logits is None else list(logits.shape),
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
                    "next_token_logits": (
                        None if logits is None else logits[i].detach().float().cpu().tolist()
                    ),
                })
            encoded = json.dumps(record, separators=(",", ":"))
            with _lock:
                fd = os.open(_OUT, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
                if os.fstat(fd).st_size:
                    os.close(fd)
                    return None
                try:
                    os.write(fd, (encoded + "\n").encode())
                finally:
                    os.close(fd)
            return None

    def _initialize_with_batch_observer(self, *args, **kwargs):
        result = _original_initialize(self, *args, **kwargs)
        if self.supports_forward_observer():
            self.forward_observer = _BatchForwardObserver()
        return result

    ModelRunner.initialize = _initialize_with_batch_observer
