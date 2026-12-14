"""One-shot, RID-scoped capture of the first resumed normal Decode forward."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import torch

TARGET_RID_FILE = os.environ.get("E067_FORWARD_CAPTURE_RID_FILE")
OUTPUT_FILE = os.environ.get("E067_FORWARD_CAPTURE_OUTPUT")
ARM_FILE = os.environ.get("E067_FORWARD_CAPTURE_ARM_FILE")
if TARGET_RID_FILE and OUTPUT_FILE and ARM_FILE:
    from sglang.srt.model_executor.model_runner import ModelRunner

    _capture_lock = threading.Lock()
    _captured = False
    _original_initialize = ModelRunner.initialize

    class _CaptureObserver:
        def after_forward(self, batch, forward_batch, logits_output, *, can_run_graph):
            global _captured
            with _capture_lock:
                if _captured or not Path(ARM_FILE).exists():
                    return None
                try:
                    wanted_rid = Path(TARGET_RID_FILE).read_text().strip()
                except FileNotFoundError:
                    return None
                reqs = getattr(batch, "reqs", None) or []
                matches = [req for req in reqs if getattr(req, "rid", None) == wanted_rid]
                if not matches or not forward_batch.forward_mode.is_decode():
                    return None
                # The page-boundary append commits five tokens after the
                # 255-token trigger. Require a subsequent normal Decode.
                if len(matches[0].output_ids) < 261:
                    return None
                if len(matches) != 1:
                    raise RuntimeError(f"expected one target Req, got {len(matches)}")
                logits = logits_output.next_token_logits
                if logits is None:
                    raise RuntimeError("target Decode did not produce next_token_logits")
                req = matches[0]
                history = [int(x) for x in req.origin_input_ids] + [
                    int(x) for x in req.output_ids
                ]
                input_ids = [int(x) for x in forward_batch.input_ids.detach().cpu().tolist()]
                positions = [int(x) for x in forward_batch.positions.detach().cpu().tolist()]
                seq_lens = [int(x) for x in forward_batch.seq_lens.detach().cpu().tolist()]
                logits_cpu = logits.detach().float().cpu().clone()
                payload = {
                    "rid": wanted_rid,
                    "forward_mode": str(forward_batch.forward_mode),
                    "is_decode": True,
                    "can_run_graph": bool(can_run_graph),
                    "request_history_token_ids": history,
                    "origin_input_ids": [int(x) for x in req.origin_input_ids],
                    "output_ids": [int(x) for x in req.output_ids],
                    "input_token_ids": input_ids,
                    "origin_input_ids": [int(x) for x in req.origin_input_ids],
                    "committed_output_ids_at_observation": [int(x) for x in req.output_ids],
                    "pending_token_id": input_ids[0] if len(input_ids) == 1 else None,
                    "forward_input_ids": input_ids,
                    "positions": positions,
                    "seq_lens": seq_lens,
                    "req_kv_committed_len": int(req.kv.kv_committed_len),
                    "logits_shape": list(logits_cpu.shape),
                    "logits_dtype": str(logits.dtype),
                    "logits_file": OUTPUT_FILE + ".logits.pt",
                }
                torch.save(logits_cpu, payload["logits_file"])
                temporary = OUTPUT_FILE + ".tmp"
                Path(temporary).write_text(json.dumps(payload, indent=2))
                os.replace(temporary, OUTPUT_FILE)
                _captured = True
            return None

    def _initialize_with_capture(self, *args, **kwargs):
        result = _original_initialize(self, *args, **kwargs)
        if self.supports_forward_observer():
            self.forward_observer = _CaptureObserver()
        return result

    ModelRunner.initialize = _initialize_with_capture
