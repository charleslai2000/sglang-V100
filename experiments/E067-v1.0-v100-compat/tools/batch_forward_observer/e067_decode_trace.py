"""Experimental per-Decode observer for E067-D2; no runtime algorithm changes."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import torch

_TRACE = os.environ["E067_D2_TRACE_FILE"]
_RIDS = os.environ["E067_BATCH_FORWARD_TARGET_RIDS_FILE"]
_REFERENCE = os.environ.get("E067_D2_REFERENCE_OUTPUTS")
_CAPTURE_POINTS = os.environ.get("E067_D2_CAPTURE_POINTS_FILE")
_LOCK = threading.Lock()


def _target_rids():
    path = Path(_RIDS)
    if not path.exists():
        return set()
    return {rid for rid in path.read_text().splitlines() if rid}


def _capture_points():
    if not _CAPTURE_POINTS:
        return set()
    path = Path(_CAPTURE_POINTS)
    if not path.exists():
        return set()
    data = json.loads(path.read_text())
    return {
        (int(item["logical_request_index"]), int(item["output_index"]))
        for item in data
    }


def _top2(row):
    values, ids = torch.topk(row.detach().float(), k=2)
    return {
        "ids": ids.cpu().tolist(),
        "values": values.cpu().tolist(),
        "margin": float((values[0] - values[1]).item()),
    }


def _penalty_state(info, row, token_ids=()):
    out = {"params": {}, "prepared": []}
    for name in ("temperatures", "top_ps", "top_ks", "min_p_values", "repetition_penalties", "frequency_penalties", "presence_penalties", "min_new_tokens"):
        value = getattr(info, name, None)
        if value is not None:
            try:
                out["params"][name] = value[row].detach().float().cpu().tolist()
            except (TypeError, IndexError, AttributeError):
                out["params"][name] = str(value)
    orch = getattr(info, "penalizer_orchestrator", None)
    if orch is None:
        return out
    for kind, pen in orch.penalizers.items():
        if not pen.is_prepared():
            continue
        state = {"name": kind.__name__}
        for attr in (
            "cumulated_repetition_penalties",
            "cumulated_frequency_penalties",
            "cumulated_presence_penalties",
            "len_output_tokens",
        ):
            value = getattr(pen, attr, None)
            if value is not None:
                try:
                    vec = value[row].detach().flatten()
                    if attr == "len_output_tokens":
                        state[attr] = float(vec.float().cpu()[0])
                    else:
                        ids = sorted({int(token) for token in token_ids})
                        if ids:
                            index = torch.tensor(ids, dtype=torch.long, device=vec.device)
                            values = vec.index_select(0, index).float().cpu().tolist()
                        else:
                            values = []
                        state[attr] = {"shape": list(vec.shape), "token_ids": ids, "values": values}
                except (TypeError, IndexError, AttributeError):
                    state[attr] = str(value)
        out["prepared"].append(state)
    return out


class DecodeTrace:
    def __init__(self, runner):
        self.runner = runner
        self.current = None
        self.previous = getattr(runner, "forward_observer", None)
        self.reference = {}
        self.capture_points = _capture_points()
        self.diverged_rids = set()
        if _REFERENCE and Path(_REFERENCE).exists():
            self.reference = json.loads(Path(_REFERENCE).read_text())

    def after_forward(self, batch, forward_batch, logits_output, *, can_run_graph):
        if self.previous is not None:
            self.previous.after_forward(batch, forward_batch, logits_output, can_run_graph=can_run_graph)
        if not forward_batch.forward_mode.is_decode() or logits_output.next_token_logits is None:
            return None
        targets = _target_rids()
        reqs = list(batch.reqs)
        logits = logits_output.next_token_logits.detach().clone()
        inputs = forward_batch.input_ids.detach().cpu().tolist()
        positions = forward_batch.positions.detach().cpu().tolist()
        pool = forward_batch.req_pool_indices.detach().cpu().tolist()
        self.current = {"rows": [], "logits": logits, "batch_size": len(reqs)}
        for i, req in enumerate(reqs):
            rid = str(req.rid)
            if rid not in targets:
                continue
            row = {
                "rid": rid, "row": i, "req_pool_index": int(pool[i]),
                "output_index": len(req.output_ids), "output_history": [int(x) for x in req.output_ids],
                "output_history_sha256": hashlib.sha256(
                    torch.tensor(req.output_ids, dtype=torch.int64).numpy().tobytes()
                ).hexdigest(),
                "origin_input_ids": [int(x) for x in req.origin_input_ids],
                "input_token": int(inputs[i]), "position": int(positions[i]),
                "batch_rids": [str(r.rid) for r in reqs], "batch_size": len(reqs),
                "raw_top2": _top2(logits[i]), "runtime_phase": getattr(getattr(getattr(req, "cognitive_runtime", None), "phase", None), "name", None),
                "operation_seq": getattr(getattr(req, "cognitive_runtime", None), "operation_seq", None),
                "pending_operation": getattr(getattr(req, "cognitive_runtime", None), "pending_operation", None),
                "sampling_params": {k: getattr(req.sampling_params, k, None) for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty", "min_new_tokens", "seed")},
            }
            self.current["rows"].append(row)
        self.current["forward_mode"] = str(forward_batch.forward_mode)
        self.current["can_run_graph"] = bool(can_run_graph)
        return None

    def is_active(self, sampling_info):
        return self.current is not None and bool(self.current["rows"])

    def before_grammar(self, logits, sampling_info):
        if not self.is_active(sampling_info):
            return None
        rows = []
        for item in self.current["rows"]:
            row = item["row"]
            item["penalty_applied_top2_before_grammar"] = _top2(logits[row])
            item["penalizers_before_sample"] = _penalty_state(sampling_info, row, item["output_history"])
            from collections import Counter

            counts = Counter(item["output_history"])
            item["penalty_oracle_history"] = {
                "unique_tokens": sorted(counts),
                "frequency_counts": sorted([[int(k), int(v)] for k, v in counts.items()]),
                "formal_output_length": len(item["output_history"]),
            }
            rows.append(item)
        return {"rows": rows, "logits": logits.detach().clone()}

    def after_sample(self, state, token_ids):
        if state is None:
            return None
        tokens = token_ids.detach().cpu().flatten().tolist()
        for item in state["rows"]:
            i = item["row"]
            token = int(tokens[i])
            logical = int(item["rid"].rsplit("q", 1)[1])
            ref = self.reference.get(str(logical))
            comparable = ref is not None and item["rid"] not in self.diverged_rids and item["output_index"] < len(ref)
            differs = comparable and token != ref[item["output_index"]]
            diverged = bool(differs)
            if diverged:
                self.diverged_rids.add(item["rid"])
            item["sampled_token"] = token
            item["first_divergence"] = bool(diverged)
            item["reference_comparable"] = bool(comparable)
            item["differs_from_c0"] = bool(differs) if comparable else None
            if (
                diverged
                or (logical, item["output_index"]) in self.capture_points
                or (logical == 11 and item["output_index"] in (112, 113, 114))
            ):
                stem = f"{item['rid']}-out{item['output_index']:03d}"
                tensor_path = Path(_TRACE).with_name(stem + ".pt")
                torch.save({"raw_logits": self.current["logits"][i].cpu(), "penalty_logits": state["logits"][i].detach().float().cpu()}, tensor_path)
                item["selected_tensor"] = str(tensor_path)
            line = {"event": "decode_sample", "monotonic": time.monotonic(), **item,
                    "forward_mode": self.current["forward_mode"], "can_run_graph": self.current["can_run_graph"]}
            with _LOCK, open(_TRACE, "a") as f:
                f.write(json.dumps(line, separators=(",", ":")) + "\n")
        self.current = None
        return None


def install_decode_trace(runner):
    observer = DecodeTrace(runner)
    runner.forward_observer = observer
    runner.sampling_observer = observer
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    original_prepare = ScheduleBatch.prepare_for_decode

    def traced_prepare_for_decode(batch):
        targets = _target_rids()
        reqs = list(batch.reqs)
        selected = [(i, req) for i, req in enumerate(reqs) if str(req.rid) in targets]
        before_ids = None if batch.input_ids is None else batch.input_ids.detach().cpu().tolist()
        before = [
            {"rid": req.rid, "row": i, "req_pool_index": int(req.kv.req_pool_idx),
             "output_index": len(req.output_ids), "pending_token": int(req.output_ids[-1]),
             "input_token_before": None if before_ids is None else int(before_ids[i]),
             "penalty_state": _penalty_state(batch.sampling_info, i, req.output_ids)}
            for i, req in selected
        ]
        result = original_prepare(batch)
        after_ids = None if batch.input_ids is None else batch.input_ids.detach().cpu().tolist()
        for (i, req), prior in zip(selected, before):
            record = {
                "event": "prepare_for_decode_pending_accumulation",
                "monotonic": time.monotonic(), "rid": str(req.rid), "row": i,
                "req_pool_index": int(req.kv.req_pool_idx),
                "output_index": len(req.output_ids), "pending_token": int(req.output_ids[-1]),
                "batch_size": len(reqs),
                "input_token_before": prior["input_token_before"],
                "input_token_after": None if after_ids is None else int(after_ids[i]),
                "state_before": prior["penalty_state"],
                "state_after": _penalty_state(batch.sampling_info, i, req.output_ids),
            }
            with _LOCK, open(_TRACE, "a") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")
        return result

    ScheduleBatch.prepare_for_decode = traced_prepare_for_decode
    marker = os.environ.get("E067_D2_INSTALL_MARKER")
    if marker:
        Path(marker).write_text(json.dumps({
            "installed": True,
            "observer_module": __file__,
            "forward_observer_supported": runner.supports_forward_observer(),
            "sampling_observer_supported": runner.supports_sampling_observer(),
        }))
    return observer


def self_test():
    """CPU-only contract test: exact RID match, pre-Probe and no seq dedupe."""
    import tempfile
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory() as tmp:
        rid_file = Path(tmp) / "rids"
        out_file = Path(tmp) / "trace.jsonl"
        rid_file.write_text("test-q000\n")
        global _RIDS, _TRACE
        old_rids, old_trace = _RIDS, _TRACE
        _RIDS, _TRACE = str(rid_file), str(out_file)
        try:
            trace = DecodeTrace(SimpleNamespace(forward_observer=None))
            req = SimpleNamespace(
                rid="test-q000", output_ids=[], origin_input_ids=[5, 6],
                cognitive_runtime=SimpleNamespace(phase=SimpleNamespace(name="DECODE"), operation_seq=0),
                sampling_params=SimpleNamespace(temperature=0.0),
            )
            batch = SimpleNamespace(reqs=[req])
            fb = SimpleNamespace(
                forward_mode=SimpleNamespace(is_decode=lambda: True),
                input_ids=torch.tensor([7]), positions=torch.tensor([0]),
                req_pool_indices=torch.tensor([3]),
            )
            raw = torch.tensor([[3.0, 2.0, 1.0]])
            output = SimpleNamespace(next_token_logits=raw)
            trace.after_forward(batch, fb, output, can_run_graph=False)
            raw.add_(10)
            state = trace.before_grammar(raw, SimpleNamespace(penalizer_orchestrator=None))
            trace.after_sample(state, torch.tensor([0]))
            req.output_ids.append(0)
            trace.after_forward(batch, fb, output, can_run_graph=False)
            second = trace.before_grammar(raw, SimpleNamespace(penalizer_orchestrator=None))
            trace.after_sample(second, torch.tensor([0]))
            events = [json.loads(line) for line in out_file.read_text().splitlines()]
            assert [e["output_index"] for e in events] == [0, 1]
            assert all(e["operation_seq"] == 0 for e in events)
            assert events[0]["raw_top2"]["values"] == [3.0, 2.0]
            assert events[0]["penalty_applied_top2_before_grammar"]["values"] == [13.0, 12.0]
            return {"rid_match": True, "pre_probe_capture": True, "same_operation_seq_multiple_decodes": True, "raw_penalty_snapshots_isolated": True}
        finally:
            _RIDS, _TRACE = old_rids, old_trace


if __name__ == "__main__":
    print(json.dumps(self_test(), sort_keys=True))
