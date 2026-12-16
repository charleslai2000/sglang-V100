from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sglang.srt.layers.attention.triton_backend import (  # noqa: E402
    _e067_expected_swa_slots,
    _e067_record_tl_dispatch,
)
from e067_p03_tl_dispatch_analyze import FULL_LAYERS, SWA_LAYERS, analyze  # noqa: E402


class _NoTouch:
    def __getitem__(self, key):
        raise AssertionError("mapping table was touched with mapping diagnostics disabled")


class DiagnosticsGuardTest(unittest.TestCase):
    def test_disabled_trace_returns_before_table_or_file_access(self):
        class Batch:
            batch_size = 8
            _e067_micro_extend_transaction = True

        with patch.dict(os.environ, {"SGLANG_E067_TL_DISPATCH_FILE": ""}):
            _e067_record_tl_dispatch(
                Batch(), object(), path="tilelang_full", table=_NoTouch(),
                table_lengths=[1] * 8, include_mapping=False,
            )

    def test_light_trace_does_not_read_physical_table(self):
        class Batch:
            batch_size = 1
            _e067_micro_extend_transaction = True
            forward_mode = "EXTEND"
            rids = ["rid"]
            req_pool_indices_cpu = None
            extend_prefix_lens_cpu = None
            extend_seq_lens_cpu = None

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dispatch.jsonl"
            with patch.dict(os.environ, {"SGLANG_E067_TL_DISPATCH_FILE": str(output)}):
                _e067_record_tl_dispatch(
                    Batch(), type("Layer", (), {"layer_id": 2})(),
                    path="tilelang_full", table=_NoTouch(), table_lengths=[1],
                    include_mapping=False,
                )
            row = json.loads(output.read_text())
            self.assertFalse(row["mapping_check_enabled"])
            self.assertIsNone(row["physical_mapping"])

    def test_independent_swa_mapping_rejects_distinct_positions_aliasing(self):
        # Virtual positions 511 and 512 straddle a page.  The allocator maps
        # them to distinct physical pages; a rail pointing both at one slot
        # must fail even though its own copied expected list could agree.
        expected = _e067_expected_swa_slots([[511, 512]], [0, 3, 7], 256)
        self.assertEqual(expected, [[1023, 1792]])
        self.assertNotEqual(expected, [[1023, 1023]])

    def test_independent_swa_mapping_rejects_released_oldest_page(self):
        with self.assertRaisesRegex(AssertionError, "not allocated"):
            _e067_expected_swa_slots([[255]], [0, -1], 256)


def _fixture(duplicate=False):
    batch_id = "forward-1"
    members = [{"rid": f"rid-{i}", "forward_span_tokens": 2} for i in range(8)]
    stage = {"event": "micro_extend_stage_timing", "status": "ok",
             "forward_batch_id": batch_id, "members": members}
    layers = sorted(FULL_LAYERS | SWA_LAYERS)
    if duplicate:
        layers[-1] = layers[0]
    dispatch = []
    for layer in layers:
        dispatch.append({
            "event": "e067_tl_attention_dispatch", "transaction_marker": True,
            "forward_batch_id": batch_id, "layer_id": layer,
            "path": "tilelang_full" if layer in FULL_LAYERS else "tilelang_swa",
            "rids": [row["rid"] for row in members], "batch_size": 8,
            "extend_lens": [2] * 8, "prefix_lens": [300] * 8,
            "mapping_check_enabled": False,
        })
    return stage, dispatch


class DispatchCoverageTest(unittest.TestCase):
    def _analyze(self, duplicate=False):
        stage, dispatch = _fixture(duplicate)
        with tempfile.TemporaryDirectory() as directory:
            stage_path = Path(directory) / "stages.jsonl"
            dispatch_path = Path(directory) / "dispatch.jsonl"
            stage_path.write_text(json.dumps(stage) + "\n")
            dispatch_path.write_text("".join(json.dumps(row) + "\n" for row in dispatch))
            return analyze(dispatch_path, stage_path)

    def test_complete_expected_layer_set_passes(self):
        result = self._analyze()
        self.assertTrue(result["valid"], result["errors"])

    def test_duplicate_cannot_substitute_for_missing_layer(self):
        result = self._analyze(duplicate=True)
        self.assertFalse(result["valid"])
        self.assertTrue(any("layer set/count mismatch" in error for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
