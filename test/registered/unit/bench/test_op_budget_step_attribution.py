"""op_budget per-forward attribution (E063 regression).

Two properties are locked in here, both wrong before E063:

* a CUDA-graph kernel keeps the ``correlation`` of its capture-time launch while
  the runtime event carries a different ``External id``, so the runtime lookup has
  to be keyed by ``correlation``;
* a forward's GPU window is the union of the kernels it launched, not the
  duration of its ``step[...]`` annotation (that annotation is host dispatch, a
  few ms, while the kernels run tens of ms later on the GPU timeline).

The synthetic trace below replays exactly that shape: the runtime launches happen
inside the step's host span, the kernels execute well after it, and the only
"External id" on the runtime events is a dummy value.
"""

import gzip
import json
import os
import sys

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
sys.path.insert(0, os.path.join(REPO, "benchmark", "perf_telemetry"))

import op_budget  # noqa: E402


def _annotation(name, ts, dur):
    return {"ph": "X", "cat": "user_annotation", "name": name, "ts": ts, "dur": dur}


def _runtime(name, ts, dur, correlation, external_id):
    return {
        "ph": "X",
        "cat": "cuda_runtime",
        "name": name,
        "ts": ts,
        "dur": dur,
        "args": {"correlation": correlation, "External id": external_id},
    }


def _kernel(name, ts, dur, correlation, external_id=None):
    args = {"correlation": correlation}
    if external_id is not None:
        args["External id"] = external_id
    return {
        "ph": "X",
        "cat": "kernel",
        "name": name,
        "ts": ts,
        "dur": dur,
        "args": args,
    }


def build_trace():
    events = [
        # step 1: host dispatch [1.0, 6.0) ms, kernels execute at 8..39 ms
        _annotation("step[DECODE bs=2]", 1000, 5000),
        _runtime("cudaGraphLaunch", 2000, 10, 11, 999),
        _runtime("cudaGraphLaunch", 2500, 10, 12, 999),
        _kernel("main_kernel", 8000, 20000, 11),
        _kernel("gemm.cutlass", 29000, 10000, 12),
        # step 2: host dispatch [20.0, 25.0) ms, kernel executes at 42..72 ms
        _annotation("step[DECODE bs=2]", 20000, 5000),
        _runtime("cudaGraphLaunch", 21000, 10, 13, 999),
        _kernel("main_kernel", 42000, 30000, 13),
    ]
    return {"traceEvents": events}


class TestOpBudgetStepAttribution(CustomTestCase):
    def test_graph_kernels_are_attributed_to_their_step(self):
        path = "/tmp/e063_op_budget_synthetic.trace.json.gz"
        with gzip.open(path, "wt") as stream:
            json.dump(build_trace(), stream)
        result = op_budget.analyze(
            path,
            rules=[("main_kernel", "attn")],
            name_rules=[("main_kernel", "attn")],
            step_prefix="step[",
            owner_mode="auto",
        )
        os.unlink(path)

        summary = result["step_summary"]["step[DECODE bs=2]"]
        self.assertEqual(summary["n"], 2)
        # Kernel time is the sum of the kernels, not the host dispatch.
        self.assertAlmostEqual(summary["kernel_ms_mean"], 30.0, places=3)
        self.assertAlmostEqual(summary["host_dispatch_ms_mean"], 5.0, places=3)
        # The GPU window spans the kernels; step 1 is 8..39 ms and step 2 is
        # 42..72 ms, so the two windows are 31 ms and 30 ms.
        windows = [row["gpu_window_ms"] for row in result["steps"]]
        self.assertEqual(windows, [31.0, 30.0])
        self.assertEqual(
            [round(row["gpu_busy_pct_of_window"], 1) for row in result["steps"]],
            [96.8, 100.0],
        )
        # 3 ms of scheduler gap between the two forwards, charged to neither.
        self.assertAlmostEqual(result["between_step_gap_us"], 3000.0, places=3)
        self.assertAlmostEqual(result["forward_kernel_ms"], 60.0, places=3)
        self.assertAlmostEqual(result["forward_window_us"], 61000.0, places=3)
        # Correlation id 11/12/13 resolved through `correlation`, even though the
        # runtime events advertise an unrelated "External id".
        self.assertAlmostEqual(result["unattributed_kernel_ms"], 0.0, places=6)


if __name__ == "__main__":
    import unittest

    unittest.main()
