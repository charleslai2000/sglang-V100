"""Tests for Scheduler-owned Cognitive request lifecycle state."""

from sglang.srt.managers.cognitive_runtime import (
    CognitiveReqPhase,
    CognitiveRuntimeState,
)
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCognitiveRuntimeState(unittest.TestCase):
    def test_serialized_contract_and_lifecycle_transitions(self):
        state = CognitiveRuntimeState.from_request(
            {"operation_id": "op-1", "output_type": "CognitiveReasoning"}
        )
        self.assertEqual(state.phase, CognitiveReqPhase.DECODE)
        state.transition(
            CognitiveReqPhase.DECODE,
            CognitiveReqPhase.PAUSED_FOR_MICRO_EXTEND,
        )
        state.transition(
            CognitiveReqPhase.PAUSED_FOR_MICRO_EXTEND,
            CognitiveReqPhase.MICRO_EXTEND_RUNNING,
        )
        state.transition(
            CognitiveReqPhase.MICRO_EXTEND_RUNNING,
            CognitiveReqPhase.RESUME_DECODE,
        )
        state.transition(CognitiveReqPhase.RESUME_DECODE, CognitiveReqPhase.DECODE)
        self.assertEqual(state.phase, CognitiveReqPhase.DECODE)

    def test_test_plan_orders_operations_by_output_boundary(self):
        state = CognitiveRuntimeState.from_request(
            {
                "output_type": "CognitiveReasoning",
                "output_protocol": "CognitiveOutput",
                "context": {
                    "runtime_test_plan": [
                        {"after_output_tokens": 2, "mode": "append", "token_ids": [7, 8]},
                        {"after_output_tokens": 2, "mode": "transient_probe", "token_ids": [9]},
                        {"after_output_tokens": 4, "mode": "sequence_score", "token_ids": [10], "score_positions": [0]},
                    ]
                },
            }
        )
        self.assertEqual(state.output_type, "CognitiveReasoning")
        self.assertEqual(state.output_protocol, "CognitiveOutput")
        due = state.take_due_steps(2)
        self.assertEqual([step.mode for step in due], ["append"])
        self.assertEqual([step.operation_id for step in due], ["cog-0"])
        self.assertEqual([step.mode for step in state.take_due_steps(2)], ["transient_probe"])
        self.assertEqual([step.mode for step in state.take_due_steps(3)], [])
        self.assertEqual([step.mode for step in state.take_due_steps(4)], ["sequence_score"])

    def test_finalization_waits_until_plan_is_drained_and_boundary_is_reached(self):
        state = CognitiveRuntimeState.from_request(
            {
                "context": {
                    "runtime_test_plan": [
                        {"after_output_tokens": 2, "mode": "append", "token_ids": [1]}
                    ],
                    "final_after_output_tokens": 4,
                }
            }
        )
        self.assertFalse(state.should_finalize(10))
        state.take_due_steps(2)
        self.assertFalse(state.should_finalize(3))
        self.assertTrue(state.should_finalize(4))

    def test_rejects_decreasing_test_plan_boundaries(self):
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            CognitiveRuntimeState.from_request(
                {
                    "context": {
                        "runtime_test_plan": [
                            {"after_output_tokens": 4, "mode": "append", "token_ids": [1]},
                            {"after_output_tokens": 3, "mode": "transient_probe", "token_ids": [2]},
                        ]
                    }
                }
            )

    def test_cancel_request_is_idempotent_and_observable(self):
        state = CognitiveRuntimeState.from_request({"operation_id": "op-cancel"})
        state.request_cancel("test cancellation")
        state.request_cancel("repeated cancellation")
        self.assertTrue(state.cancel_requested.is_set())
        self.assertEqual(state.cancel_reason, "repeated cancellation")
        with self.assertRaisesRegex(RuntimeError, "repeated cancellation"):
            state.raise_if_cancelled()

    def test_cancel_plan_parses_target_phase_and_delay(self):
        state = CognitiveRuntimeState.from_request(
            {
                "context": {
                    "runtime_test_plan": [
                        {
                            "after_output_tokens": 1,
                            "mode": "append",
                            "token_ids": [1],
                            "cancel_at": "forward_in_flight",
                            "cancel_after_ms": 10,
                        }
                    ]
                }
            }
        )
        step = state.take_due_steps(1)[0]
        self.assertEqual(step.cancel_at, "forward_in_flight")
        self.assertEqual(step.cancel_after_ms, 10)

    def test_rejects_invalid_phase_transition(self):
        state = CognitiveRuntimeState.from_request({"operation_id": "op-2"})
        with self.assertRaisesRegex(RuntimeError, "invalid cognitive lifecycle"):
            state.transition(
                CognitiveReqPhase.PAUSED_FOR_MICRO_EXTEND,
                CognitiveReqPhase.MICRO_EXTEND_RUNNING,
            )
