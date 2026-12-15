from types import SimpleNamespace
import threading
from unittest.mock import patch

from sglang.srt.managers.micro_extend_scheduler import (
    ReadyMicroExtendOperation,
    SchedulerMicroExtendExecutor,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _request(rid, operation_id):
    step = SimpleNamespace(
        operation_id=operation_id,
        mode="transient_probe",
        score_kind=None,
        token_ids=(10,),
        score_positions=(),
        candidate_token_ids=(20,),
        inject_error=False,
        failure_point=None,
        cancel_at=None,
        cancel_after_ms=None,
    )
    runtime = SimpleNamespace(
        cancel_requested=threading.Event(),
        cancel_reason=None,
        phase=None,
        pending_operation=operation_id,
        record=lambda _req, _event: None,
        due_steps=lambda _count: (),
        take_due_steps=lambda _count: (),
    )
    req = SimpleNamespace(
        rid=rid,
        cognitive_runtime=runtime,
        kv=SimpleNamespace(kv_committed_len=4, holds_kv=True, req_pool_idx=1),
        origin_input_ids=[1, 2, 3, 4],
        output_ids=[5],
        finished=lambda: False,
    )
    return req, step


def _executor(ready, *, max_batch=8, max_wait=16, available=8, has_decode=True):
    executor = object.__new__(SchedulerMicroExtendExecutor)
    executor.scheduler = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(transaction_reserved_rows=8)
    )
    executor.pending = {}
    executor.ready = {}
    executor._ready_dispatch_metadata = {}
    for sequence, (req, step, waited) in enumerate(ready, start=1):
        executor.ready[req.rid] = ReadyMicroExtendOperation(
            req=req, step=step, ready_sequence=sequence, decode_boundary=sequence, waited_decode_steps=waited
        )
    executor._operation_group = SchedulerMicroExtendExecutor._operation_group
    executor._operation_for_step = lambda req, step: {
        "operation_id": step.operation_id,
        "mode": step.mode,
        "step": step,
        "token_ids": step.token_ids,
        "score_positions": step.score_positions,
        "candidate_token_ids": step.candidate_token_ids,
        **executor._ready_dispatch_metadata.get((req.rid, step.operation_id), {}),
    }
    executor._transaction_slots_available = lambda: available
    executor._has_executable_decode = lambda: has_decode
    executor._run_step = lambda req, step, source: executor.dispatched.append(
        ([(req, step)], source)
    )
    executor.dispatched = []

    def run_group(members, source_batch):
        executor.dispatched.append((members, source_batch))

    executor._run_group = run_group
    return executor, SimpleNamespace(
        max_micro_extend_batch_size=max_batch,
        micro_extend_max_wait_steps=max_wait,
    )


def test_decode_boundaries_enqueue_and_count_only_completed_decode_steps():
    req, step = _request("queued", "op-queued")
    step.after_output_tokens = 1
    req.output_ids = [5]
    req.cognitive_runtime.due_steps = lambda _count: (step,)
    executor, schedule = _executor([])
    executor.scheduler = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(transaction_reserved_rows=8),
        running_reqs=[req],
    )
    executor._pause = lambda _req, _batch: None
    executor._ready_sequence = 0
    executor._has_executable_decode = lambda: True
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        decode = SimpleNamespace(
            reqs=[req],
            forward_mode=SimpleNamespace(is_decode=lambda: True),
        )
        executor.after_batch_result(decode)
        assert executor.ready[req.rid].waited_decode_steps == 0
        assert executor.pending == {}
        assert executor._transaction_slots_available() == 8
        # A prefill/non-decode result is not a Decode Step for the wait bound.
        non_decode = SimpleNamespace(
            reqs=[],
            forward_mode=SimpleNamespace(is_decode=lambda: False),
        )
        executor.after_batch_result(non_decode)
        assert executor.ready[req.rid].waited_decode_steps == 0
        executor.after_batch_result(decode)
        assert executor.ready[req.rid].waited_decode_steps == 1


def test_dynamic_queue_waiting_for_full_batch_does_not_reserve_early():
    ready = [_request(f"rid{i}", f"op{i}") + (0,) for i in range(1, 8)]
    executor, schedule = _executor(ready, has_decode=True)
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
    assert executor.dispatched == []
    assert len(executor.ready) == 7


def test_dynamic_queue_dispatches_full_compatible_batch_immediately():
    ready = [_request(f"rid{i}", f"op{i}") + (0,) for i in range(1, 9)]
    executor, schedule = _executor(ready)
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch="decode-boundary")
    assert [len(group) for group, _ in executor.dispatched] == [8]
    assert executor.dispatched[0][1] == "decode-boundary"
    assert all(req.rid not in executor.ready for req, _ in executor.dispatched[0][0])
    assert all(not hasattr(req, "reservation") for req, _ in executor.dispatched[0][0])
    assert all(req.cognitive_runtime.phase is None for req, _ in executor.dispatched[0][0])


def test_dynamic_queue_dispatches_at_wait_limit_without_batch_of_one_override():
    first = _request("oldest", "op-oldest") + (15,)
    younger_req, younger_step = _request("younger", "op-younger")
    younger_step.mode = "append"
    younger_step.token_ids = (10, 11)
    younger = (younger_req, younger_step, 0)
    executor, schedule = _executor([first, younger], max_batch=8, has_decode=True)
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
    assert executor.dispatched == []
    executor.ready["oldest"].waited_decode_steps = 16
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
    groups = [members for members, _ in executor.dispatched]
    assert [req.rid for req, _ in groups[0]] == ["oldest"]
    assert executor.dispatched[0][0][0][0].rid == "oldest"


def test_resolve_pending_dispatches_due_ready_before_next_decode():
    req, step = _request("overdue", "op-overdue")
    executor, schedule = _executor([(req, step, 16)], max_batch=8, has_decode=True)
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor.resolve_pending()
    assert [len(group) for group, _ in executor.dispatched] == [1]


def test_dynamic_queue_dispatches_partial_group_when_decode_is_blocked():
    ready = [_request(f"rid{i}", f"op{i}") + (2,) for i in range(1, 4)]
    executor, schedule = _executor(ready, has_decode=False)
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
    assert [len(group) for group, _ in executor.dispatched] == [3]


def test_same_step_control_never_combines_different_decode_boundaries():
    from sglang.srt.environ import envs

    first = _request("same1", "op-same1") + (0,)
    second = _request("same2", "op-same2") + (0,)
    third = _request("later", "op-later") + (0,)
    executor, schedule = _executor([first, second, third], max_batch=8)
    executor.ready["same2"].decode_boundary = executor.ready["same1"].decode_boundary
    with envs.SGLANG_TEST_MICRO_EXTEND_SAME_STEP.override(True):
        with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
            executor._dispatch_ready(source_batch="test")
    groups = [members for members, _ in executor.dispatched]
    assert [len(group) for group in groups] == [2, 1]
    assert {req.rid for req, _ in groups[0]} == {"same1", "same2"}
    assert {req.rid for req, _ in groups[1]} == {"later"}


def test_dynamic_queue_respects_remaining_transaction_quota():
    ready = [_request(f"rid{i}", f"op{i}") + (0,) for i in range(1, 9)]
    executor, schedule = _executor(ready, available=3, has_decode=True)
    used = 0

    def slots_available():
        return 3 - used

    def reserve_group(members, source_batch):
        nonlocal used
        used += len(members)
        executor.dispatched.append((members, source_batch))

    executor._transaction_slots_available = slots_available
    executor._run_group = reserve_group
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
    assert [len(group) for group, _ in executor.dispatched] == [3]
    assert used == 3
    assert len(executor.ready) == 5


def test_equal_resource_peak_refreshes_snapshot_for_later_run():
    executor = object.__new__(SchedulerMicroExtendExecutor)

    class Allocator:
        size = 64

        def available_size(self):
            return 63

    class KVAllocator:
        def available_size(self):
            return 100

        def full_available_size(self):
            return 90

        def swa_available_size(self):
            return 10

    pool = SimpleNamespace(
        _transaction_capacity_in_use=1,
        _transaction_rows_in_use=1,
        size=32,
        _alloc_size=41,
        mamba_allocator=Allocator(),
        available_size=lambda: 39,
    )
    executor.scheduler = SimpleNamespace(
        running_reqs=[], req_to_token_pool=pool,
        token_to_kv_pool_allocator=KVAllocator(),
    )
    executor.paused = []
    executor._resource_peak = {
        "formal_requests": 0,
        "transaction_capacity": 0,
        "transaction_req_rows": 0,
        "transaction_state_slots": 0,
    }
    with patch(
        "sglang.srt.managers.micro_extend_scheduler.time.monotonic",
        side_effect=[10.0, 20.0],
    ):
        executor._sample_resource_peak(1)
        executor._sample_resource_peak(1)
    assert executor._resource_peak_snapshot["sampled_monotonic"] == 20.0
