from types import SimpleNamespace
import math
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


def test_verify_extend_does_not_rebuild_unconsumed_penalty_history():
    from sglang.srt.managers.micro_extend import MicroExtendMode

    class UnconsumedPenalizers(dict):
        def items(self):
            raise AssertionError("transient verify must not replay sampler history")

    info = SimpleNamespace(
        penalizer_orchestrator=SimpleNamespace(
            penalizers=UnconsumedPenalizers()
        )
    )
    batch = SimpleNamespace(
        model_config=SimpleNamespace(vocab_size=64),
    )
    with patch(
        "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.from_schedule_batch",
        return_value=info,
    ):
        for mode in (
            MicroExtendMode.TRANSIENT_PROBE.value,
            MicroExtendMode.SEQUENCE_SCORE.value,
            MicroExtendMode.APPEND.value,
        ):
            row = SimpleNamespace(
                operation={"mode": mode},
                req=SimpleNamespace(output_ids=list(range(4096))),
            )
            result = SchedulerMicroExtendExecutor._build_sampling_info(batch, [row])
            assert result is info


def test_penalty_history_uses_native_path_when_repetition_is_unprepared():
    import torch

    class FakePenalizer:
        def __init__(self, prepared):
            self.prepared = prepared

        def is_prepared(self):
            return self.prepared

    repetition_type = type("BatchedRepetitionPenalizer", (), {})
    cases = (
        "BatchedFrequencyPenalizer",
        "BatchedPresencePenalizer",
        "BatchedMinNewTokensPenalizer",
    )
    for active_name in cases:
        repetition = FakePenalizer(False)
        active = FakePenalizer(True)
        observed = []
        orchestrator = SimpleNamespace(
            is_required=True,
            penalizers={repetition_type: repetition, type(active_name, (), {}): active},
            cumulate_output_tokens=lambda ids: observed.extend(ids.tolist()),
        )
        info = SimpleNamespace(
            penalizer_orchestrator=orchestrator,
            temperatures=torch.empty(0, device="cpu"),
        )
        SchedulerMicroExtendExecutor._cumulate_penalty_tokens(
            info, (7, 7, 11), repetition_penalty=1.0
        )
        assert observed == [7, 7, 11]
        assert not hasattr(repetition, "repetition_penalties")


def test_repetition_only_history_batch_matches_native_token_accumulation():
    import torch

    class FakeRepetition:
        def __init__(self):
            self.repetition_penalties = torch.tensor([[1.25]])
            self.cumulated_repetition_penalties = torch.ones((1, 16))
            self._micro_extend_history_tokens = None

        def is_prepared(self):
            return True

    repetition_type = type("BatchedRepetitionPenalizer", (), {})
    repetition = FakeRepetition()
    orchestrator = SimpleNamespace(
        is_required=True,
        penalizers={repetition_type: repetition},
        cumulate_output_tokens=lambda _ids: (_ for _ in ()).throw(
            AssertionError("repetition fast path should use one batched scatter")
        ),
    )
    info = SimpleNamespace(
        penalizer_orchestrator=orchestrator,
        temperatures=torch.empty(0, device="cpu"),
    )
    history = (4, 4, 9, 4)
    native = torch.ones((1, 16))
    for token_id in history:
        native[:, token_id] = 1.25
    SchedulerMicroExtendExecutor._cumulate_penalty_tokens(
        info, history, repetition_penalty=1.25
    )
    assert torch.equal(repetition.cumulated_repetition_penalties, native)
    assert repetition._micro_extend_history_tokens == {4, 9}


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


def test_resolve_pending_batches_only_contiguous_same_forward_resumes():
    executor, _ = _executor([])
    transactions = []
    for index, forward_id in enumerate(("fwd-a", "fwd-a", "fwd-b", "fwd-a")):
        req, step = _request(f"rid-{index}", f"op-{index}")
        req.sampling_params = SimpleNamespace(repetition_penalty=1.1)
        req.finished = lambda: False
        transaction = SimpleNamespace(
            req=req,
            step=step,
            operation={
                "_execution_batch_id": forward_id,
                "mode": "transient_probe",
            },
            decision_not_before=0.0,
        )
        transactions.append(transaction)
    executor.pending = {str(index): item for index, item in enumerate(transactions)}
    executor.ready = {}
    executor._resume_profile = None
    executor._batch_probe_resume_fallback_reason = lambda _transaction: None
    executor._decide = lambda transaction, *, defer_resume: {
        "transaction": transaction,
        "req": transaction.req,
        "pending_token": 5,
        "expected_repetition_state": None,
    }
    resume_groups = []
    executor._resume_probe_group = lambda items: resume_groups.append(
        [item["transaction"].step.operation_id for item in items]
    )
    executor._dispatch_ready = lambda source_batch: None

    executor.resolve_pending()

    assert resume_groups == [["op-0", "op-1"], ["op-2"], ["op-3"]]


def test_resolve_pending_failure_aborts_only_failed_member_and_resumes_peer():
    executor, _ = _executor([])
    transactions = []
    for index in range(2):
        req, step = _request(f"failure-peer-{index}", f"failure-peer-op-{index}")
        req.finished = lambda: False
        req.sampling_params = SimpleNamespace(repetition_penalty=1.1)
        transactions.append(
            SimpleNamespace(
                req=req,
                step=step,
                operation={
                    "_execution_batch_id": "shared-forward",
                    "mode": "transient_probe",
                },
                decision_not_before=0.0,
            )
        )
    executor.pending = {item.req.rid: item for item in transactions}
    executor.ready = {}
    executor._resume_profile = None
    executor._batch_probe_resume_fallback_reason = lambda _transaction: None

    def decide(transaction, *, defer_resume):
        assert defer_resume
        if transaction is transactions[0]:
            raise RuntimeError("injected single-member decision failure")
        return {
            "transaction": transaction,
            "req": transaction.req,
            "pending_token": 41,
            "expected_repetition_state": None,
        }

    executor._decide = decide
    aborted = []
    executor._abort_transaction = lambda transaction, _message, decision: aborted.append(
        (transaction.req.rid, decision)
    )
    resumed = []
    executor._resume_probe_group = lambda items: resumed.extend(
        item["req"].rid for item in items
    )
    executor._dispatch_ready = lambda source_batch: None

    executor.resolve_pending()

    assert aborted == [(transactions[0].req.rid, "failure")]
    assert resumed == [transactions[1].req.rid]


def test_batched_repetition_restore_matches_per_token_reference_with_duplicates():
    import torch
    from sglang.srt.sampling.penaltylib.repetition_penalty import (
        BatchedRepetitionPenalizer,
    )

    penalizer = object.__new__(BatchedRepetitionPenalizer)
    penalizer._is_prepared = True
    penalizer.repetition_penalties = torch.tensor([[1.1], [1.25]], dtype=torch.float32)
    penalizer.cumulated_repetition_penalties = torch.ones((2, 32), dtype=torch.float32)
    orchestrator = SimpleNamespace(
        vocab_size=32,
        penalizers={BatchedRepetitionPenalizer: penalizer},
    )
    reqs = [
        SimpleNamespace(output_ids=[4, 9, 4, 5]),
        SimpleNamespace(output_ids=[7, 7, 11]),
    ]
    expected = torch.ones((2, 32), dtype=torch.float32)
    for row, req in enumerate(reqs):
        for token_id in req.output_ids[:-1]:
            expected[row, token_id] = penalizer.repetition_penalties[row, 0]
    expected_rows = [expected[0].clone(), expected[1].clone()]

    SchedulerMicroExtendExecutor._restore_batched_repetition_history(
        orchestrator, reqs, expected_rows, device="cpu"
    )

    assert torch.equal(penalizer.cumulated_repetition_penalties, expected)
    assert math.isclose(
        penalizer.cumulated_repetition_penalties[0, 4].item(), 1.1, abs_tol=1e-7
    )
    assert math.isclose(
        penalizer.cumulated_repetition_penalties[1, 7].item(), 1.25, abs_tol=1e-7
    )


def test_batched_repetition_restore_rejects_other_prepared_penalizers():
    import pytest
    import torch
    from sglang.srt.sampling.penaltylib.repetition_penalty import (
        BatchedRepetitionPenalizer,
    )

    class BatchedPresencePenalizer:
        def is_prepared(self):
            return True

    penalizer = object.__new__(BatchedRepetitionPenalizer)
    penalizer._is_prepared = True
    penalizer.repetition_penalties = torch.ones((1, 1), dtype=torch.float32)
    penalizer.cumulated_repetition_penalties = torch.ones((1, 16), dtype=torch.float32)
    orchestrator = SimpleNamespace(
        vocab_size=16,
        penalizers={
            BatchedRepetitionPenalizer: penalizer,
            BatchedPresencePenalizer: BatchedPresencePenalizer(),
        },
    )
    with pytest.raises(RuntimeError, match="non-repetition penalizer"):
        SchedulerMicroExtendExecutor._restore_batched_repetition_history(
            orchestrator,
            [SimpleNamespace(output_ids=[1, 2])],
            [torch.ones((16,), dtype=torch.float32)],
            device="cpu",
        )


def test_batched_probe_resume_stashes_rows_and_merges_once(monkeypatch):
    from sglang.srt.managers import micro_extend_scheduler as module
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    class Batch:
        def __init__(self, reqs):
            self.reqs = reqs
            self.sampling_info = None
            self.multimodal_inputs = None

    class RunningBatch:
        def __init__(self):
            self.reqs = [SimpleNamespace(rid="already-running")]
            self.merge_calls = 0

        def is_empty(self):
            return not self.reqs

        def merge_batch(self, other):
            self.merge_calls += 1
            self.reqs.extend(other.reqs)

    reqs = []
    items = []
    for index in range(2):
        req, step = _request(f"batch-rid-{index}", f"batch-op-{index}")
        req.kv.req_pool_idx = 9 + index * 3
        req.kv.kv_committed_len = 12 + index
        req.kv.holds_kv = True
        req.multimodal_inputs = None
        req.finished = lambda: False
        req.cognitive_runtime.cancel_requested.clear()
        reqs.append(req)
        tx = SimpleNamespace(
            req=req,
            step=step,
            operation={
                "_execution_batch_id": "batch-forward",
                "mode": "transient_probe",
            },
            forward_batch=object(),
        )
        items.append(
            {
                "transaction": tx,
                "req": req,
                "pending_token": 40 + index,
                "expected_repetition_state": None,
            }
        )

    monkeypatch.setattr(
        ScheduleBatch,
        "init_new",
        classmethod(lambda cls, **kwargs: Batch(kwargs["reqs"])),
    )
    monkeypatch.setattr(
        SamplingBatchInfo,
        "from_schedule_batch",
        staticmethod(
            lambda batch, _vocab: SimpleNamespace(
                penalizer_orchestrator=SimpleNamespace(penalizers={}, vocab_size=64)
            )
        ),
    )
    moved = []
    monkeypatch.setattr(module, "move", lambda items, _dst: moved.extend(items))

    stashed = []

    class FutureMap:
        def stash(self, indices, payload):
            stashed.append((indices.clone(), payload.bonus_tokens.clone()))

    running_batch = RunningBatch()
    scheduler = SimpleNamespace(
        req_to_token_pool=object(),
        token_to_kv_pool_allocator=object(),
        tree_cache=object(),
        model_config=SimpleNamespace(vocab_size=64),
        enable_overlap=False,
        spec_algorithm=object(),
        device="cpu",
        running_batch=running_batch,
        running_reqs=[],
        future_map=FutureMap(),
    )
    executor = object.__new__(SchedulerMicroExtendExecutor)
    executor.scheduler = scheduler
    executor._resume_profile = None

    executor._resume_probe_group(items)

    assert running_batch.merge_calls == 1
    assert [req.rid for req in running_batch.reqs[1:]] == [req.rid for req in reqs]
    assert moved == reqs
    assert len(stashed) == 1
    indices, tokens = stashed[0]
    assert indices.tolist() == [9, 12]
    assert tokens.tolist() == [40, 41]


def test_batched_probe_resume_cancelled_member_does_not_block_peer(monkeypatch):
    import torch
    from sglang.srt.managers import micro_extend_scheduler as module
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    class Batch:
        def __init__(self, reqs):
            self.reqs = reqs
            self.sampling_info = None
            self.multimodal_inputs = None

    reqs, items = [], []
    for index in range(2):
        req, step = _request(f"cancel-peer-{index}", f"cancel-peer-op-{index}")
        req.kv.req_pool_idx = 6 + index * 5
        req.multimodal_inputs = None
        req.sampling_params = SimpleNamespace(repetition_penalty=1.1)
        req.cognitive_runtime.cancel_reason = "cancelled member"
        if index == 0:
            req.cognitive_runtime.cancel_requested.set()
        reqs.append(req)
        tx = SimpleNamespace(
            req=req,
            step=step,
            operation={
                "_execution_batch_id": "cancel-peer-forward",
                "mode": "transient_probe",
            },
            forward_batch=object(),
        )
        items.append(
            {
                "transaction": tx,
                "req": req,
                "pending_token": 40 + index,
                "expected_repetition_state": None,
            }
        )

    monkeypatch.setattr(
        ScheduleBatch,
        "init_new",
        classmethod(lambda cls, **kwargs: Batch(kwargs["reqs"])),
    )
    monkeypatch.setattr(
        SamplingBatchInfo,
        "from_schedule_batch",
        staticmethod(
            lambda _batch, _vocab: SimpleNamespace(
                penalizer_orchestrator=SimpleNamespace(penalizers={})
            )
        ),
    )

    class FutureMap:
        def __init__(self):
            self.calls = []

        def stash(self, indices, payload):
            self.calls.append((indices.clone(), payload.bonus_tokens.clone()))

    class EmptyRunningBatch:
        def is_empty(self):
            return True

        def merge_batch(self, _batch):
            raise AssertionError("empty running batch must adopt the Resume batch")

    future_map = FutureMap()
    scheduler = SimpleNamespace(
        req_to_token_pool=object(),
        token_to_kv_pool_allocator=object(),
        tree_cache=object(),
        model_config=SimpleNamespace(vocab_size=64),
        enable_overlap=False,
        spec_algorithm=object(),
        device="cpu",
        running_batch=EmptyRunningBatch(),
        running_reqs=[],
        future_map=future_map,
    )
    executor = object.__new__(SchedulerMicroExtendExecutor)
    executor.scheduler = scheduler
    executor._resume_profile = None
    aborted, moved = [], []
    executor._abort = lambda req, reason: aborted.append((req, reason))
    monkeypatch.setattr(module, "move", lambda values, _dst: moved.extend(values))

    executor._resume_probe_group(items)

    assert aborted == [(reqs[0], "cancelled member")]
    assert moved == [reqs[1]]
    assert scheduler.running_batch.reqs == [reqs[1]]
    assert len(future_map.calls) == 1
    indices, tokens = future_map.calls[0]
    assert indices.tolist() == [11]
    assert tokens.tolist() == [41]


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
    dispatch_reasons = []

    def slots_available():
        return 3 - used

    def reserve_group(members, source_batch):
        nonlocal used
        dispatch_reasons.extend(
            executor._ready_dispatch_metadata[(req.rid, step.operation_id)][
                "_dispatch_reason"
            ]
            for req, step in members
        )
        used += len(members)
        executor.dispatched.append((members, source_batch))

    executor._transaction_slots_available = slots_available
    executor._run_group = reserve_group
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
    assert [len(group) for group, _ in executor.dispatched] == [3]
    assert dispatch_reasons == ["capacity"] * 3
    assert used == 3
    assert len(executor.ready) == 5


def test_due_ready_capacity_waves_stop_before_another_decode_and_are_not_full():
    from sglang.srt.environ import envs

    entries = []
    for name, mode, count in (
        ("probe", "transient_probe", 7),
        ("append", "append", 7),
        ("score", "sequence_score", 7),
    ):
        for index in range(count):
            req, step = _request(f"{name}-{index}", f"{name}-op-{index}")
            step.mode = mode
            entries.append((req, step, 16))
    executor, schedule = _executor(entries, available=8)
    used = 0
    dispatches = []

    def slots_available():
        return 8 - used

    def run_group(members, _source):
        nonlocal used
        reasons = [
            executor._ready_dispatch_metadata[(req.rid, step.operation_id)][
                "_dispatch_reason"
            ]
            for req, step in members
        ]
        dispatches.append((members, reasons))
        used += len(members)

    def run_step(req, step, _source):
        nonlocal used
        reasons = [
            executor._ready_dispatch_metadata[(req.rid, step.operation_id)][
                "_dispatch_reason"
            ]
        ]
        dispatches.append(([(req, step)], reasons))
        used += 1

    executor._transaction_slots_available = slots_available
    executor._run_group = run_group
    executor._run_step = run_step
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
        assert [len(members) for members, _ in dispatches] == [7, 1]
        assert executor.has_due_ready_blocked_by_capacity()
        # Scheduler must return through Abort intake / pending resolution;
        # another completed Decode would make the remaining Ready entries late.
        used = 0  # The first eight operations have completed cleanup.
        executor._dispatch_ready(source_batch=None)
        assert [len(members) for members, _ in dispatches] == [7, 1, 6, 2]
        assert executor.has_due_ready_blocked_by_capacity()
        used = 0
        executor._dispatch_ready(source_batch=None)
    assert [len(members) for members, _ in dispatches] == [7, 1, 6, 2, 5]
    assert all(reason != "full" for _, reasons in dispatches for reason in reasons)
    assert not executor.ready


def test_due_ready_cancel_is_removed_before_capacity_gate():
    req, step = _request("cancelled", "cancel-op")
    req.cognitive_runtime.cancel_requested.set()
    executor, schedule = _executor([(req, step, 16)], available=0)
    executor._abort = lambda _req, _reason: None
    with patch("sglang.srt.runtime_context.get_schedule", return_value=schedule):
        executor._dispatch_ready(source_batch=None)
        assert not executor.has_due_ready_blocked_by_capacity()


def test_capacity_wait_is_bounded_by_next_pending_decision():
    executor, _ = _executor([])
    executor.pending = {
        "held": SimpleNamespace(decision_not_before=100.02),
        "ready": SimpleNamespace(decision_not_before=0.0),
    }
    with patch("sglang.srt.managers.micro_extend_scheduler.time.monotonic", return_value=100.0):
        with patch("sglang.srt.managers.micro_extend_scheduler.time.sleep") as sleep:
            executor.wait_for_pending_capacity()
    sleep.assert_called_once_with(0.01)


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
