from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.cognitive_runtime import CognitiveOperationStep
from sglang.srt.managers.micro_extend import FatalMicroExtendResourceError
from sglang.srt.managers.micro_extend_scheduler import (
    SchedulerMicroExtendExecutor,
    _ExtendBatchGeometry,
    _raise_if_fatal_resource_error,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _geometry(*, batch_size=2, extend_lens=(3, 2), prefix_lens=(10, 20), starts=(0, 3), logprob_starts=(0, 0)):
    token_starts = []
    token_stops = []
    logprob_offsets = []
    logprob_counts = []
    token_cursor = 0
    logprob_cursor = 0
    for extend_len, logprob_start in zip(extend_lens, logprob_starts):
        token_starts.append(token_cursor)
        token_cursor += extend_len
        token_stops.append(token_cursor)
        logprob_offsets.append(logprob_cursor)
        count = extend_len - logprob_start
        logprob_counts.append(count)
        logprob_cursor += count
    return _ExtendBatchGeometry(
        batch_size=batch_size,
        token_starts=tuple(token_starts),
        token_stops=tuple(token_stops),
        logprob_offsets=tuple(logprob_offsets),
        logprob_counts=tuple(logprob_counts),
        total_input_logprobs=logprob_cursor,
        extend_lens=tuple(extend_lens),
        prefix_lens=tuple(prefix_lens),
        logprob_start_lens=tuple(logprob_starts),
    )


def test_slice_batch_result_uses_row_and_logprob_offsets():
    geometry = _geometry(
        extend_lens=(4, 3),
        starts=(0, 4),
        logprob_starts=(1, 2),
    )
    assert geometry.logprob_offsets == (0, 3)
    assert geometry.logprob_counts == (3, 1)
    assert geometry.total_input_logprobs == 4
    logits = LogitsProcessorOutput(
        next_token_logits=torch.arange(10, dtype=torch.float32).view(2, 5),
        next_token_logprobs=torch.tensor([-1.0, -2.0]),
        input_token_logprobs=torch.tensor([10.0, 11.0, 12.0, 20.0]),
    )
    result = GenerationBatchResult(logits_output=logits)

    sliced = SchedulerMicroExtendExecutor._slice_batch_result(result, geometry, 1)

    assert torch.equal(sliced.logits_output.next_token_logits, torch.tensor([[5.0, 6.0, 7.0, 8.0, 9.0]]))
    assert sliced.logits_output.next_token_logprobs.tolist() == [-2.0]
    assert sliced.logits_output.input_token_logprobs.tolist() == [20.0]


def test_slice_batch_result_rejects_guessed_single_row_layout():
    geometry = _geometry()
    logits = LogitsProcessorOutput(
        next_token_logits=torch.arange(5, dtype=torch.float32).view(1, 5),
        input_token_logprobs=torch.tensor([10.0, 11.0, 12.0, 20.0, 21.0]),
    )
    with pytest.raises(RuntimeError, match="next_token_logits row count mismatch"):
        SchedulerMicroExtendExecutor._slice_batch_result(
            GenerationBatchResult(logits_output=logits), geometry, 1
        )


def test_slice_batch_result_rejects_wrong_flat_logprob_length():
    geometry = _geometry()
    logits = LogitsProcessorOutput(
        next_token_logits=torch.arange(10, dtype=torch.float32).view(2, 5),
        input_token_logprobs=torch.tensor([10.0, 11.0, 20.0]),
    )
    with pytest.raises(RuntimeError, match="input_token_logprobs length mismatch"):
        SchedulerMicroExtendExecutor._slice_batch_result(
            GenerationBatchResult(logits_output=logits), geometry, 0
        )


def test_slice_forward_batch_uses_validated_geometry():
    batch_forward = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.tensor([1, 2, 3, 4, 5]),
        req_pool_indices=torch.tensor([4, 5]),
        seq_lens=torch.tensor([13, 23]),
        out_cache_loc=torch.tensor([100, 101, 102, 103, 104]),
        seq_lens_sum=36,
        req_pool_indices_cpu=torch.tensor([4, 5]),
        seq_lens_cpu=torch.tensor([13, 23]),
        orig_seq_lens=torch.tensor([13, 23]),
        positions=torch.tensor([10, 11, 12, 20, 21]),
        extend_num_tokens=5,
        extend_seq_lens=torch.tensor([3, 2], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([10, 20], dtype=torch.int32),
        extend_start_loc=torch.tensor([0, 3], dtype=torch.int64),
        extend_prefix_lens_cpu=[10, 20],
        extend_seq_lens_cpu=[3, 2],
        extend_logprob_start_lens_cpu=[1, 1],
        return_logprob=True,
        top_logprobs_nums=[0, 0],
        token_ids_logprobs=[None, None],
        rids=["r1", "r2"],
        lora_ids=[None, None],
        mm_inputs=[None, None],
    )
    schedule = SimpleNamespace(
        extend_lens=[3, 2],
        prefix_lens=[10, 20],
        seq_lens_cpu=torch.tensor([13, 23]),
    )
    geometry = SchedulerMicroExtendExecutor._compute_extend_geometry(
        batch_forward, schedule, 2
    )
    row = SimpleNamespace(
        req=SimpleNamespace(rid="r2"),
        sampling_state_batch=SimpleNamespace(sampling_info=object()),
    )

    sliced = SchedulerMicroExtendExecutor._slice_forward_batch(
        batch_forward, schedule, row, 1, geometry
    )

    assert sliced.batch_size == 1
    assert sliced.input_ids.tolist() == [4, 5]
    assert sliced.positions.tolist() == [20, 21]
    assert sliced.out_cache_loc.tolist() == [103, 104]
    assert sliced.req_pool_indices.tolist() == [5]
    assert sliced.seq_lens.tolist() == [23]
    assert sliced.seq_lens_sum == 23
    assert sliced.extend_seq_lens.tolist() == [2]
    assert sliced.extend_prefix_lens.tolist() == [20]
    assert sliced.extend_seq_lens_cpu == [2]
    assert sliced.extend_prefix_lens_cpu == [20]
    assert sliced.extend_logprob_start_lens_cpu == [1]
    assert sliced.extend_start_loc.tolist() == [0]
    assert sliced.extend_num_tokens == 2
    assert sliced.rids == ["r2"]


def test_slice_forward_batch_rejects_metadata_mismatch():
    batch_forward = SimpleNamespace(
        batch_size=2,
        extend_seq_lens_cpu=[3, 2],
        extend_prefix_lens_cpu=[10, 20],
        extend_logprob_start_lens_cpu=[0, 0],
        extend_seq_lens=torch.tensor([3, 2]),
        extend_prefix_lens=torch.tensor([10, 20]),
        extend_start_loc=torch.tensor([0, 4]),
        extend_num_tokens=5,
    )
    schedule = SimpleNamespace(
        extend_lens=[3, 2], prefix_lens=[10, 20], seq_lens_cpu=torch.tensor([13, 23])
    )
    with pytest.raises(RuntimeError, match="extend_start_loc mismatch"):
        SchedulerMicroExtendExecutor._compute_extend_geometry(batch_forward, schedule, 2)


def test_fatal_resource_error_escapes_scheduler_failure_handling():
    executor = object.__new__(SchedulerMicroExtendExecutor)
    req = SimpleNamespace(cognitive_runtime=object())
    error = FatalMicroExtendResourceError("row release failed")
    with pytest.raises(FatalMicroExtendResourceError):
        executor._fail(req, error)
    with pytest.raises(FatalMicroExtendResourceError):
        _raise_if_fatal_resource_error(ExceptionGroup("cleanup", [RuntimeError("outer"), error]))


def test_after_batch_result_does_not_swallow_fatal_resource_error():
    executor = object.__new__(SchedulerMicroExtendExecutor)
    executor.pending = {}
    executor.ready = {}
    executor._ready_sequence = 0
    executor._ready_dispatch_metadata = {}
    executor._pause = lambda _req, _batch: None
    step = CognitiveOperationStep(
        after_output_tokens=0,
        mode="transient_probe",
        token_ids=(1,),
        candidate_token_ids=(2,),
        operation_id="fatal-op",
    )
    runtime = SimpleNamespace(
        due_steps=lambda _count: [step],
        record=lambda _req, _event: None,
    )
    req = SimpleNamespace(
        rid="fatal-rid",
        cognitive_runtime=runtime,
        kv=SimpleNamespace(holds_kv=True),
        finished=lambda: False,
        output_ids=[],
    )
    batch = SimpleNamespace(
        reqs=[req],
        forward_mode=SimpleNamespace(is_decode=lambda: True),
    )
    error = FatalMicroExtendResourceError("row cleanup corrupt")

    def run_step(*_args):
        raise error

    executor._dispatch_ready = lambda source_batch: run_step(req, step, source_batch)
    with pytest.raises(FatalMicroExtendResourceError):
        executor.after_batch_result(batch)


def test_resolve_pending_does_not_swallow_fatal_resource_error():
    import threading

    executor = object.__new__(SchedulerMicroExtendExecutor)
    runtime = SimpleNamespace(cancel_requested=threading.Event())
    req = SimpleNamespace(
        rid="pending-rid",
        finished=lambda: False,
        kv=SimpleNamespace(holds_kv=True),
        cognitive_runtime=runtime,
    )
    tx = SimpleNamespace(
        req=req,
        step=SimpleNamespace(operation_id="pending-op"),
        decision_not_before=0.0,
    )
    executor.pending = {"pending-rid": tx}
    error = FatalMicroExtendResourceError("capacity cleanup corrupt")

    def decide(_transaction):
        raise error

    executor._decide = decide
    with pytest.raises(FatalMicroExtendResourceError):
        executor.resolve_pending()


def test_abort_request_retires_before_propagating_fatal_cleanup():
    executor = object.__new__(SchedulerMicroExtendExecutor)
    retired = []
    executor.pending = {"abort-rid": SimpleNamespace()}
    executor._retire_aborted_request = lambda req, **kwargs: retired.append(req.rid)
    error = FatalMicroExtendResourceError("row release corrupt")

    def discard(_transaction, _decision):
        raise error

    executor._discard = discard
    with pytest.raises(FatalMicroExtendResourceError):
        executor.abort_request(SimpleNamespace(rid="abort-rid"), message="abort")
    assert retired == ["abort-rid"]


def test_stage_timing_write_failure_does_not_skip_group_cleanup(monkeypatch, caplog):
    import logging

    from sglang.srt.managers.micro_extend_scheduler import _STAGE_TIMING_ENV

    monkeypatch.setenv(_STAGE_TIMING_ENV, "/dev/full")
    executor = object.__new__(SchedulerMicroExtendExecutor)
    executor.scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace())
    )
    original_error = RuntimeError("injected grouped prepare failure")
    executor._build_batch = lambda _reqs: (_ for _ in ()).throw(original_error)
    discarded = []

    def make_tx(index):
        tx = SimpleNamespace(state=SimpleNamespace(name="OPEN"))

        def discard():
            discarded.append(index)
            tx.state.name = "DISCARDED"

        tx.discard = discard
        return tx

    rows = [
        SimpleNamespace(
            operation={"operation_id": f"op-{i}"},
            req=SimpleNamespace(rid=f"rid-{i}", output_ids=[1]),
            temp_req=object(),
            span=SimpleNamespace(length=1),
            tx=make_tx(i),
            reservation=SimpleNamespace(),
            sampling_state_batch=None,
        )
        for i in range(2)
    ]

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError) as caught:
            executor._prepare_group(rows)

    assert caught.value is original_error
    assert discarded == [0, 1]
    assert "Failed to write Micro-Extend stage timing" in caplog.text
