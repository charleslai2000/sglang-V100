from sglang.srt.managers.io_struct import (
    MicroExtendControlReqInput,
    MicroExtendReqInput,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)


def test_micro_extend_controls_use_work_broadcast():
    controls = [
        MicroExtendReqInput(rid="r1", operation_id="op1", mode="append"),
        MicroExtendControlReqInput(rid="r2", operation_id="op2", mode="append"),
    ]
    other_control = object()
    work, control = SchedulerRequestReceiver._split_work_and_control_reqs(
        None, [other_control, *controls]
    )
    assert work == controls
    assert control == [other_control]
