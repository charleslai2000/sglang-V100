from types import SimpleNamespace

from sglang.srt.managers.scheduler import Scheduler


def test_pending_micro_extend_blocks_decode_without_mutating_owner_batch():
    req = SimpleNamespace(rid="pending-rid")
    batch = SimpleNamespace(reqs=[req], batch_size=lambda: 1)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.micro_extend_executor = SimpleNamespace(
        pending_cognitive={"pending-rid": object()}
    )

    assert scheduler.update_running_batch(batch) is None
    assert batch.reqs == [req]
