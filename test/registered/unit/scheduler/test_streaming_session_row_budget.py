"""Streaming-session turns must not be blocked by their own held rows.

A streaming session keeps its ``ReqKvInfo`` row from the first turn until it
closes, and every later turn borrows that row instead of allocating a new one.
The prefill admission check used to look only at ``available_size()``, so with N
sessions at ``max_running_requests == N`` every row was held by a session and the
next turn was never scheduled: the request sat in the waiting queue forever while
``num_running_reqs`` and ``num_queue_reqs`` stayed 0 (observed on LFM3, b32,
32 streaming sessions, 16K contexts).

These tests pin the two halves of the accounting:

* ``Scheduler._waiting_held_rows`` counts only requests that will borrow a record;
* ``Scheduler.get_num_allocatable_reqs`` returns 0 with no free row and no held
  rows, and >= 1 once the waiting borrowers are counted.
"""

from types import SimpleNamespace
from unittest import mock

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler import Scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _SessionCache:
    """Stands in for UnifiedRadixCache.session (StreamingSession)."""

    def __init__(self, lends):
        self._lends = lends

    def will_lend_record(self, req):
        return req.rid in self._lends


def _req(rid):
    return SimpleNamespace(rid=rid, kv=SimpleNamespace(holds_kv=False))


def _scheduler(tree_cache, waiting=None, available_rows=0):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.tree_cache = tree_cache
    scheduler.waiting_queue = waiting or []
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.beam_coordinator = SimpleNamespace(
        pending_member_rows=lambda batch: 0
    )
    scheduler.req_to_token_pool = SimpleNamespace(
        available_size=lambda: available_rows
    )
    return scheduler


# get_num_allocatable_reqs reads the parallel config, which a bare unit test has
# not published; only the pipeline-parallel bound matters here.
_PARALLEL = SimpleNamespace(pp_max_micro_batch_size=32, pp_size=1)


class TestStreamingSessionRowBudget(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.object(
            scheduler_module, "get_parallel", lambda: _PARALLEL
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_no_session_cache_counts_nothing(self):
        cache = SimpleNamespace()  # plain radix cache: no .session attribute
        waiting = [_req("a"), _req("b")]
        scheduler = _scheduler(cache, waiting)
        self.assertEqual(scheduler._waiting_held_rows(), 0)

    def test_counts_only_borrowers(self):
        cache = SimpleNamespace(session=_SessionCache({"a", "c"}))
        waiting = [_req("a"), _req("b"), _req("c")]
        scheduler = _scheduler(cache, waiting)
        self.assertEqual(scheduler._waiting_held_rows(), 2)

    def test_full_row_pool_blocks_without_borrowers(self):
        cache = SimpleNamespace()  # no streaming sessions
        scheduler = _scheduler(cache, [_req("a")], available_rows=0)
        self.assertEqual(
            scheduler.get_num_allocatable_reqs(
                0,
                running_batch=scheduler.running_batch,
                num_held_rows=scheduler._waiting_held_rows(),
            ),
            0,
        )

    def test_borrower_is_admitted_with_no_free_row(self):
        cache = SimpleNamespace(session=_SessionCache({"a"}))
        scheduler = _scheduler(cache, [_req("a")], available_rows=0)
        self.assertGreaterEqual(
            scheduler.get_num_allocatable_reqs(
                0,
                running_batch=scheduler.running_batch,
                num_held_rows=scheduler._waiting_held_rows(),
            ),
            1,
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
