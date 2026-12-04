from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import pytest
import torch

from sglang.srt.managers.micro_extend import (
    MicroExtendMode,
    MicroExtendTransaction,
    RequestTokenCursor,
    TemporaryKVReservation,
    TransactionState,
    gather_sequence_scores,
)


def test_cursor_tracks_sampled_pending_token_separately():
    cursor = RequestTokenCursor((10, 11, 12, 13), forward_computed_len=3)
    assert cursor.pending_token_count == 1
    candidate, span = cursor.plan(append_token_ids=(14, 15))
    assert candidate == (10, 11, 12, 13, 14, 15)
    assert (span.start, span.stop, span.length) == (3, 6, 3)


def test_transient_probe_releases_resources_in_reverse_order():
    cursor = RequestTokenCursor((1, 2, 3), forward_computed_len=2)
    tx = MicroExtendTransaction.begin(
        MicroExtendMode.TRANSIENT_PROBE, cursor, append_token_ids=(4,)
    )
    events = []
    tx.own(lambda: events.append("first"))
    tx.own(lambda: events.append("second"))
    tx.discard()
    assert events == ["second", "first"]
    assert tx.state is TransactionState.DISCARDED
    with pytest.raises(RuntimeError):
        tx.discard()


def test_append_commit_promotes_and_transfers_owned_resources():
    cursor = RequestTokenCursor((1, 2), forward_computed_len=2)
    tx = MicroExtendTransaction.begin(
        MicroExtendMode.APPEND, cursor, append_token_ids=(3,)
    )
    releases = []
    tx.own(lambda: releases.append(True))
    promoted = []
    tx.commit(lambda tokens, span: promoted.append((tokens, span)))
    assert promoted == [((1, 2, 3), type(tx.forward_span)(2, 3))]
    assert not releases
    assert tx.state is TransactionState.COMMITTED


def test_commit_failure_discards_owned_resources():
    tx = MicroExtendTransaction.begin(
        MicroExtendMode.APPEND,
        RequestTokenCursor((1,), forward_computed_len=1),
        append_token_ids=(2,),
    )
    releases = []
    tx.own(lambda: releases.append("released"))
    with pytest.raises(ValueError, match="promote failed"):
        tx.commit(lambda *_: (_ for _ in ()).throw(ValueError("promote failed")))
    assert releases == ["released"]
    assert tx.state is TransactionState.DISCARDED


def test_sequence_score_positions_are_absolute_and_checked():
    tx = MicroExtendTransaction.begin(
        MicroExtendMode.SEQUENCE_SCORE,
        RequestTokenCursor((1, 2, 3), forward_computed_len=3),
        score_positions=(0, 2),
    )
    assert tx.forward_token_ids == ()
    assert gather_sequence_scores((-0.1, -0.2, -0.3), tx.score_positions) == (
        -0.1,
        -0.3,
    )
    with pytest.raises(ValueError, match="outside"):
        gather_sequence_scores((-0.1,), (1,))


def test_temporary_reservation_releases_resources_once():
    class Allocator:
        def __init__(self):
            self.freed = []

        def free(self, indices):
            self.freed.append(indices)

    class ReqPool:
        def __init__(self):
            self.freed_rows = []
            self.mamba_allocator = self

        def free_rows(self, rows):
            self.freed_rows.append(rows)

    allocator = Allocator()
    req_pool = ReqPool()
    kv = torch.tensor([1], dtype=torch.int64)
    reservation = TemporaryKVReservation(
        req_pool_index=4,
        allocated_indices=kv,
        allocator=allocator,
        req_to_token_pool=req_pool,
    )
    reservation.release()
    assert allocator.freed == [kv]
    assert req_pool.freed_rows == [[4]]
    with pytest.raises(RuntimeError, match="already released"):
        reservation.release()


def test_invalid_transaction_modes_and_positions_are_rejected():
    cursor = RequestTokenCursor((1, 2), forward_computed_len=1)
    with pytest.raises(ValueError, match="requires at least"):
        MicroExtendTransaction.begin(MicroExtendMode.APPEND, cursor)
    with pytest.raises(ValueError, match="only for SequenceScore"):
        MicroExtendTransaction.begin(
            MicroExtendMode.TRANSIENT_PROBE, cursor, score_positions=(0,)
        )
    with pytest.raises(ValueError, match="outside"):
        MicroExtendTransaction.begin(
            MicroExtendMode.SEQUENCE_SCORE, cursor, score_positions=(2,)
        )
