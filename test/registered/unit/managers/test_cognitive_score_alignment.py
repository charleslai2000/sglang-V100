import pytest

from sglang.srt.managers.micro_extend_scheduler import sequence_score_rows


def test_sequence_score_maps_target_positions_to_preceding_causal_rows():
    # Pending token is row 0; token A is row 1; token B is row 2.
    assert sequence_score_rows(prefix=10, span_stop=13, score_positions=(11, 12)) == [0, 1]


def test_sequence_score_excludes_unpredicted_final_position():
    with pytest.raises(ValueError, match="not a scored target"):
        sequence_score_rows(prefix=10, span_stop=13, score_positions=(13,))


def test_sequence_score_rejects_cached_prefix_positions():
    with pytest.raises(ValueError, match="not a scored target"):
        sequence_score_rows(prefix=10, span_stop=13, score_positions=(10,))
