import pytest
from xgrammar import Grammar
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.entrypoints.operation_protocol import (
    FrameInput,
    OperationExecuteRequest,
    build_grammar,
    parse_and_validate,
    CognitiveTokenBoundaryTracker,
)


def request(output_type="CognitiveReasoning", **kwargs):
    defaults = dict(
        operation_id="FR-301",
        context={"operation": {"next_refs": ["FR-302", "FR-303"]}},
        output_type=output_type,
        root_frame_type=output_type,
        allowed_frame_types=["Infon", "Observation", "Inference", "Question"],
        frames=[
            FrameInput(ref="FR-201", type="Observation", elements={}),
            FrameInput(ref="FR-302", type="CognitiveOperation", elements={}),
            FrameInput(ref="FR-303", type="CognitiveOperation", elements={}),
        ],
        candidate_frames=["FR-201"],
    )
    defaults.update(kwargs)
    return OperationExecuteRequest(**defaults)


def test_reasoning_grammar_compiles_and_specializes_candidates_and_transitions():
    req = request()
    grammar = build_grammar(req)
    Grammar.from_ebnf(grammar)
    assert 'candidate_ref ::= "FR-201"' in grammar
    assert 'next_ref ::= "FR-302" | "FR-303"' in grammar
    assert "CognitiveOutcomes" not in grammar


def test_outcomes_grammar_compiles_and_constrains_cognition_types():
    req = request(
        output_type="CognitiveOutcomes",
        root_frame_type="CognitiveOutcomes",
        context={},
        candidate_frames=[],
        frames=[],
    )
    grammar = build_grammar(req)
    Grammar.from_ebnf(grammar)
    assert 'frame_type ::= "Inference" | "Observation" | "Question"' in grammar
    assert "CognitiveReasoning" not in grammar


def test_parse_reasoning_and_reject_recall_transition_conflict():
    req = request()
    valid = (
        "[FR-N1 | CognitiveReasoning]\n"
        "    [Reasoning]\n"
        "        [FR-N2 | Infon] FR-201 reports value 12.\n"
        "    [Transition] FR-302, FR-303"
    )
    parsed = parse_and_validate(valid, req)
    assert parsed["elements"]["Transition"] == ["FR-302", "FR-303"]
    conflict = valid.replace("    [Transition] FR-302, FR-303", '    [Recall] Schema, "meaning"\n    [Transition] FR-302')
    with pytest.raises(ValueError, match="cannot be combined"):
        parse_and_validate(conflict, req)


def test_parser_rejects_unknown_candidate_wrong_root_duplicate_newref_and_truncation():
    req = request()
    prefix = "[FR-N1 | CognitiveReasoning]\n    [Select] "
    for output in [
        prefix + "FR-999",
        "[FR-N1 | CognitiveOutcomes]\n    [Retract] FR-201",
        "[FR-N1 | CognitiveReasoning]\n    [Reasoning]\n        [FR-N2 | Infon] one\n        [FR-N2 | Infon] two",
        "[FR-N1 | CognitiveReasoning]\n    [Reasoning]",
    ]:
        with pytest.raises(ValueError):
            parse_and_validate(output, req)


def test_schema_grammar_bounds_retract_refs_and_has_holder_category_scope():
    req = request(
        output_type="CognitiveOutcomes",
        root_frame_type="CognitiveOutcomes",
        context={},
        candidate_frames=[],
        frames=[FrameInput(ref="FR-201", type="Observation", elements={})],
        allowed_frame_types=["Observation", "Inference", "Attitude"],
    )
    grammar = build_grammar(req, include_schema_constraints=True)
    Grammar.from_ebnf(grammar)
    assert '"[Holder] "' not in grammar  # Holder is ReadOnly in system-01.
    assert '"[Category] "' in grammar
    assert '"[Target] "' in grammar
    assert '"[Scoped] "' in grammar
    assert 'retract_section ::= "    [Retract] " ref' in grammar


def test_parser_rejects_repeated_or_non_cognition_retract_references():
    req = request(
        output_type="CognitiveOutcomes",
        root_frame_type="CognitiveOutcomes",
        context={},
        candidate_frames=[],
        frames=[FrameInput(ref="FR-201", type="Observation", elements={}), FrameInput(ref="FR-302", type="CognitiveOperation", elements={})],
        allowed_frame_types=["Observation"],
    )
    with pytest.raises(ValueError, match="unique"):
        parse_and_validate("[FR-N1 | CognitiveOutcomes]\n    [Retract] FR-201, FR-201", req)
    with pytest.raises(ValueError, match="existing Cognition"):
        parse_and_validate("[FR-N1 | CognitiveOutcomes]\n    [Retract] FR-302", req)


def test_grammar_acceptance_matches_output_type_and_operation_next_set():
    reasoning_req = request(
        context={"operation": {"next_refs": ["FR-222", "FR-225"]}},
        frames=[
            FrameInput(ref="FR-201", type="Observation", elements={}),
            FrameInput(ref="FR-222", type="CognitiveOperation", elements={}),
            FrameInput(ref="FR-225", type="CognitiveOperation", elements={}),
        ],
        candidate_frames=["FR-201"],
    )
    grammar = build_grammar(reasoning_req, include_schema_constraints=True)
    valid = "[FR-N1 | CognitiveReasoning]\n    [Reasoning]\n        [FR-N2 | Infon] Preliminary overview.\n    [Transition] FR-222, FR-225"
    invalid_next = "[FR-N1 | CognitiveReasoning]\n    [Reasoning]\n        [FR-N2 | Infon] Preliminary overview.\n    [Transition] FR-303"
    invalid_root = "[FR-N1 | CognitiveOutcomes]\n    [Retract] FR-201"
    assert _is_grammar_accept_string(grammar, valid)
    assert not _is_grammar_accept_string(grammar, invalid_next)
    assert not _is_grammar_accept_string(grammar, invalid_root)
    assert parse_and_validate(valid, reasoning_req)["elements"]["Transition"] == ["FR-222", "FR-225"]
    with pytest.raises(ValueError):
        parse_and_validate(invalid_next, reasoning_req)


def test_grammar_does_not_invent_frame_refs_when_context_is_empty():
    req = request(
        output_type="CognitiveOutcomes",
        root_frame_type="CognitiveOutcomes",
        context={},
        frames=[],
        candidate_frames=[],
        allowed_frame_types=["Observation"],
    )
    grammar = build_grammar(req, include_schema_constraints=True)
    Grammar.from_ebnf(grammar)
    assert "FR-0" not in grammar
    assert not _is_grammar_accept_string(grammar, "[FR-N1 | CognitiveOutcomes]\n    [Retract] FR-1")


def test_parser_handles_formal_nested_provenance_and_fenced_statement():
    req = request(
        output_type="CognitiveOutcomes",
        root_frame_type="CognitiveOutcomes",
        context={},
        candidate_frames=[],
        frames=[FrameInput(ref="FR-201", type="Observation", elements={})],
        allowed_frame_types=["Observation", "Inference"],
    )
    output = (
        "[FR-N1 | CognitiveOutcomes]\n"
        "    [Cognitions]\n"
        "        [FR-N2 | Observation] A supported observation.\n"
        "            [Provenance | Origin, High, FR-201]\n"
        "\n"
        "        [FR-N3 | Inference]\n"
        "            ```markdown\n"
        "            First line.\n"
        "            Second line.\n"
        "            ```\n"
        "            [Provenance | Support, Medium, FR-N2]"
    )
    parsed = parse_and_validate(output, req)
    assert parsed["new_frames"][0]["provenances"] == [
        {"relation": "Origin", "confidence": "High", "source": "FR-201"}
    ]
    assert parsed["new_frames"][1]["statement"] == "First line.\nSecond line."
    assert parsed["new_frames"][1]["provenances"][0]["source"] == "FR-N2"


def test_tracker_maps_boundaries_to_actual_incremental_token_prefixes():
    class Tokenizer:
        pieces = {1: "[FR-N1 | ", 2: "CognitiveReasoning]\n    [Reason", 3: "ing]\n"}

        def decode(self, token_ids, **kwargs):
            return "".join(self.pieces[token] for token in token_ids)

    tracker = CognitiveTokenBoundaryTracker(Tokenizer(), request())
    for token_id in (1, 2, 3):
        tracker.accept_token(token_id)
    header = next(b for b in tracker.token_boundaries if b["kind"] == "frame_header")
    element = next(b for b in tracker.token_boundaries if b.get("marker") == "[Reasoning]")
    assert header["token_start"] == 0 and header["token_end"] == 1
    assert element["token_start"] == 1 and element["token_end"] == 2
    assert tracker.token_ids == [1, 2, 3]


def test_parser_rejects_readonly_and_untyped_reference():
    req = request(
        output_type="CognitiveOutcomes",
        root_frame_type="CognitiveOutcomes",
        context={},
        frames=[FrameInput(ref="FR-201", type="Agent", elements={})],
        candidate_frames=[],
        allowed_frame_types=["Attitude", "Inference"],
    )
    invalid = "[FR-N1 | CognitiveOutcomes]\n    [Attitudes]\n        [FR-N2 | Attitude]\n            [Category] Belief\n            [Target] FR-201\n            [Scoped] true"
    with pytest.raises(ValueError, match="reference type mismatch"):
        parse_and_validate(invalid, req)
