import pytest
from xgrammar import Grammar

from sglang.srt.entrypoints.operation_protocol import (
    FrameInput,
    OperationExecuteRequest,
    build_grammar,
    parse_and_validate,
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
    assert 'retract_section ::= nl "    [Retract] " ref' in grammar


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
