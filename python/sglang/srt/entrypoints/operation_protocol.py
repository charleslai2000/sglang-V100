"""E065 CognitiveOutput protocol, request validation, grammar, and result parsing.

This is deliberately a small protocol implementation for FR-131/141/181/182,
not a general FrameType or schema compiler.
"""
from __future__ import annotations

import itertools
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROMPT_PATH = Path(__file__).resolve().parents[4] / "experiments/prompts/system-01.md"
PROMPT_VERSION = "system-01"
FRAME_REF = re.compile(r"FR-(N)?([1-9][0-9]*)\Z")
NEW_HEADER = re.compile(r"\[FR-N([1-9][0-9]*) \| ([A-Za-z][A-Za-z0-9]*)\](?: (.*))?\Z")
HEADER = re.compile(r"\[FR-([1-9][0-9]*) \| ([A-Za-z][A-Za-z0-9]*)\](?: (.*))?\Z")
ELEMENT = re.compile(r"\[([A-Za-z][A-Za-z0-9]*)\](?: (.*))?\Z")
PROVENANCE = re.compile(r"\[Provenance \| (Origin|Support|Contradict), (Low|Medium|High), (FR-(?:N)?[1-9][0-9]*)\]\Z")

# Only FrameTypes disclosed by system-01 and used in the CognitiveOutput roots.
ELEMENTS: dict[str, dict[str, tuple[str, int | None, str]]] = {
    "Infon": {"Statement": ("text", 1, "CreateOnly"), "Conditions": ("text", None, "CreateOnly"), "Supersedes": ("ref:Infon", None, "CreateOnly")},
    "Cognition": {"Statement": ("text", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "Observation": {"Statement": ("text", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "Inference": {"Statement": ("text", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "Assumption": {"Statement": ("text", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "Hypothesis": {"Statement": ("text", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "Question": {"Statement": ("text", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "Impasse": {"Statement": ("text", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "CognitiveConnection": {"Statement": ("text", 1, "CreateOnly"), "Kind": ("enum:Support|Conflict|Explanation|Comparison|Qualification|Alternatives|Other", 1, "CreateOnly"), "Supersedes": ("ref:Cognition", None, "CreateOnly")},
    "Attitude": {"Category": ("enum:Belief|Disbelief|Desire|Intention|Favor|Disfavor", 1, "CreateOnly"), "Target": ("ref:Cognition|Attitude", 1, "CreateOnly"), "Scoped": ("bool", 1, "CreateOnly")},
    "Agent": {}, "CognitiveTask": {}, "CognitiveOperation": {}, "Frame": {},
    "Situation": {"Brief": ("ref:Cognition", None, "CreateOnly"), "Salients": ("ref:Cognition", None, "CreateOnly"), "Episodes": ("ref:Frame", None, "CreateOnly")},
    "Episode": {}, "Entity": {}, "Event": {}, "Schema": {},
}
COGNITION_TYPES = {"Cognition", "Observation", "Inference", "Assumption", "Hypothesis", "Question", "Impasse", "CognitiveConnection"}


class FrameInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str
    type: str
    elements: dict[str, Any] = Field(default_factory=dict)


class OperationExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation_id: str = Field(min_length=1, max_length=256)
    context: dict[str, Any]
    output_type: Literal["CognitiveReasoning", "CognitiveOutcomes"]
    root_frame_type: Literal["CognitiveReasoning", "CognitiveOutcomes"]
    frames: list[FrameInput] = Field(default_factory=list)
    candidate_frames: list[str] = Field(default_factory=list)
    allowed_frame_types: list[str] = Field(default_factory=lambda: ["Infon", "Observation", "Inference", "Question"])
    max_new_tokens: int = Field(default=512, ge=128, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None
    constrained: bool = True

    @model_validator(mode="after")
    def validate_contract(self):
        if self.root_frame_type != self.output_type:
            raise ValueError("root_frame_type must match output_type; OutputType cannot be changed")
        known = set()
        for frame in self.frames:
            if not FRAME_REF.fullmatch(frame.ref):
                raise ValueError(f"invalid Frame reference: {frame.ref}")
            if frame.ref in known:
                raise ValueError(f"duplicate Frame reference: {frame.ref}")
            known.add(frame.ref)
            if frame.type not in ELEMENTS:
                raise ValueError(f"undisclosed FrameType: {frame.type}")
            validate_host_frame(frame)
        if len(self.candidate_frames) != len(set(self.candidate_frames)):
            raise ValueError("candidate_frames must be unique")
        operation = self.context.get("operation", {})
        for ref in operation.get("next_refs", []) if isinstance(operation, dict) else []:
            if ref not in known or next(f.type for f in self.frames if f.ref == ref) != "CognitiveOperation":
                raise ValueError(f"next_refs must reference disclosed CognitiveOperation Frames: {ref}")
        if any(ref not in known for ref in self.candidate_frames):
            raise ValueError("candidate_frames must reference a disclosed frame")
        if not self.allowed_frame_types or any(t not in ELEMENTS for t in self.allowed_frame_types):
            raise ValueError("allowed_frame_types contains an unsupported FrameType")
        return self


def validate_host_frame(frame: FrameInput) -> None:
    """Validate supplied host Elements against disclosed names and cardinality."""
    schema = ELEMENTS[frame.type]
    for name, raw in frame.elements.items():
        if name not in schema:
            raise ValueError(f"unknown {frame.type} Element: {name}")
        filler, cardinality, access = schema[name]
        if access in {"Hidden", "ReadOnly"}:
            raise ValueError(f"{access} Element cannot be supplied: {name}")
        values = raw if isinstance(raw, list) else [raw]
        if cardinality == 1 and len(values) != 1:
            raise ValueError(f"{frame.type}.{name} requires exactly one value")
        if filler.startswith("enum:") and any(v not in filler[5:].split("|") for v in values):
            raise ValueError(f"invalid {frame.type}.{name} enum value")
        if filler.startswith("ref:"):
            for value in values:
                if not isinstance(value, str) or not FRAME_REF.fullmatch(value):
                    raise ValueError(f"invalid {frame.type}.{name} Frame reference")


def system_prompt() -> tuple[str, str]:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode()).hexdigest()


def _ebnf_literal(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _refs_rule(refs: list[str]) -> str:
    if not refs:
        return 'ref ::= "FR-1"'
    return "ref ::= " + " | ".join(_ebnf_literal(r) for r in sorted(refs))


def _finite_list(item: str, separator: str, maximum: int) -> str:
    """EBNF alternatives for a bounded non-empty list (never an open-ended loop)."""
    return " | ".join(
        separator.join([item] * count) for count in range(1, maximum + 1)
    )


def _unique_section_sequences(sections: list[str], maximum: int) -> str:
    """All ordered, bounded, non-empty sequences without repeated Elements."""
    choices = []
    for count in range(1, min(maximum, len(sections)) + 1):
        choices.extend(
            " nl ".join(sequence)
            for sequence in itertools.permutations(sections, count)
        )
    return " | ".join(f"({choice})" for choice in choices)


def build_grammar(req: OperationExecuteRequest, *, include_schema_constraints: bool = False) -> str:
    """Build a request-specialized, bounded CognitiveOutput EBNF."""
    refs = sorted({f.ref for f in req.frames})
    new_refs = [f"FR-N{i}" for i in range(1, 65)]
    all_refs = refs + new_refs
    types = sorted(
        t for t in req.allowed_frame_types
        if req.output_type == "CognitiveReasoning" or t in COGNITION_TYPES or t == "Attitude"
    )
    if req.output_type == "CognitiveReasoning" and "Infon" not in types:
        types.append("Infon")
        types.sort()
    if not types:
        raise ValueError(f"no valid new FrameTypes for {req.output_type}")
    frame_type_rule = "frame_type ::= " + " | ".join(_ebnf_literal(t) for t in types)
    candidate_refs = sorted(req.candidate_frames)
    candidate_rule = (
        "candidate_ref ::= " + " | ".join(_ebnf_literal(r) for r in candidate_refs)
        if candidate_refs
        else 'candidate_ref ::= "FR-1"'
    )
    candidate_fillers_rule = (
        "candidate_fillers ::= " + " | ".join(_ebnf_literal(r) for r in candidate_refs)
        if candidate_refs
        else 'candidate_fillers ::= "FR-1"'
    )
    operation = req.context.get("operation", {})
    next_refs = operation.get("next_refs", []) if isinstance(operation, dict) else []
    next_refs = sorted(set(next_refs))
    next_rule = (
        "next_ref ::= " + " | ".join(_ebnf_literal(r) for r in next_refs)
        if next_refs
        else 'next_ref ::= "FR-1"'
    )
    transition_choices = " | ".join(
        '"[Transition] " ' + ' ", " '.join(_ebnf_literal(ref) for ref in combo)
        for count in range(1, len(next_refs) + 1)
        for combo in itertools.combinations(next_refs, count)
    )
    transition_section_choices = " | ".join(
        '"    [Transition] " ' + ' ", " '.join(_ebnf_literal(ref) for ref in combo)
        for count in range(1, len(next_refs) + 1)
        for combo in itertools.combinations(next_refs, count)
    )
    info_refs = sorted(f.ref for f in req.frames if f.type == "Infon")
    info_ref_rule = " | ".join(_ebnf_literal(ref) for ref in info_refs + new_refs) or '"FR-1"'
    new_infon_ref_rule = " | ".join(_ebnf_literal(f"FR-N{i}") for i in range(2, 65)) or '"FR-N2"'
    new_infon_ref_list_rule = "infon_ref_list ::= " + " | ".join(
        _ebnf_literal(f"FR-N{i}") for i in range(2, 65)
    )
    common = f'''digit ::= [0-9]
digits ::= digit+
text ::= [^\\n]+
unicode_char ::= [\\U00000020-\\U0000007E] | [\\U00000080-\\U000000FF] | [\\U00000100-\\U0000FFFF]
quoted ::= "\\\"" qchars "\\\""
qchars ::= (qchar | escape)*
qchar ::= [^"\\\\]
escape ::= "\\\\" ["\\\\/bfnrt] | "\\\\u" hex hex hex hex
hex ::= [0-9a-fA-F]
nl ::= "\\n"
ref ::= {" | ".join(_ebnf_literal(r) for r in refs) or '"FR-1"'}
new_ref ::= "FR-N" digits
any_ref ::= ref | new_ref
all_ref ::= ref | new_ref
{candidate_rule}
{candidate_fillers_rule}
{next_rule}
{frame_type_rule}
new_header ::= "[FR-N" digits " | " frame_type "]"
candidate_list ::= candidate_ref (", " candidate_ref)*
cue ::= quoted
'''
    if req.output_type == "CognitiveReasoning":
        body = r'''root ::= "[FR-N" digits " | CognitiveReasoning]" nl (reasoning | retract_section | recall_section | select_section | load_section | transition_section) (nl (reasoning | retract_section | recall_section | select_section | load_section | transition_section))*
reasoning ::= "    [Reasoning]" nl "        " infon (nl "        " infon)*
retract_section ::= "    [Retract] " infon_ref_list
infon_ref_list ::= infon_ref (", " infon_ref)*
infon_ref ::= INFO_REF_PLACEHOLDER
recall_section ::= "    " recall
select_section ::= "    " select
load_section ::= "    " load
transition_section ::= "    " transition
infon ::= "[FR-N" digits " | Infon] " text
recall ::= "[Recall] " recall_kind ", " cue
recall_kind ::= "Entity" | "Event" | "Schema"
select ::= "[Select] " candidate_ref (", " cue)?
load ::= "[Load] " ref (", " cue)?
transition ::= PLACEHOLDER_TRANSITION_CHOICES
'''
    else:
        cognition_types = sorted(t for t in types if t in COGNITION_TYPES)
        if not cognition_types:
            raise ValueError("CognitiveOutcomes requires a cognition FrameType")
        body = r'''root ::= "[FR-N" digits " | CognitiveOutcomes]" nl (cognitions | attitudes_section | provenances_section | retract_section) (nl (cognitions | attitudes_section | provenances_section | retract_section))*
cognitions ::= "    [Cognitions]" nl "        " cognition (nl "        " cognition)*
attitudes_section ::= "    [Attitudes]" nl "        " attitude (nl "        " attitude)*
provenances_section ::= "    [Provenances]" nl "        " provenance (nl "        " provenance)*
retract_section ::= "    [Retract] " ref_list
cognition ::= "[FR-N" digits " | " cognition_type "]" (" " text | nl "            " markdown) (nl "            " nested_provenance)*
cognition_type ::= COGNITION_TYPES_PLACEHOLDER
attitude ::= "[FR-N" digits " | Attitude]" nl "            " category nl "            " target nl "            " scoped
category ::= "[Category] " ("Belief" | "Disbelief" | "Desire" | "Intention" | "Favor" | "Disfavor")
target ::= "[Target] " cognition_ref
scoped ::= "[Scoped] " ("true" | "false")
cognition_ref ::= known_cognition_ref | "FR-N" digits
known_cognition_ref ::= ref
ref_list ::= ref (", " ref)*
provenance ::= "[Provenance | " relation ", " confidence ", " "FR-" digits "]"
nested_provenance ::= "[Provenance | " relation ", " confidence ", " "FR-" digits "]"
relation ::= "Origin" | "Support" | "Contradict"
confidence ::= "Low" | "Medium" | "High"
markdown ::= "```markdown" nl markdown_text nl "```"
markdown_text ::= [^`]+
'''
        body = body.replace("COGNITION_TYPES_PLACEHOLDER", " | ".join(_ebnf_literal(t) for t in cognition_types))
        body = body.replace('cognition_ref ::= known_cognition_ref | "FR-N" digits', 'cognition_ref ::= known_cognition_ref | "FR-N" digits')
    body = body.replace("PLACEHOLDER_TRANSITION_CHOICES", transition_choices or '"[Transition] " ref')
    body = body.replace('ref_list ::= "FR-1"', 'ref_list ::= ' + (" | ".join(_ebnf_literal(ref) for ref in refs) or '"FR-1"'))
    if req.output_type == "CognitiveOutcomes":
        target_refs = sorted({f.ref for f in req.frames if f.type in COGNITION_TYPES or f.type == "Attitude"})
        target_rule = "cognition_ref ::= " + " | ".join(_ebnf_literal(ref) for ref in target_refs) if target_refs else 'cognition_ref ::= "FR-1"'
        body = body.replace(
            "known_cognition_ref ::= ref",
            "known_cognition_ref ::= " + (" | ".join(_ebnf_literal(ref) for ref in target_refs) or '"FR-1"'),
        )
    grammar = common + body
    if req.output_type == "CognitiveOutcomes" and not refs:
        grammar = _replace_rule(grammar, "retract_section", '"    [Retract] " "FR-1"')
        grammar = _replace_rule(grammar, "ref_list", '"FR-1"')
        grammar = grammar.replace(" | retract_section", "")
    grammar = grammar.replace("INFO_REF_PLACEHOLDER", info_ref_rule)
    if req.output_type == "CognitiveReasoning":
        grammar = _replace_rule(grammar, "infon_ref", new_infon_ref_rule)
        grammar = _replace_rule(grammar, "infon_ref_list", new_infon_ref_list_rule.removeprefix("infon_ref_list ::= "))
    # Even the basic syntax tier is bounded: XGrammar must be able to reach an
    # accepting state within a finite document rather than repeat an unbounded list.
    grammar = _bound_output_lists(grammar, req, refs, candidate_refs)
    if req.output_type == "CognitiveReasoning":
        existing_infons = sorted(frame.ref for frame in req.frames if frame.type == "Infon")
        grammar = _replace_rule(
            grammar,
            "root",
            '"[FR-N" digits " | CognitiveReasoning]" nl '
            + ' (reasoning | select_section | recall_section | load_section | transition_section)'
            + ' (nl (reasoning | select_section | recall_section | load_section | transition_section))*'
            if not existing_infons
            else '"[FR-N" digits " | CognitiveReasoning]" nl '
            + ' (reasoning | retract_section | select_section | recall_section | load_section | transition_section)'
            + ' (nl (reasoning | retract_section | select_section | recall_section | load_section | transition_section))*',
        )
        if existing_infons:
            grammar = _replace_rule(grammar, "infon_ref", " | ".join(_ebnf_literal(ref) for ref in existing_infons))
            grammar = _replace_rule(grammar, "infon_ref_list", _finite_list("infon_ref", '", "', len(existing_infons)))
        else:
            # A CognitiveReasoning response may retract only disclosed, existing
            # Infons. With none available, disallow Retract rather than introduce
            # a fabricated placeholder that contradicts the exact prior Infon IDs.
            grammar = _replace_rule(grammar, "infon_ref", '"FR-1"')
            grammar = _replace_rule(grammar, "infon_ref_list", '"FR-1"')
            grammar = _replace_rule(grammar, "retract_section", '"    [Retract] " "FR-1"')
        if transition_section_choices:
            grammar = _replace_rule(grammar, "transition_section", transition_section_choices)
    return _add_schema_constraints(
        grammar, req, refs=refs, candidate_refs=candidate_refs,
        transition_choices=transition_choices,
    ) if include_schema_constraints else grammar


def _replace_rule(grammar: str, name: str, expression: str) -> str:
    return re.sub(rf"^{name} ::= .*?$", f"{name} ::= {expression}", grammar, flags=re.MULTILINE)


def _bound_output_lists(grammar: str, req: OperationExecuteRequest, refs: list[str], candidate_refs: list[str]) -> str:
    """Put a small document-level ceiling on syntactic lists for finite decoding."""
    max_items = max(1, min(8, req.max_new_tokens // 32))
    if req.output_type == "CognitiveReasoning":
        sections = [
            "reasoning", "recall_section", "select_section",
            "load_section", "transition_section",
        ]
        if any(frame.type == "Infon" for frame in req.frames):
            sections.append("retract_section")
        grammar = _replace_rule(
            grammar,
            "root",
            '"[FR-N" digits " | CognitiveReasoning]" nl '
            + _unique_section_sequences(sections, max_items),
        )
        grammar = _replace_rule(grammar, "text", 'unicode_char{1,96}')
        grammar = _replace_rule(grammar, "reasoning", '"    [Reasoning]" nl ' + _finite_list('"        " infon', " nl ", max_items))
        grammar = _replace_rule(grammar, "retract_section", '"    [Retract] " ' + _finite_list("infon_ref", '", "', max_items))
        grammar = _replace_rule(grammar, "select", _finite_list("candidate_ref", '", "', max_items))
    else:
        sections = ["cognitions", "attitudes_section", "provenances_section"]
        if refs:
            sections.append("retract_section")
        grammar = _replace_rule(
            grammar,
            "root",
            '"[FR-N" digits " | CognitiveOutcomes]" nl '
            + _unique_section_sequences(sections, max_items),
        )
        grammar = _replace_rule(grammar, "cognitions", '"    [Cognitions]" nl ' + _finite_list('"        " cognition', " nl ", max_items))
        grammar = _replace_rule(grammar, "attitudes", '"[Attitudes]" nl ' + _finite_list('"        " attitude', " nl ", max_items))
        grammar = _replace_rule(grammar, "provenances", '"[Provenances]" nl ' + _finite_list('"        " provenance', " nl ", max_items))
        grammar = _replace_rule(grammar, "ref_list", _finite_list("ref", '", "', max_items))
        grammar = _replace_rule(grammar, "candidate_list", _finite_list("candidate_ref", '", "', max_items))
    return grammar


def _add_schema_constraints(
    grammar: str,
    req: OperationExecuteRequest,
    *,
    refs: list[str],
    candidate_refs: list[str],
    transition_choices: str,
) -> str:
    """Conjoin static protocol/schema restrictions with the basic output grammar."""
    # The EBNF grammar already constrains known refs, element names, and filler
    # enums. This second tier additionally bounds list cardinalities and excludes
    # read-only or unknown fields; it remains a fixed protocol-specific profile.
    def rule(name: str, expression: str):
        nonlocal grammar
        grammar = re.sub(rf"^{name} ::= .*?$", f"{name} ::= {expression}", grammar, flags=re.MULTILINE)

    if req.output_type == "CognitiveReasoning":
        max_infons = max(1, min(8, req.max_new_tokens // 96))
        rule("infon", '"[FR-N" digits " | Infon] " text')
        rule("reasoning", '"    [Reasoning]" nl ' + _finite_list('"        " infon', " nl ", max_infons))
        existing_infons = sorted(frame.ref for frame in req.frames if frame.type == "Infon")
        if existing_infons:
            infon_ref_rule = " | ".join(_ebnf_literal(ref) for ref in existing_infons)
            rule("infon_ref", infon_ref_rule)
            rule("infon_ref_list", _finite_list("infon_ref", '", "', len(existing_infons)))
            rule("retract_section", '"    [Retract] " ' + _finite_list("infon_ref", '", "', len(existing_infons)))
        else:
            rule("retract_section", '"    [Retract] " "FR-1"')
        rule("select", _finite_list("candidate_ref", '", "', max(1, len(candidate_refs))))
        next_refs = sorted(set(req.context.get("operation", {}).get("next_refs", [])))
        schema_transition_choices = " | ".join(
            '"    [Transition] " ' + ' ", " '.join(_ebnf_literal(ref) for ref in combo)
            for count in range(1, len(next_refs) + 1)
            for combo in itertools.combinations(next_refs, count)
        )
        if schema_transition_choices:
            rule("transition_section", schema_transition_choices)
        else:
            # No Next Operations means Transition is not a legal Element value.
            rule("transition_section", '"    " "[Transition] " ref')
    else:
        max_cognitions = max(1, min(2, req.max_new_tokens // 256))
        rule("text", 'quoted')
        rule("cognitions", '"    [Cognitions]" nl ' + _finite_list('"        " cognition', " nl ", max_cognitions))
        rule("attitudes", '"[Attitudes]" nl ' + _finite_list('"        " attitude', " nl ", max_cognitions))
        rule("provenances", '"[Provenances]" nl ' + _finite_list('"        " provenance', " nl ", max(1, len(candidate_refs))))
        rule("cognition", 'new_header " " text (nl "            " provenance)*')
        if refs:
            rule("retract_section", '"    [Retract] " ' + _finite_list("ref", '", "', len(refs)))
            rule("ref_list", _finite_list("ref", '", "', len(refs)))
            rule("cognition_ref", "all_ref")
        else:
            rule("retract_section", '"    [Retract] " "FR-1"')
            rule("ref_list", '"FR-1"')
            rule("cognition_ref", '"FR-1"')
        rule("candidate_list", _finite_list("candidate_ref", '", "', max(1, len(candidate_refs))))
    return grammar


def _parse_ref(value: str) -> str:
    if not FRAME_REF.fullmatch(value):
        raise ValueError(f"invalid FrameRef: {value}")
    return value


def parse_and_validate(text: str, req: OperationExecuteRequest) -> dict[str, Any]:
    """Parse CognitiveOutput and enforce request-specific schema/reference rules."""
    if req.output_type == "CognitiveOutcomes":
        return _parse_outcomes(text, req)
    if not text:
        raise ValueError("output is empty")
    lines = text.rstrip("\n").splitlines()
    root = NEW_HEADER.fullmatch(lines[0])
    if not root or root.group(2) != req.output_type:
        raise ValueError("root Frame is invalid or does not match requested OutputType")
    new_frames: dict[str, dict[str, Any]] = {}
    existing = {f.ref: f.type for f in req.frames}
    root_ref = f"FR-N{root.group(1)}"
    elements_out: dict[str, list[Any]] = {}
    active_element: str | None = None
    active_new: dict[str, Any] | None = None
    indent = 4

    def add_new(ref: str, typ: str, statement: str | None):
        nonlocal active_new
        if ref == root_ref:
            raise ValueError("root NewFrameRef cannot be reused by a nested Frame")
        if ref in new_frames or ref in existing:
            raise ValueError(f"NewFrameRef is not unique: {ref}")
        if typ not in req.allowed_frame_types and not (
            req.output_type == "CognitiveReasoning" and typ == "Infon"
        ):
            raise ValueError(f"FrameType {typ} is not allowed by this request")
        active_new = {"ref": ref, "type": typ, "elements": {}}
        if statement is not None:
            active_new["statement"] = statement
        new_frames[ref] = active_new

    for line in lines[1:]:
        if not line.strip():
            continue
        if line.startswith("\t"):
            raise ValueError("tabs are not valid CognitiveOutput indentation")
        level = len(line) - len(line.lstrip(" "))
        content = line[level:]
        root_element = ELEMENT.fullmatch(content) if level == indent else None
        if root_element:
            active_element, inline_value = root_element.groups()
            if active_element not in ("Reasoning", "Retract", "Recall", "Select", "Load", "Transition", "Cognitions", "Attitudes", "Provenances"):
                raise ValueError(f"unknown root Element: {active_element}")
            elements_out.setdefault(active_element, [])
            active_new = None
            if inline_value is None:
                continue
            content = f"[{active_element}] {inline_value}"
            content_level = indent
        else:
            content_level = level
        if active_element is None:
            raise ValueError("content must be grouped under a root Element")
        if active_element == "Reasoning" and level == indent + 4:
            h = NEW_HEADER.fullmatch(content)
            if not h or h.group(2) != "Infon":
                raise ValueError("Reasoning must contain new Infon Frames")
            ref = f"FR-N{h.group(1)}"
            add_new(ref, "Infon", h.group(3))
            elements_out[active_element].append(ref)
            active_new = new_frames[ref]
            continue
        if active_element == "Cognitions" and level == indent + 4:
            h = NEW_HEADER.fullmatch(content)
            if not h or h.group(2) not in COGNITION_TYPES:
                raise ValueError("Cognitions must contain disclosed Cognition subtype Frames")
            ref = f"FR-N{h.group(1)}"
            add_new(ref, h.group(2), h.group(3))
            elements_out[active_element].append(ref)
            active_new = new_frames[ref]
            continue
        if active_element == "Cognitions" and level == indent + 8:
            if content.startswith("```"):
                raise ValueError("Fenced Markdown Statements are not supported by this bounded parser subset")
            provenance = PROVENANCE.fullmatch(content)
            if provenance:
                if active_new is None:
                    raise ValueError("invalid nested Cognition Provenance")
                relation, confidence, source_ref = provenance.groups()
                if source_ref not in existing and source_ref not in new_frames:
                    raise ValueError(f"unknown Provenance source Frame: {source_ref}")
                active_new.setdefault("provenances", []).append({"relation": relation, "confidence": confidence, "source": source_ref})
                continue
            if active_new is None or not content or content.startswith("["):
                raise ValueError("invalid nested Cognition filler")
            active_new["statement"] = (active_new.get("statement", "") + "\n" + content).strip()
            continue
        if active_element == "Attitudes" and level == indent + 4:
            h = NEW_HEADER.fullmatch(content)
            if not h or h.group(2) != "Attitude":
                raise ValueError("Attitudes must contain Attitude Frames")
            ref = f"FR-N{h.group(1)}"
            add_new(ref, "Attitude", None)
            elements_out[active_element].append(ref)
            continue
        if active_element == "Attitudes" and level == indent + 8:
            el = ELEMENT.fullmatch(content)
            if not el or active_new is None:
                raise ValueError("invalid Attitude Element")
            key, raw = el.groups()
            if key not in {"Category", "Target", "Scoped"} or not raw:
                raise ValueError(f"invalid Attitude Element {key}")
            if key in active_new["elements"]:
                raise ValueError(f"duplicate Attitude Element: {key}")
            active_new["elements"].setdefault(key, []).append(raw)
            continue
        if active_element in {"Retract", "Transition", "Select", "Load"} and content_level == indent:
            if active_element == "Retract" and req.output_type == "CognitiveReasoning":
                raw_refs = content.removeprefix("[Retract] ").split(", ")
                valid_refs = [_parse_ref(ref) for ref in raw_refs]
                if len(valid_refs) != len(set(valid_refs)):
                    raise ValueError("Retract references must be unique")
                for ref in valid_refs:
                    if existing.get(ref) != "Infon" and not ref.startswith("FR-N"):
                        raise ValueError(f"CognitiveReasoning Retract requires an Infon reference: {ref}")
                elements_out[active_element].extend(valid_refs)
                continue
            refs = re.findall(r"FR-(?:N)?[1-9][0-9]*", content)
            if active_element == "Retract" and req.output_type == "CognitiveOutcomes":
                if not refs:
                    raise ValueError("Retract requires Cognition Frame references")
                parsed_refs = [_parse_ref(ref) for ref in refs]
                for ref in parsed_refs:
                    if existing.get(ref) not in COGNITION_TYPES:
                        raise ValueError(f"Retract requires an existing Cognition: {ref}")
                elements_out[active_element].extend(parsed_refs)
                continue
            if not refs:
                raise ValueError(f"{active_element} requires Frame references")
            # Remove quoted cue material before checking list syntax.
            if active_element in {"Select", "Load"}:
                match = re.fullmatch(rf"\[{active_element}\] (FR-[1-9][0-9]*)(?:, \"(.+)\")?", content)
                if not match:
                    raise ValueError(f"{active_element} requires one reference and an optional quoted cue")
                ref = _parse_ref(match.group(1))
                if active_element == "Select" and ref not in req.candidate_frames:
                    raise ValueError(f"Select reference is not a supplied Candidate: {ref}")
                if ref not in existing:
                    raise ValueError(f"unknown {active_element} Frame reference: {ref}")
                if active_element == "Select" and ref not in req.candidate_frames:
                    raise ValueError(f"Select reference is not a supplied Candidate: {ref}")
                elements_out[active_element].append({"ref": ref, "cue": match.group(2)})
            else:
                raw_refs = content.removeprefix("[Transition] ").split(", ")
                parsed = [_parse_ref(ref) for ref in raw_refs]
                if len(parsed) != len(set(parsed)):
                    raise ValueError("Transition references must be unique")
                for ref in parsed:
                    if ref not in existing and ref not in new_frames and active_element != "Transition":
                        raise ValueError(f"unknown {active_element} Frame reference: {ref}")
                    if active_element == "Transition":
                        operation = req.context.get("operation", {})
                        allowed_next = operation.get("next_refs", []) if isinstance(operation, dict) else []
                        if ref not in allowed_next:
                            raise ValueError(f"Transition is not an allowed Next Operation: {ref}")
                elements_out[active_element].extend(parsed)
            continue
        if active_element == "Recall" and content_level == indent:
            m = re.fullmatch(r"\[Recall\] (Entity|Event|Schema), \"(.+)\"", content)
            if not m:
                raise ValueError("Recall must specify Entity/Event/Schema and a quoted retrieval cue")
            elements_out[active_element].append({"kind": m.group(1), "cue": m.group(2)})
            continue
        if active_element == "Provenances" and level == indent + 4:
            m = PROVENANCE.fullmatch(content)
            if not m:
                raise ValueError("invalid Provenance entry")
            target_ref, relation, confidence, source_ref = m.groups()
            target_type = existing.get(target_ref) or (new_frames.get(target_ref) or {}).get("type")
            if target_type not in COGNITION_TYPES:
                raise ValueError(f"Provenance target must be a Cognition: {target_ref}")
            if source_ref not in existing and source_ref not in new_frames:
                raise ValueError(f"unknown Provenance Frame: {source_ref}")
            elements_out[active_element].append({"cognition": target_ref, "relation": relation, "confidence": confidence, "frame": source_ref})
            continue
        raise ValueError(f"invalid {active_element} body line: {line}")

    for frame in new_frames.values():
        for relation in frame.get("provenances", []):
            source_type = existing.get(relation["source"]) or (new_frames.get(relation["source"]) or {}).get("type")
            if source_type not in ELEMENTS:
                raise ValueError(f"Provenance source must be a Frame: {relation['source']}")
        for values in frame.get("elements", {}).values():
            if values and values[0] == "__MARKDOWN__":
                raise ValueError("invalid Statement filler")
    populated = {k for k, values in elements_out.items() if values}
    if req.output_type == "CognitiveReasoning":
        if not populated:
            raise ValueError("CognitiveReasoning requires at least one populated Element")
        if (elements_out.get("Recall") or elements_out.get("Load")) and elements_out.get("Transition"):
            raise ValueError("Recall/Load cannot be combined with Transition")
        for ref, frame in new_frames.items():
            validate_frame(frame, existing, new_frames)
        for ref in elements_out.get("Retract", []):
            if existing.get(ref) != "Infon" and (new_frames.get(ref) or {}).get("type") != "Infon":
                raise ValueError(f"CognitiveReasoning Retract requires an Infon reference: {ref}")
    else:
        if not populated:
            raise ValueError("CognitiveOutcomes requires at least one populated Element")
        for ref, frame in new_frames.items():
            validate_frame(frame, existing, new_frames)
        for ref in elements_out.get("Retract", []):
            if existing.get(ref) not in COGNITION_TYPES:
                raise ValueError(f"Retract requires existing Cognition reference: {ref}")
        if len(elements_out.get("Retract", [])) != len(set(elements_out.get("Retract", []))):
            raise ValueError("Retract references must be unique")
        for attitude in (f for f in new_frames.values() if f["type"] == "Attitude"):
            validate_frame(attitude, existing, new_frames)
    return {"ref": f"FR-N{root.group(1)}", "type": req.output_type, "elements": elements_out, "new_frames": list(new_frames.values())}


def _parse_frame(text: str, req: OperationExecuteRequest, *, expected_type: str | None = None) -> dict[str, Any]:
    """Parse a protocol Frame recursively using indentation and disclosed schemas."""
    lines = text.splitlines()
    if not lines:
        raise ValueError("empty Frame")
    header = NEW_HEADER.fullmatch(lines[0])
    if not header or (expected_type is not None and header.group(2) != expected_type):
        raise ValueError("invalid Frame header or unexpected FrameType")
    ref, typ, inline = f"FR-N{header.group(1)}", header.group(2), header.group(3)
    if typ not in req.allowed_frame_types:
        raise ValueError(f"FrameType {typ} is not allowed by this request")
    out = {"ref": ref, "type": typ, "elements": {}}
    if inline is not None:
        out["statement"] = inline
    existing = {f.ref: f.type for f in req.frames}
    if ref in existing:
        raise ValueError(f"NewFrameRef is not unique: {ref}")
    # Parse frame body items. Indentation is relative to the Frame header; each
    # Element owns either inline fillers or an indented filler-group of Frames.
    i = 1
    last_element: str | None = None
    schema = ELEMENTS[typ]
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        if line.startswith("\t"):
            raise ValueError("tabs are not valid CognitiveOutput indentation")
        indent = len(line) - len(line.lstrip(" "))
        content = line[indent:]
        if indent == 4 and content.startswith("```"):
            if not content.startswith("```markdown"):
                raise ValueError("Statement fence must be ```markdown")
            markdown = []
            while i < len(lines) and lines[i].strip() != "```":
                markdown.append(
                    lines[i][8:] if lines[i].startswith("        ")
                    else lines[i][4:] if lines[i].startswith("    ")
                    else lines[i]
                )
                i += 1
            if i == len(lines):
                raise ValueError("unterminated Markdown Statement")
            i += 1
            if out.get("statement"):
                raise ValueError("Frame has multiple Statements")
            out["statement"] = "\n".join(markdown)
            continue
        if indent == 4 and (prov := PROVENANCE.fullmatch(content)):
            if last_element is None:
                rel, conf, source = prov.groups()
                out.setdefault("provenances", []).append({"relation": rel, "confidence": conf, "source": _parse_ref(source)})
            else:
                rel, conf, source = prov.groups()
                out["elements"].setdefault(last_element, []).append(
                    {"provenance": {"relation": rel, "confidence": conf, "source": _parse_ref(source)}}
                )
            continue
        if indent != 0 or not (element := ELEMENT.fullmatch(content)):
            raise ValueError(f"invalid Frame body item: {line}")
        name, value = element.groups()
        if name not in schema:
            raise ValueError(f"unknown {typ} Element: {name}")
        filler, cardinality, access = schema[name]
        if access in {"ReadOnly", "Hidden"}:
            raise ValueError(f"{access} Element cannot be supplied: {name}")
        last_element = name
        values: list[Any] = []
        if value is not None:
            if filler == "text":
                values = [value]
            elif filler.startswith("enum:"):
                values = [v.strip() for v in value.split(",")]
            elif filler == "bool":
                values = [value]
            elif filler.startswith("ref:"):
                values = [_parse_ref(v.strip()) for v in value.split(",")]
            else:
                raise ValueError(f"unsupported filler schema for {typ}.{name}")
        else:
            while i < len(lines):
                child_line = lines[i]
                if not child_line.strip():
                    i += 1
                    continue
                child_indent = len(child_line) - len(child_line.lstrip(" "))
                if child_indent < 4:
                    break
                child_content = child_line[4:]
                child_header = NEW_HEADER.fullmatch(child_content)
                if child_header:
                    # Recursion receives the remaining lines at the child level.
                    depth = 1
                    start = i
                    i += 1
                    while i < len(lines):
                        probe = lines[i]
                        if not probe.strip():
                            i += 1
                            continue
                        probe_indent = len(probe) - len(probe.lstrip(" "))
                        if probe_indent < 4:
                            break
                        if probe_indent == 4 and NEW_HEADER.fullmatch(probe[4:]):
                            depth += 0
                        i += 1
                    block = "\n".join(x[4:] if x.startswith("    ") else x for x in lines[start:i])
                    values.append(_parse_frame(block, req))
                    continue
                if child_content.startswith("```"):
                    if not child_content.startswith("```markdown"):
                        raise ValueError("Statement fence must be ```markdown")
                    markdown = []
                    i += 1
                    while i < len(lines) and lines[i].strip() != "```":
                        markdown.append(
                            lines[i][8:] if lines[i].startswith("        ")
                            else lines[i][4:] if lines[i].startswith("    ")
                            else lines[i]
                        )
                        i += 1
                    if i == len(lines):
                        raise ValueError("unterminated Markdown Statement")
                    i += 1
                    values.append("\n".join(markdown))
                    continue
                if prov := PROVENANCE.fullmatch(child_content):
                    rel, conf, source = prov.groups()
                    values.append({"provenance": {"relation": rel, "confidence": conf, "source": _parse_ref(source)}})
                    i += 1
                    continue
                if filler.startswith("ref:"):
                    values.extend(_parse_ref(v.strip()) for v in child_content.split(","))
                    i += 1
                    continue
                if filler.startswith("enum:"):
                    values.extend(v.strip() for v in child_content.split(","))
                    i += 1
                    continue
                if filler == "text":
                    values.append(child_content)
                    i += 1
                    continue
                raise ValueError(f"invalid {typ}.{name} filler: {child_line}")
        scalar_values = [v for v in values if not (isinstance(v, dict) and "provenance" in v)]
        if cardinality == 1 and len(scalar_values) != 1:
            raise ValueError(f"{typ}.{name} requires exactly one filler")
        out["elements"][name] = values
    if typ in COGNITION_TYPES and not out.get("statement"):
        raise ValueError(f"{typ} requires Statement")
    return out


def _parse_outcomes(text: str, req: OperationExecuteRequest) -> dict[str, Any]:
    if not text:
        raise ValueError("output is empty")
    lines = text.splitlines()
    root = NEW_HEADER.fullmatch(lines[0])
    if not root or root.group(2) != "CognitiveOutcomes":
        raise ValueError("root Frame is invalid or does not match requested OutputType")
    ref = f"FR-N{root.group(1)}"
    root_elements = {"Cognitions", "Attitudes", "Provenances", "Retract"}
    result: dict[str, Any] = {"ref": ref, "type": "CognitiveOutcomes", "elements": {}, "new_frames": []}
    i = 1
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        indent = len(lines[i]) - len(lines[i].lstrip(" "))
        content = lines[i][indent:]
        if indent != 4:
            raise ValueError(f"expected root Element at four-space indentation: {lines[i]}")
        element = ELEMENT.fullmatch(content)
        if not element:
            raise ValueError(f"invalid CognitiveOutcomes Element: {content}")
        name, inline = element.groups()
        if name not in root_elements:
            raise ValueError(f"unknown CognitiveOutcomes Element: {name}")
        i += 1
        values = []
        if name == "Cognitions":
            while i < len(lines):
                if not lines[i].strip():
                    i += 1
                    continue
                indent = len(lines[i]) - len(lines[i].lstrip(" "))
                if indent == 4:
                    break
                if indent != 8:
                    raise ValueError("Cognition Frame must be nested four spaces under Cognitions")
                start = i
                i += 1
                while i < len(lines):
                    if not lines[i].strip():
                        i += 1
                        continue
                    nindent = len(lines[i]) - len(lines[i].lstrip(" "))
                    if nindent == 8 and NEW_HEADER.fullmatch(lines[i][8:]):
                        break
                    if nindent == 4:
                        break
                    i += 1
                block = "\n".join(line[8:] if line.startswith("        ") else (line[4:] if line.startswith("    ") else line) for line in lines[start:i])
                frame = _parse_frame(block, req)
                values.append(frame["ref"])
                result["new_frames"].append(frame)
        elif name == "Attitudes":
            while i < len(lines):
                if not lines[i].strip():
                    i += 1
                    continue
                indent = len(lines[i]) - len(lines[i].lstrip(" "))
                if indent == 4:
                    break
                if indent != 8:
                    raise ValueError("Attitude Frame must be nested under Attitudes")
                block = lines[i][8:]
                i += 1
                attitude = _parse_frame(block, req, expected_type="Attitude")
                while i < len(lines) and lines[i].strip() and len(lines[i]) - len(lines[i].lstrip(" ")) > 8:
                    attitude_line = lines[i][12:]
                    match = ELEMENT.fullmatch(attitude_line)
                    if not match:
                        raise ValueError("invalid Attitude Element")
                    key, value = match.groups()
                    if key in {"Holder", "Status", "Confidence"}:
                        raise ValueError(f"ReadOnly Element cannot be supplied: {key}")
                    attitude["elements"].setdefault(key, []).append(value)
                    i += 1
                values.append(attitude["ref"])
                result["new_frames"].append(attitude)
        elif name == "Provenances":
            while i < len(lines) and lines[i].strip() and len(lines[i]) - len(lines[i].lstrip(" ")) > 4:
                line = lines[i][8:].strip()
                m = re.fullmatch(r"\[Provenance \| (FR-(?:N)?[1-9][0-9]*), (Origin|Support|Contradict), (Low|Medium|High), (FR-(?:N)?[1-9][0-9]*)\]", line)
                if not m:
                    raise ValueError("invalid Provenances Filler")
                target, relation, confidence, source = m.groups()
                values.append({"cognition": _parse_ref(target), "relation": relation, "confidence": confidence, "frame": _parse_ref(source)})
                i += 1
        elif name == "Retract":
            if inline is None:
                raise ValueError("Retract requires inline FrameRefs")
            values = [_parse_ref(value.strip()) for value in inline.split(",")]
            i += 1
        else:
            raise ValueError(f"unsupported Element {name}")
        if not values:
            raise ValueError(f"{name} must not be empty")
        result["elements"][name] = values
    if not result["elements"]:
        raise ValueError("CognitiveOutcomes requires at least one populated Element")
    existing = {frame.ref: frame.type for frame in req.frames}
    new_frames = {frame["ref"]: frame for frame in result["new_frames"]}
    all_refs = set(existing) | set(new_frames)
    if len(new_frames) != len(result["new_frames"]):
        raise ValueError("NewFrameRefs must be unique")
    if ref in new_frames:
        raise ValueError("root NewFrameRef cannot be reused by a nested Frame")
    retracted = result["elements"].get("Retract", [])
    if len(retracted) != len(set(retracted)):
        raise ValueError("Retract references must be unique")
    for ref in retracted:
        if existing.get(ref) not in COGNITION_TYPES:
            raise ValueError(f"Retract requires an existing Cognition: {ref}")
    for frame in result["new_frames"]:
        validate_frame(frame, existing, new_frames)
        for relation in frame.get("provenances", []):
            if relation["source"] not in all_refs:
                raise ValueError(f"unknown Provenance source Frame: {relation['source']}")
        for key, values in frame.get("elements", {}).items():
            if key == "Target":
                for target in values:
                    target_type = existing.get(target) or (new_frames.get(target) or {}).get("type")
                    if target_type not in COGNITION_TYPES | {"Attitude"}:
                        raise ValueError(f"Target reference type mismatch: {target}")
    for provenance in result["elements"].get("Provenances", []):
        target_type = existing.get(provenance["cognition"]) or (new_frames.get(provenance["cognition"]) or {}).get("type")
        if target_type not in COGNITION_TYPES:
            raise ValueError(f"Provenance target must be Cognition: {provenance['cognition']}")
        if provenance["frame"] not in all_refs:
            raise ValueError(f"unknown Provenance source Frame: {provenance['frame']}")
    return result


class CognitiveTokenBoundaryTracker:
    """Request-local XGrammar token observer with incremental text boundaries."""

    def __init__(self, tokenizer, request: OperationExecuteRequest):
        self.tokenizer = tokenizer
        self.request = request
        self.token_ids: list[int] = []
        self.grammar_accepted = 0
        self.text = ""
        self.text_boundaries: list[dict[str, Any]] = []
        self.token_boundaries: list[dict[str, Any]] = []
        self.decoded_prefixes: list[str] = []
        self.char_token_positions: list[int] = []
        self.complete = False
        self.grammar = None

    def accept_token(self, token_id: int) -> None:
        self.token_ids.append(token_id)
        try:
            decoded = self.tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            )
        except TypeError:
            decoded = self.tokenizer.decode([token_id], skip_special_tokens=False)
        previous_length = len(self.text)
        self.text += decoded
        self.char_token_positions.extend([len(self.token_ids) - 1] * len(decoded))
        self.decoded_prefixes.append(self.text)
        self._scan_boundaries_incremental(previous_length, len(self.token_ids) - 1)

    def _scan_boundaries_incremental(
        self, previous_length: int, token_position: int
    ) -> None:
        """Scan the new token text plus a bounded suffix for split delimiters."""
        tail_start = max(0, previous_length - 128)
        tail = self.text[tail_start:]
        for marker in (
            "[Reasoning]", "[Retract]", "[Select]", "[Load]", "[Recall]",
            "[Transition]", "[Cognitions]", "[Attitudes]", "[Provenances]",
            "[Category]", "[Target]", "[Scoped]", "[Provenance |",
        ):
            pos = tail.rfind(marker)
            if pos >= 0:
                start = tail_start + pos
                boundary = {"kind": "element", "marker": marker, "char_start": start, "char_end": start + len(marker)}
                if boundary not in self.text_boundaries:
                    self.text_boundaries.append(boundary)
                    token_start, token_end = self._token_span(start, start + len(marker))
                    self.token_boundaries.append({**boundary, "token_start": token_start, "token_end": token_end, "token_ids_prefix": len(self.token_ids)})
        header = re.search(r"\[FR-N[1-9][0-9]* \| [A-Za-z][A-Za-z0-9]*\]", tail)
        if header:
            start, end = tail_start + header.start(), tail_start + header.end()
            boundary = {"kind": "frame_header", "char_start": start, "char_end": end}
            if boundary not in self.text_boundaries:
                self.text_boundaries.append(boundary)
                token_start, token_end = self._token_span(start, end)
                self.token_boundaries.append({**boundary, "token_start": token_start, "token_end": token_end, "token_ids_prefix": len(self.token_ids)})
        newline = self.text.rfind("\n")
        if newline >= previous_length and newline >= 0:
            line_start = self.text.rfind("\n", 0, newline) + 1
            line = self.text[line_start:newline]
            if line.startswith("        [FR-N") and " | Infon] " in line:
                boundary = {"kind": "infon_complete", "char_start": line_start, "char_end": newline + 1}
                if boundary not in self.text_boundaries:
                    self.text_boundaries.append(boundary)
                    token_start, token_end = self._token_span(line_start, newline + 1)
                    self.token_boundaries.append({**boundary, "token_start": token_start, "token_end": token_end, "token_ids_prefix": len(self.token_ids)})

    def _token_span(self, char_start: int, char_end: int) -> tuple[int, int]:
        """Map a completed text span to the accepted IDs that emitted it."""
        token_end = len(self.decoded_prefixes) - 1
        token_start = (
            self.char_token_positions[char_start]
            if char_start < len(self.char_token_positions)
            else token_end
        )
        return token_start, token_end

    def _scan_boundaries(self, decoded: str) -> None:
        # Character offsets refer to the actual detokenized accepted prefix;
        # token positions identify the first accepted prefix containing each end.
        markers = ["[Reasoning]", "[Retract]", "[Select]", "[Load]", "[Recall]", "[Transition]", "[Cognitions]", "[Attitudes]", "[Provenances]", "[Category]", "[Target]", "[Scoped]", "[Provenance |"]
        for marker in markers:
            start = 0
            while True:
                offset = decoded.find(marker, start)
                if offset < 0:
                    break
                boundary = {"kind": "element", "marker": marker, "char_start": offset, "char_end": offset + len(marker)}
                if boundary not in self.text_boundaries:
                    self.text_boundaries.append(boundary)
                    token_start, token_end = self._token_span(boundary["char_start"], boundary["char_end"])
                    self.token_boundaries.append({**boundary, "token_start": token_start, "token_end": token_end, "token_ids_prefix": len(self.token_ids)})
                start = offset + len(marker)
        for match in re.finditer(r"\[FR-N[1-9][0-9]* \| [A-Za-z][A-Za-z0-9]*\]", decoded):
            boundary = {"kind": "frame_header", "char_start": match.start(), "char_end": match.end()}
            if boundary not in self.text_boundaries:
                self.text_boundaries.append(boundary)
                token_start, token_end = self._token_span(boundary["char_start"], boundary["char_end"])
                self.token_boundaries.append({**boundary, "token_start": token_start, "token_end": token_end, "token_ids_prefix": len(self.token_ids)})
        # A frame-ending newline is a textual boundary once emitted; the
        # corresponding token boundary is the accepted prefix ending there.
        for match in re.finditer(r"(?m)^ {8,12}\[FR-N[1-9][0-9]* \| Infon\].*\n", decoded):
            if not any(b.get("kind") == "infon_complete" and b.get("char_start") == match.start() for b in self.text_boundaries):
                boundary = {"kind": "infon_complete", "char_start": match.start(), "char_end": match.end()}
                self.text_boundaries.append(boundary)
                token_start, token_end = self._token_span(boundary["char_start"], boundary["char_end"])
                self.token_boundaries.append({**boundary, "token_start": token_start, "token_end": token_end, "token_ids_prefix": len(self.token_ids)})


def validate_frame(frame: dict[str, Any], existing: dict[str, str], new_frames: dict[str, dict[str, Any]]) -> None:
    schema = ELEMENTS[frame["type"]]
    fields = frame.get("elements", {})
    if frame["type"] in COGNITION_TYPES or frame["type"] == "Infon":
        if not frame.get("statement"):
            raise ValueError(f"{frame['type']} requires Statement")
    for key, values in fields.items():
        if key not in schema:
            raise ValueError(f"Element {key} is not defined on {frame['type']}")
        filler, cardinality, access = schema[key]
        if access == "ReadOnly":
            raise ValueError(f"ReadOnly Element {key} is host-managed")
        if cardinality == 1 and len(values) != 1:
            raise ValueError(f"Element {key} requires exactly one filler")
        for value in values:
            if filler.startswith("enum:") and value not in filler[5:].split("|"):
                raise ValueError(f"invalid {key} enum value: {value}")
            if filler == "bool" and value not in ("true", "false"):
                raise ValueError(f"{key} must be true or false")
            if filler.startswith("ref:"):
                ref = _parse_ref(value)
                allowed_types = filler[4:].split("|")
                target_type = existing.get(ref) or (new_frames.get(ref) or {}).get("type")
                if target_type not in allowed_types and not (
                    "Cognition" in allowed_types and target_type in COGNITION_TYPES
                ):
                    raise ValueError(f"{key} reference type mismatch: {ref}")
