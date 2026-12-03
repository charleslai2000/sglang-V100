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
PROVENANCE = re.compile(r"\[Provenance \| (Origin|Support|Contradict), (Low|Medium|High), (FR-[1-9][0-9]*)\]\Z")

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
    max_new_tokens: int = Field(default=512, ge=1, le=8192)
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
            if frame.type not in ELEMENTS and frame.type not in {"CognitiveTask", "CognitiveOperation", "Entity", "Event", "Schema", "Agent", "Frame"}:
                raise ValueError(f"undisclosed FrameType: {frame.type}")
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


def system_prompt() -> tuple[str, str]:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode()).hexdigest()


def _ebnf_literal(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _refs_rule(refs: list[str]) -> str:
    if not refs:
        return 'ref ::= "FR-0"'
    return "ref ::= " + " | ".join(_ebnf_literal(r) for r in sorted(refs))


def _finite_list(item: str, separator: str, maximum: int) -> str:
    """EBNF alternatives for a bounded non-empty list (never an open-ended loop)."""
    return " | ".join(
        separator.join([item] * count) for count in range(1, maximum + 1)
    )


def build_grammar(req: OperationExecuteRequest, *, include_schema_constraints: bool = False) -> str:
    """Build a request-specialized, bounded CognitiveOutput EBNF."""
    refs = sorted({f.ref for f in req.frames})
    new_refs = [f"FR-N{i}" for i in range(1, 65)]
    all_refs = refs + new_refs
    types = sorted(
        t for t in req.allowed_frame_types
        if req.output_type == "CognitiveReasoning" or t in COGNITION_TYPES or t == "Attitude"
    )
    output_types = types or ["Observation"]
    frame_type_rule = "frame_type ::= " + " | ".join(_ebnf_literal(t) for t in types)
    candidate_refs = sorted(req.candidate_frames)
    candidate_rule = (
        "candidate_ref ::= " + " | ".join(_ebnf_literal(r) for r in candidate_refs)
        if candidate_refs
        else 'candidate_ref ::= "FR-0"'
    )
    candidate_fillers_rule = (
        "candidate_fillers ::= " + " | ".join(_ebnf_literal(r) for r in candidate_refs)
        if candidate_refs
        else 'candidate_fillers ::= "FR-0"'
    )
    operation = req.context.get("operation", {})
    next_refs = operation.get("next_refs", []) if isinstance(operation, dict) else []
    next_refs = sorted(set(next_refs))
    next_rule = (
        "next_ref ::= " + " | ".join(_ebnf_literal(r) for r in next_refs)
        if next_refs
        else 'next_ref ::= "FR-0"'
    )
    transition_choices = " | ".join(
        _ebnf_literal("[Transition] " + refs[0]) if len(refs) == 1 else
        _ebnf_literal("[Transition] " + refs[0]) + " " + ", ".join(_ebnf_literal(ref) for ref in refs[1:])
        for count in range(1, len(next_refs) + 1)
        for refs in itertools.combinations(next_refs, count)
    )
    common = f'''digit ::= [0-9]
digits ::= digit+
text ::= [^\\n]+
quoted ::= "\\\"" qchars "\\\""
qchars ::= (qchar | escape)*
qchar ::= [^"\\\\]
escape ::= "\\\\" ["\\\\/bfnrt] | "\\\\u" hex hex hex hex
hex ::= [0-9a-fA-F]
nl ::= "\\n"
{_refs_rule(refs)}
new_ref ::= "FR-N" digits
any_ref ::= ref | new_ref
all_ref ::= ref | "FR-N" digits
{candidate_rule}
{candidate_fillers_rule}
{next_rule}
{frame_type_rule}
new_header ::= "[FR-N" digits " | " frame_type "]"
ref_list ::= ref (", " ref)*
candidate_list ::= candidate_ref (", " candidate_ref)*
cue ::= quoted
'''
    if req.output_type == "CognitiveReasoning":
        body = r'''root ::= "[FR-N" digits " | CognitiveReasoning]" nl reasoning? retract_section? recall_section? select_section? load_section? transition_section?
reasoning ::= "    [Reasoning]" nl "        " infon (nl "        " infon)*
retract_section ::= nl "    [Retract] " any_ref (", " any_ref)*
recall_section ::= nl "    " recall
select_section ::= nl "    " select
load_section ::= nl "    " load
transition_section ::= nl "    " transition
infon ::= "[FR-N" digits " | Infon] " text
recall ::= "[Recall] " recall_kind ", " cue
recall_kind ::= "Entity" | "Event" | "Schema"
select ::= "[Select] " candidate_ref ", " cue | "[Select] " candidate_ref
load ::= "[Load] " ref ", " cue | "[Load] " ref
transition ::= PLACEHOLDER_TRANSITION_CHOICES'''
    else:
        body = r'''root ::= "[FR-N" digits " | CognitiveOutcomes]" nl cognitions? attitudes_section? provenances_section? retract_section?
cognitions ::= "    [Cognitions]" nl "        " cognition (nl "        " cognition)*
attitudes_section ::= nl "    " attitudes
provenances_section ::= nl "    " provenances
retract_section ::= nl "    [Retract] " ref_list
cognition ::= new_header " " text (nl "            " provenance)*
attitudes ::= "[Attitudes]" nl "        " attitude (nl "        " attitude)*
attitude ::= "[FR-N" digits " | Attitude]" nl "            " category nl "            " target nl "            " scoped
category ::= "[Category] " ("Belief" | "Disbelief" | "Desire" | "Intention" | "Favor" | "Disfavor")
target ::= "[Target] " cognition_ref
scoped ::= "[Scoped] " ("true" | "false")
cognition_ref ::= ref
provenances ::= "[Provenances]" nl "        " provenance (nl "        " provenance)*
provenance ::= "[Provenance | " relation ", " confidence ", " ref "]"
relation ::= "Origin" | "Support" | "Contradict"
confidence ::= "Low" | "Medium" | "High"
'''
    body = body.replace("PLACEHOLDER_TRANSITION_CHOICES", transition_choices or _ebnf_literal("[Transition] FR-0"))
    if req.output_type == "CognitiveOutcomes":
        target_refs = sorted({f.ref for f in req.frames if f.type in COGNITION_TYPES or f.type == "Attitude"})
        target_rule = "cognition_ref ::= " + " | ".join(_ebnf_literal(ref) for ref in target_refs) if target_refs else 'cognition_ref ::= "FR-0"'
        body = body.replace("cognition_ref ::= ref", target_rule)
        body = body.replace(
            'cognition ::= new_header " " text',
            'cognition ::= new_header " " text (nl "            " provenance)*',
        )
        body = body.replace('scoped ::= "[Scoped] " ("true" | "false")', 'scoped ::= "[Scoped] " ("true" | "false")')
        body = body.replace('cognition_ref ::= "FR-0"', 'cognition_ref ::= "FR-0"')
    grammar = common + body
    # Even the basic syntax tier is bounded: XGrammar must be able to reach an
    # accepting state within a finite document rather than repeat an unbounded list.
    grammar = _bound_output_lists(grammar, req, refs, candidate_refs)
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
        grammar = _replace_rule(grammar, "reasoning", '"    [Reasoning]" nl ' + _finite_list('"        " infon', " nl ", max_items))
        grammar = _replace_rule(grammar, "retract_section", 'nl "    [Retract] " ' + _finite_list("any_ref", '", "', max_items))
        grammar = _replace_rule(grammar, "select", _finite_list("candidate_ref", '", "', max_items))
    else:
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
        max_infons = max(1, min(8, req.max_new_tokens // 32))
        rule("reasoning", '"    [Reasoning]" nl ' + _finite_list('"        " infon', " nl ", max_infons))
        rule("retract_section", 'nl "    [Retract] " ' + _finite_list("any_ref", '", "', len(refs)))
        rule("select", _finite_list("candidate_ref", '", "', max(1, len(candidate_refs))))
        rule("transition", transition_choices or _ebnf_literal("[Transition] FR-0"))
    else:
        max_cognitions = max(1, min(8, req.max_new_tokens // 32))
        rule("cognitions", '"    [Cognitions]" nl ' + _finite_list('"        " cognition', " nl ", max_cognitions))
        rule("attitudes", '"[Attitudes]" nl ' + _finite_list('"        " attitude', " nl ", max_cognitions))
        rule("provenances", '"[Provenances]" nl ' + _finite_list('"        " provenance', " nl ", max(1, len(candidate_refs))))
        rule("cognition", 'new_header " " text (nl "            " provenance)*')
        rule("retract_section", 'nl "    [Retract] " ' + _finite_list("ref", '", "', len(refs)))
        rule("ref_list", _finite_list("ref", '", "', max(1, len(refs))))
        rule("cognition_ref", "all_ref")
        rule("candidate_list", _finite_list("candidate_ref", '", "', max(1, len(candidate_refs))))
    return grammar


def _parse_ref(value: str) -> str:
    if not FRAME_REF.fullmatch(value):
        raise ValueError(f"invalid FrameRef: {value}")
    return value


def parse_and_validate(text: str, req: OperationExecuteRequest) -> dict[str, Any]:
    """Parse only the documented CognitiveOutput subset and enforce deterministic rules."""
    if not text:
        raise ValueError("output is empty")
    lines = text.rstrip("\n").splitlines()
    root = NEW_HEADER.fullmatch(lines[0])
    if not root or root.group(2) != req.output_type:
        raise ValueError("root Frame is invalid or does not match requested OutputType")
    new_frames: dict[str, dict[str, Any]] = {}
    used_refs: set[str] = set()
    existing = {f.ref: f.type for f in req.frames}
    elements_out: dict[str, list[Any]] = {}
    active_element: str | None = None
    active_new: dict[str, Any] | None = None
    indent = 4

    def add_new(ref: str, typ: str, statement: str | None):
        nonlocal active_new
        if ref in new_frames or ref in existing:
            raise ValueError(f"NewFrameRef is not unique: {ref}")
        if typ not in req.allowed_frame_types:
            raise ValueError(f"FrameType {typ} is not allowed by this request")
        active_new = {"ref": ref, "type": typ, "elements": {}}
        if statement is not None:
            active_new["statement"] = statement
        new_frames[ref] = active_new

    for line in lines[1:]:
        if not line.strip():
            continue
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
            if not h or h.group(2) != "Infon" or not h.group(3):
                raise ValueError("Reasoning must contain new Infon Frames with Statements")
            ref = f"FR-N{h.group(1)}"
            add_new(ref, "Infon", h.group(3))
            elements_out[active_element].append(ref)
            active_new = new_frames[ref]
            continue
        if active_element == "Cognitions" and level == indent + 4:
            h = NEW_HEADER.fullmatch(content)
            if not h or h.group(2) not in COGNITION_TYPES or not h.group(3):
                raise ValueError("Cognitions must contain disclosed Cognition subtype Frames and Statements")
            ref = f"FR-N{h.group(1)}"
            add_new(ref, h.group(2), h.group(3))
            elements_out[active_element].append(ref)
            continue
        if active_element == "Cognitions" and level == indent + 8:
            provenance = PROVENANCE.fullmatch(content)
            if not provenance or active_new is None:
                raise ValueError("invalid nested Cognition Provenance")
            relation, confidence, source_ref = provenance.groups()
            if source_ref not in existing and source_ref not in new_frames:
                raise ValueError(f"unknown Provenance source Frame: {source_ref}")
            active_new.setdefault("provenances", []).append({"relation": relation, "confidence": confidence, "source": source_ref})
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
            active_new["elements"].setdefault(key, []).append(raw)
            continue
        if active_element in {"Retract", "Transition", "Select", "Load"} and content_level == indent:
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
                ref = refs[0]
                _parse_ref(ref)
                if ref not in req.candidate_frames and active_element == "Select":
                    raise ValueError(f"Select reference is not a supplied Candidate: {ref}")
                if ref not in existing:
                    raise ValueError(f"unknown {active_element} Frame reference: {ref}")
                if active_element == "Select" and ref not in req.candidate_frames:
                    raise ValueError(f"Select reference is not a supplied Candidate: {ref}")
                elements_out[active_element].append(ref)
            else:
                parsed = [_parse_ref(ref) for ref in refs]
                for ref in parsed:
                    if ref not in existing and ref not in new_frames:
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

    populated = {k for k, values in elements_out.items() if values}
    if req.output_type == "CognitiveReasoning":
        if not populated:
            raise ValueError("CognitiveReasoning requires at least one populated Element")
        if (elements_out.get("Recall") or elements_out.get("Load")) and elements_out.get("Transition"):
            raise ValueError("Recall/Load cannot be combined with Transition")
        for ref, frame in new_frames.items():
            validate_frame(frame, existing, new_frames)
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
