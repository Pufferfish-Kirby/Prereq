"""
requirements_data.py — checked, structured prerequisites and program requirements.

The calendar's prerequisite text ("ECO101H1(63%)/ ECO105Y1(80%); MAT133Y1") is
prose a model can misread. An offline script turns each distinct string into a
tree ONCE; this module defines that tree, validates it against the source text
in plain code, and evaluates it for a student. The advisor tools call the
evaluators here, so Claude only explains a verdict instead of computing one.

Pure code: no API calls and no catalog import, so tests and the offline script
can use it without loading the whole course catalog.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

PREREQ_TREES_FILE = Path(__file__).parent / "app" / "data" / "prereq_trees.json"
PROGRAM_REQUIREMENTS_FILE = Path(__file__).parent / "app" / "data" / "program_requirements_structured.json"

# ── Course-code helpers ─────────────────────────────────────────────────────
# St. George / UTM codes are 3 letters + 3 digits (CSC108H1, BIO152H5); UTSC
# codes are 4 letters + 2 digits (PSYA01H3). The suffix is H/Y plus a campus
# digit (0 appears for a few experiential courses, e.g. CSC396Y0). The
# lookarounds stop a code from matching inside a longer token.
_CODE_BODY = r"(?:[A-Z]{3}\d{3}|[A-Z]{4}\d{2})[HY]\d"
COURSE_CODE_RE = re.compile(rf"(?<![A-Za-z0-9])({_CODE_BODY})(?![A-Za-z0-9])")
_FULL_CODE_RE = re.compile(rf"^{_CODE_BODY}$")


def find_course_codes(text: str) -> list[str]:
    """Every course code in the text, in first-seen order, without duplicates."""
    return list(dict.fromkeys(COURSE_CODE_RE.findall(text or "")))


def is_course_code(text: str) -> bool:
    return bool(_FULL_CODE_RE.match(text or ""))


def credit_weight(code: str) -> float:
    """H = half course (0.5 credit), Y = full course (1.0); read from the code like the calendar does."""
    # Same rule scoring._course_length applies; duplicated because importing
    # scoring would load the whole catalog just to read one letter.
    return 1.0 if code[-2:-1] == "Y" else 0.5


def course_department(code: str) -> str:
    """The 3-letter subject prefix (ECO for ECO200Y1 and ECOB02H3)."""
    return code[:3]


def course_level(code: str) -> int | None:
    """100/200/300/400 from the code; UTSC letters A-D map to the same levels."""
    if re.match(r"^[A-Z]{3}\d{3}", code):
        return int(code[3]) * 100
    match = re.match(r"^[A-Z]{3}([A-D])\d{2}", code)
    return (ord(match.group(1)) - ord("A") + 1) * 100 if match else None


# ── Schema ──────────────────────────────────────────────────────────────────
class CourseLeaf(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course: str
    min_grade: int | None = None


class Group(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["all", "any"]
    items: list[Node] = Field(min_length=1)
    # A grade on a group applies to every course inside it ("(A, B)(60%)").
    min_grade: int | None = None


Node = Union[CourseLeaf, Group]
Group.model_rebuild()

ParseStatus = Literal["ok", "partial", "failed"]


class PrereqEntry(BaseModel):
    """One distinct prerequisite string and what we could safely extract from it."""

    model_config = ConfigDict(extra="forbid")

    source_text: str
    tree: Node | None = None
    # Conditions that aren't courses (permission, "4.0 credits") and
    # audience-specific clauses, kept as text for the student to read.
    notes: list[str] = Field(default_factory=list)
    # General requirements the parse could not express safely (e.g. "1.0 credit
    # from A, B, C"). Any entry with one is at best "partial".
    unparsed: list[str] = Field(default_factory=list)
    parse_status: ParseStatus
    # Why the validator downgraded the entry; empty for a clean parse.
    problems: list[str] = Field(default_factory=list)


def iter_leaves(node: Node):
    """Yield every course leaf under a node."""
    if isinstance(node, CourseLeaf):
        yield node
    else:
        for child in node.items:
            yield from iter_leaves(child)


def tree_codes(node: Node | None) -> set[str]:
    return {leaf.course for leaf in iter_leaves(node)} if node is not None else set()


# ── Expression grammar (what the model emits) ───────────────────────────────
# The API's structured outputs can't express a recursive schema, so the model
# writes the tree as one short string, e.g. all(any(ECO101H1@63, ECO105Y1@80), MAT133Y1),
# and this parser turns it into a tree. Anything off-grammar raises, so a
# garbled answer is rejected instead of half-parsed.
_EXPR_TOKEN_RE = re.compile(rf"\s*(?:(?P<op>all|any)|(?P<code>{_CODE_BODY})|(?P<grade>@\d{{1,3}})|(?P<punct>[(),]))")


def _tokenize_expression(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _EXPR_TOKEN_RE.match(text, position)
        if match is None:
            raise ValueError(f"unexpected text at {text[position:position + 12]!r}")
        kind = match.lastgroup or ""
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


def parse_expression(text: str) -> Node:
    """Parse the model's all()/any() expression into a tree; raises ValueError if malformed."""
    tokens = _tokenize_expression(text or "")
    if not tokens:
        raise ValueError("empty expression")
    node, position = _parse_expr_node(tokens, 0)
    if position != len(tokens):
        raise ValueError("extra text after the expression")
    return node


def _expect(tokens: list[tuple[str, str]], position: int, value: str) -> int:
    if position >= len(tokens) or tokens[position][1] != value:
        raise ValueError(f"expected {value!r}")
    return position + 1


def _parse_grade(tokens: list[tuple[str, str]], position: int) -> tuple[int | None, int]:
    if position < len(tokens) and tokens[position][0] == "grade":
        return int(tokens[position][1][1:]), position + 1
    return None, position


def _parse_expr_node(tokens: list[tuple[str, str]], position: int) -> tuple[Node, int]:
    if position >= len(tokens):
        raise ValueError("expression ended early")
    kind, value = tokens[position]
    if kind == "code":
        grade, position = _parse_grade(tokens, position + 1)
        return CourseLeaf(course=value, min_grade=grade), position
    if kind != "op":
        raise ValueError(f"unexpected {value!r}")
    position = _expect(tokens, position + 1, "(")
    items: list[Node] = []
    while True:
        child, position = _parse_expr_node(tokens, position)
        items.append(child)
        if position < len(tokens) and tokens[position][1] == ",":
            position += 1
            continue
        position = _expect(tokens, position, ")")
        break
    grade, position = _parse_grade(tokens, position)
    return Group(op=value, items=items, min_grade=grade), position  # type: ignore[arg-type]


# ── Deterministic parser for the calendar's plain notation ──────────────────
# "/" = OR (binds tightest), "," and ";" = AND, ( ) and [ ] group, "(63%)" is a
# minimum grade on what precedes it. A string that is ONLY these tokens needs no
# model: the notation is unambiguous, so code is cheaper and can't hallucinate.
# Anything else (prose, "and", "credits") returns None and goes to the model.
_PLAIN_TOKEN_RE = re.compile(
    rf"\s*(?:(?P<grade>\(\s*\d{{1,3}}\s*%\s*\))|(?P<code>{_CODE_BODY})|(?P<punct>[/,;()\[\]]))"
)


def _tokenize_plain(text: str) -> list[tuple[str, str]] | None:
    tokens: list[tuple[str, str]] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _PLAIN_TOKEN_RE.match(text, position)
        if match is None:
            return None
        kind = match.lastgroup or ""
        value = match.group(kind)
        if kind == "grade":
            value = re.sub(r"\D", "", value)
        tokens.append((kind, value))
        position = match.end()
    return tokens


def parse_plain_prereq(text: str) -> Node | None:
    """Parse a pure-notation prerequisite string, or return None if it isn't one."""
    tokens = _tokenize_plain(text or "")
    if not tokens:
        return None
    try:
        node, position = _parse_plain_and(tokens, 0)
    except ValueError:
        return None
    return node if position == len(tokens) else None


def _flatten(op: str, items: list[Node]) -> Node:
    flat: list[Node] = []
    for item in items:
        # Same-operator groups without their own grade add nothing but depth.
        if isinstance(item, Group) and item.op == op and item.min_grade is None:
            flat.extend(item.items)
        else:
            flat.append(item)
    return flat[0] if len(flat) == 1 else Group(op=op, items=flat)  # type: ignore[arg-type]


def _parse_plain_and(tokens: list[tuple[str, str]], position: int) -> tuple[Node, int]:
    items: list[Node] = []
    while True:
        item, position = _parse_plain_or(tokens, position)
        items.append(item)
        if position < len(tokens) and tokens[position][1] in (",", ";"):
            position += 1
            continue
        return _flatten("all", items), position


def _parse_plain_or(tokens: list[tuple[str, str]], position: int) -> tuple[Node, int]:
    items: list[Node] = []
    while True:
        item, position = _parse_plain_atom(tokens, position)
        items.append(item)
        if position < len(tokens) and tokens[position][1] == "/":
            position += 1
            continue
        return _flatten("any", items), position


def _apply_grade(node: Node, grade: int) -> Node:
    node.min_grade = grade
    return node


def _parse_plain_atom(tokens: list[tuple[str, str]], position: int) -> tuple[Node, int]:
    if position >= len(tokens):
        raise ValueError("expected a course or group")
    kind, value = tokens[position]
    if kind == "code":
        node: Node = CourseLeaf(course=value)
        position += 1
    elif value in ("(", "["):
        closer = ")" if value == "(" else "]"
        node, position = _parse_plain_and(tokens, position + 1)
        if position >= len(tokens) or tokens[position][1] != closer:
            raise ValueError("unbalanced group")
        position += 1
    else:
        raise ValueError(f"unexpected {value!r}")
    if position < len(tokens) and tokens[position][0] == "grade":
        node = _apply_grade(node, int(tokens[position][1]))
        position += 1
    return node, position


# ── Validator ───────────────────────────────────────────────────────────────
def _grade_in_text(grade: int, text: str) -> bool:
    # Must read as a grade: "63%", or "minimum mark of 77" (some entries omit
    # the % sign). A bare 63 could be part of anything, so it isn't enough.
    percent = rf"(?<!\d){grade}\s*%"
    worded = rf"\b(?:mark|grade|average)s?\s+(?:of\s+)?(?:at\s+least\s+)?{grade}(?!\d)"
    return re.search(f"{percent}|{worded}", text, re.IGNORECASE) is not None


def _iter_grades(node: Node):
    if node.min_grade is not None:
        yield node.min_grade
    if isinstance(node, Group):
        for child in node.items:
            yield from _iter_grades(child)


def check_tree(tree: Node, source_text: str) -> list[str]:
    """
    Problems that make a tree untrustworthy, as readable strings (empty = valid).

    Rules: every code is well formed AND appears in the source text (so nothing
    is invented), and every minimum grade appears in the source as a percentage.
    """
    problems: list[str] = []
    source_codes = set(find_course_codes(source_text))
    for leaf in iter_leaves(tree):
        if not is_course_code(leaf.course):
            problems.append(f"malformed course code {leaf.course!r}")
        elif leaf.course not in source_codes:
            problems.append(f"{leaf.course} is not in the source text")
    for grade in _iter_grades(tree):
        if not 0 <= grade <= 100:
            problems.append(f"grade {grade} is out of range")
        elif not _grade_in_text(grade, source_text):
            problems.append(f"grade {grade}% is not in the source text")
    return problems


def build_prereq_entry(
    source_text: str, tree: Node | None, notes: list[str], unparsed: list[str] | None = None
) -> PrereqEntry:
    """
    Validate a candidate parse and stamp the entry ok / partial / failed.

    failed  = a code or grade not backed by the source (tree dropped, never kept),
              or nothing usable was extracted from a text that names courses
    partial = valid but incomplete: some source codes are in neither tree nor
              notes, or the parse reported clauses it could not express
    ok      = every source code is in the tree or kept as text in the notes
    """
    unparsed = list(unparsed or [])
    source_codes = set(find_course_codes(source_text))
    text_codes = {code for text in [*notes, *unparsed] for code in find_course_codes(text)}
    problems = check_tree(tree, source_text) if tree is not None else []
    problems += [f"{code} in notes is not in the source text" for code in sorted(text_codes - source_codes)]
    if problems:
        return PrereqEntry(
            source_text=source_text, tree=None, notes=notes, unparsed=unparsed, parse_status="failed", problems=problems
        )

    missing = sorted(source_codes - tree_codes(tree) - text_codes)
    if missing:
        problems.append(f"codes in the source but not in the tree or notes: {', '.join(missing)}")
    if unparsed:
        problems.append("the parse could not express: " + " | ".join(unparsed))
    if not problems:
        return PrereqEntry(source_text=source_text, tree=tree, notes=notes, parse_status="ok")
    # With no tree at all the parse gave up; with a tree it is merely incomplete.
    status: ParseStatus = "partial" if tree is not None else "failed"
    return PrereqEntry(
        source_text=source_text, tree=tree, notes=notes, unparsed=unparsed, parse_status=status, problems=problems
    )


# ── Three-valued evaluation ─────────────────────────────────────────────────
class Tri(str, Enum):
    MET = "met"
    NOT_MET = "not met"
    UNKNOWN = "unknown"


# code -> grade, where None means "took it, grade not given".
Completed = Mapping[str, int | None]


def _leaf_status(leaf: CourseLeaf, completed: Completed, inherited: int | None) -> Tri:
    if leaf.course not in completed:
        return Tri.NOT_MET
    needed = leaf.min_grade if leaf.min_grade is not None else inherited
    if needed is None:
        return Tri.MET
    grade = completed[leaf.course]
    if grade is None:
        return Tri.UNKNOWN
    return Tri.MET if grade >= needed else Tri.NOT_MET


def evaluate_tree(node: Node, completed: Completed, inherited: int | None = None) -> Tri:
    """AND/OR over three values: a definite answer beats UNKNOWN only where logic allows."""
    if isinstance(node, CourseLeaf):
        return _leaf_status(node, completed, inherited)
    floor = node.min_grade if node.min_grade is not None else inherited
    statuses = [evaluate_tree(child, completed, floor) for child in node.items]
    if node.op == "all":
        if Tri.NOT_MET in statuses:
            return Tri.NOT_MET
        return Tri.UNKNOWN if Tri.UNKNOWN in statuses else Tri.MET
    if Tri.MET in statuses:
        return Tri.MET
    return Tri.UNKNOWN if Tri.UNKNOWN in statuses else Tri.NOT_MET


MAX_OPTIONS = 4  # per clause: enough to choose from, short enough to read
_PRUNE_AT = 8  # intermediate cap so a big AND of ORs can't blow up


def _grade_label(grade: int) -> str:
    return f"{grade}%+"


def _needs(node: Node, completed: Completed, inherited: int | None = None) -> list[tuple[str, ...]]:
    """
    Alternative sets of courses that would still be needed to satisfy the node.

    [()] means nothing is needed. UNKNOWN leaves count as satisfied here
    (their missing grade is reported separately), so the options only list
    real gaps. Sorted smallest first so the cheapest path leads.
    """
    if isinstance(node, CourseLeaf):
        status = _leaf_status(node, completed, inherited)
        if status is not Tri.NOT_MET:
            return [()]
        needed = node.min_grade if node.min_grade is not None else inherited
        if node.course in completed and needed is not None:
            return [(f"retake {node.course} for {_grade_label(needed)}",)]
        suffix = f" ({_grade_label(needed)})" if needed is not None else ""
        return [(f"{node.course}{suffix}",)]
    floor = node.min_grade if node.min_grade is not None else inherited
    child_needs = [_needs(child, completed, floor) for child in node.items]
    if node.op == "any":
        merged = [option for options in child_needs for option in options]
    else:
        merged = [()]
        for options in child_needs:
            merged = _prune([tuple(dict.fromkeys(a + b)) for a in merged for b in options])
    return _prune(merged)


def _prune(options: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    unique = list(dict.fromkeys(options))
    unique.sort(key=len)
    # Drop any option that contains a smaller one: it asks for more than needed.
    kept: list[tuple[str, ...]] = []
    for option in unique:
        if not any(set(smaller) <= set(option) for smaller in kept):
            kept.append(option)
    return kept[:_PRUNE_AT]


def _satisfied_by(node: Node, completed: Completed, inherited: int | None = None) -> list[str]:
    """The completed courses that make a MET node true (first satisfying branch of each OR)."""
    if isinstance(node, CourseLeaf):
        grade = completed.get(node.course)
        return [f"{node.course} ({grade}%)" if grade is not None else node.course]
    floor = node.min_grade if node.min_grade is not None else inherited
    if node.op == "all":
        return [item for child in node.items for item in _satisfied_by(child, completed, floor)]
    for child in node.items:
        if evaluate_tree(child, completed, floor) is Tri.MET:
            return _satisfied_by(child, completed, floor)
    return []


def _grades_needed(node: Node, completed: Completed, inherited: int | None = None) -> list[str]:
    """Taken courses whose grade matters but wasn't supplied."""
    if isinstance(node, CourseLeaf):
        if _leaf_status(node, completed, inherited) is Tri.UNKNOWN:
            needed = node.min_grade if node.min_grade is not None else inherited
            return [f"{node.course} (needs {_grade_label(needed or 0)}, grade not given)"]
        return []
    floor = node.min_grade if node.min_grade is not None else inherited
    return [need for child in node.items for need in _grades_needed(child, completed, floor)]


@dataclass
class ClauseCheck:
    """One top-level requirement of a prerequisite (the AND of the calendar text)."""

    status: Tri
    detail: str
    options: list[list[str]] = field(default_factory=list)
    needs_grade: list[str] = field(default_factory=list)


@dataclass
class PrereqCheck:
    verdict: Tri
    clauses: list[ClauseCheck]
    notes: list[str]
    source_text: str
    parse_status: str
    # Verdict of the parsed part alone, only for "partial" entries (the
    # headline verdict is UNKNOWN there because something wasn't parsed).
    parsed_verdict: Tri | None = None
    unparsed: list[str] = field(default_factory=list)


def _check_clause(node: Node, completed: Completed) -> ClauseCheck:
    status = evaluate_tree(node, completed)
    if status is Tri.MET:
        return ClauseCheck(status, "met by " + ", ".join(_satisfied_by(node, completed)))
    needs_grade = _grades_needed(node, completed) if status is Tri.UNKNOWN else []
    options: list[list[str]] = []
    if status is Tri.NOT_MET:
        options = [list(option) for option in _needs(node, completed)[:MAX_OPTIONS]]
    if status is Tri.UNKNOWN:
        return ClauseCheck(status, "can't tell: a grade is needed", needs_grade=needs_grade)
    return ClauseCheck(status, "not met", options=options)


def check_prereq_entry(entry: PrereqEntry, completed: Completed) -> PrereqCheck:
    """Evaluate one prerequisite entry for a student; UNKNOWN whenever the parse can't be trusted."""
    notes = list(entry.notes)
    base = {"notes": notes, "source_text": entry.source_text, "parse_status": entry.parse_status, "unparsed": entry.unparsed}
    if not entry.source_text.strip() or is_no_prereq_text(entry.source_text):
        return PrereqCheck(Tri.MET, [], **base)
    if entry.tree is None or entry.parse_status == "failed":
        # Nothing structured to evaluate: the raw text is all we can offer.
        return PrereqCheck(Tri.UNKNOWN, [], **base)
    tree = entry.tree
    top_level = tree.items if isinstance(tree, Group) and tree.op == "all" and tree.min_grade is None else [tree]
    clauses = [_check_clause(clause, completed) for clause in top_level]
    tree_verdict = evaluate_tree(tree, completed)
    if entry.parse_status != "ok":
        # A partial parse can't prove "met" or "not met", but its parsed part is still informative.
        return PrereqCheck(Tri.UNKNOWN, clauses, parsed_verdict=tree_verdict, **base)
    return PrereqCheck(tree_verdict, clauses, **base)


# ── "None" and other no-prerequisite text ───────────────────────────────────
_NO_PREREQ_TEXTS = frozenset({"none", "n/a", "nil", "no prerequisite", "no prerequisites"})


def is_no_prereq_text(text: str) -> bool:
    """True for the placeholder strings the catalog uses when a course has no prerequisite."""
    return (text or "").strip().rstrip(".").casefold() in _NO_PREREQ_TEXTS


# ── Program requirements: schema ────────────────────────────────────────────
class CourseSetRule(BaseModel):
    """A requirement expressed as named courses (an all/any tree), e.g. 'ECO200Y1 OR ECO204Y1'."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["course_set"] = "course_set"
    tree: Node


class CreditsFromRule(BaseModel):
    """'N credits from <filter>'. A course qualifies if it is in `codes`, or is in `departments` within the level bounds."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["credits_from"] = "credits_from"
    credits: float
    departments: list[str] = Field(default_factory=list)
    min_level: int | None = None
    max_level: int | None = None
    codes: list[str] = Field(default_factory=list)
    exclude_codes: list[str] = Field(default_factory=list)
    # Label only ("Group A"); the courses themselves must be in `codes`/`departments`.
    group: str | None = None


class UnstructuredRule(BaseModel):
    """Anything we couldn't express safely: shown to the student as the calendar's own text."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["unstructured"] = "unstructured"
    reason: str | None = None


Rule = Annotated[Union[CourseSetRule, CreditsFromRule, UnstructuredRule], Field(discriminator="kind")]


class ProgramRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section: str
    source_text: str
    rule: Rule


class ProgramRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    program_code: str
    name: str
    requirements: list[ProgramRequirement]


# ── Program requirements: validator ─────────────────────────────────────────
def _number_in_text(value: float, text: str) -> bool:
    # "1" and "1.0" are the same credit total in the calendar; the lookarounds
    # keep 0.5 from matching inside "10.5" and 1 from matching "1.5".
    candidates = {f"{value:g}", f"{value:.1f}"}
    pattern = "|".join(re.escape(candidate) for candidate in candidates)
    return re.search(rf"(?<![\d.])(?:{pattern})(?!\d|\.\d)", text) is not None


def _check_credits_rule(rule: CreditsFromRule, text: str) -> list[str]:
    problems: list[str] = []
    if rule.credits <= 0:
        problems.append("credits must be positive")
    elif not _number_in_text(rule.credits, text):
        problems.append(f"{rule.credits:g} credits is not in the text")
    source_codes = set(find_course_codes(text))
    for code in [*rule.codes, *rule.exclude_codes]:
        if code not in source_codes:
            problems.append(f"{code} is not in the source text")
    for department in rule.departments:
        if not re.fullmatch(r"[A-Z]{3}", department) or not re.search(rf"(?<![A-Za-z]){department}(?![A-Za-z])", text):
            problems.append(f"department {department} is not in the source text")
    for level in (rule.min_level, rule.max_level):
        if level is not None and str(level) not in text:
            problems.append(f"level {level} is not in the source text")
    if not (rule.codes or rule.departments or rule.min_level or rule.max_level):
        problems.append("no course filter (codes, departments or level)")
    elif not (rule.codes or rule.departments):
        # "including 2.0 credits at the 300+ level" constrains courses that also
        # fill other requirements, and we count each course once.
        problems.append("a level-only requirement overlaps other requirements, so it can't be counted separately")
    if rule.group and not (rule.codes or rule.departments):
        # A group label alone points at courses defined elsewhere; levels by
        # themselves would match far more courses than the group holds.
        problems.append("a named group needs its courses spelled out (codes or departments)")
    return problems


def build_program_requirement(
    section: str, source_text: str, rule: Rule, *, context_text: str = ""
) -> ProgramRequirement:
    """
    Keep a candidate rule only if the source text backs it; else make it unstructured.

    context_text is the section heading, which often holds the credit total
    ("ECO Electives, 1.0 credit") that the line itself leaves out.
    """
    problems: list[str] = []
    if isinstance(rule, CourseSetRule):
        problems = check_tree(rule.tree, source_text)
        missing = sorted(set(find_course_codes(source_text)) - tree_codes(rule.tree))
        if missing:
            # Unlike prerequisites there are no notes to hold the leftovers.
            problems.append(f"codes in the line but not in the rule: {', '.join(missing)}")
    elif isinstance(rule, CreditsFromRule):
        problems = _check_credits_rule(rule, f"{source_text} {context_text}")
    if problems:
        rule = UnstructuredRule(reason="; ".join(problems))
    return ProgramRequirement(section=section, source_text=source_text, rule=rule)


# ── Program requirements: progress ──────────────────────────────────────────
@dataclass
class RequirementResult:
    section: str
    source_text: str
    status: str  # "met" | "partly met" | "not met" | "can't check"
    detail: str


def _qualifies(code: str, rule: CreditsFromRule) -> bool:
    if code in rule.exclude_codes:
        return False
    if code in rule.codes:
        return True
    if not rule.departments and rule.codes:
        return False
    if rule.departments and course_department(code) not in rule.departments:
        return False
    level = course_level(code)
    if (rule.min_level or rule.max_level) and level is None:
        return False
    if rule.min_level and level < rule.min_level:  # type: ignore[operator]
        return False
    # "300-/400-level" means up to and including the 400s.
    if rule.max_level and level > rule.max_level + 99:  # type: ignore[operator]
        return False
    return True


def _credits_detail(rule: CreditsFromRule, counted: float, courses: list[str]) -> str:
    listed = f": {', '.join(courses)}" if courses else ""
    return f"{min(counted, rule.credits):.1f} of {rule.credits:.1f} credits{listed}"


def _evaluate_one(requirement: ProgramRequirement, available: list[str]) -> tuple[RequirementResult, list[str]]:
    """Evaluate a single rule against unused courses; returns the result and the courses it consumed."""
    rule = requirement.rule

    def result(status: str, detail: str) -> RequirementResult:
        return RequirementResult(requirement.section, requirement.source_text, status, detail)

    if isinstance(rule, UnstructuredRule):
        return result("can't check", f"can't check automatically; calendar text: {requirement.source_text}"), []

    if isinstance(rule, CourseSetRule):
        completed = {code: None for code in available}
        status = evaluate_tree(rule.tree, completed)
        if status is Tri.MET:
            return result("met", "met by " + ", ".join(_satisfied_by(rule.tree, completed))), [
                item.split(" ")[0] for item in _satisfied_by(rule.tree, completed)
            ]
        if status is Tri.UNKNOWN:
            needs = "; ".join(_grades_needed(rule.tree, completed))
            return result("can't check", f"needs grades the progress check doesn't have: {needs}"), []
        clauses = rule.tree.items if isinstance(rule.tree, Group) and rule.tree.op == "all" else [rule.tree]
        done = [clause for clause in clauses if evaluate_tree(clause, completed) is Tri.MET]
        options = [" + ".join(option) for option in _needs(rule.tree, completed)[:MAX_OPTIONS]]
        missing = "still needed, one of: " + " | ".join(options)
        return result("partly met" if done else "not met", missing), []

    # CreditsFromRule: take qualifying courses until the credit total is reached,
    # so surplus courses stay free for later requirements.
    chosen: list[str] = []
    total = 0.0
    for code in available:
        if total >= rule.credits:
            break
        if _qualifies(code, rule):
            chosen.append(code)
            total += credit_weight(code)
    detail = _credits_detail(rule, total, chosen)
    if total >= rule.credits:
        return result("met", detail), chosen
    return result("partly met" if total > 0 else "not met", detail), chosen if total > 0 else []


def _priority(requirement: ProgramRequirement) -> int:
    rule = requirement.rule
    if isinstance(rule, CourseSetRule):
        return 0
    if isinstance(rule, CreditsFromRule) and rule.codes:
        return 1
    return 2


def evaluate_program(program: ProgramRequirements, completed_codes: list[str]) -> list[RequirementResult]:
    """
    One result per requirement, in the calendar's order.

    Courses are counted greedily and never twice within a program. Named-course
    requirements are evaluated first, then explicit code lists, then broad
    "credits from" filters, so a broad elective can't steal a course a
    specific requirement needs. Greedy is not optimal: a course that could fill
    either of two broad requirements goes to whichever is evaluated first,
    which can under-report progress when requirements overlap.
    """
    unique = list(dict.fromkeys(code.upper() for code in completed_codes))
    results: dict[int, RequirementResult] = {}
    used: set[str] = set()
    order = sorted(range(len(program.requirements)), key=lambda index: (_priority(program.requirements[index]), index))
    for index in order:
        available = [code for code in unique if code not in used]
        result, consumed = _evaluate_one(program.requirements[index], available)
        used.update(consumed)
        results[index] = result
    return [results[index] for index in range(len(program.requirements))]


# ── Loaders ─────────────────────────────────────────────────────────────────
def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        # A corrupt data file should stop startup loudly, not look "missing".
        raise ValueError(f"{path.name} is not valid JSON: {error}") from error


def load_prereq_entries(path: Path = PREREQ_TREES_FILE) -> dict[str, PrereqEntry] | None:
    """source text -> entry, or None when the data file hasn't been built yet."""
    raw = _read_json(Path(path))
    if raw is None:
        return None
    entries = (PrereqEntry.model_validate(item) for item in raw.get("entries", []))
    return {entry.source_text: entry for entry in entries}


def load_program_requirements(path: Path = PROGRAM_REQUIREMENTS_FILE) -> dict[str, ProgramRequirements] | None:
    """program code -> requirements, or None when the data file hasn't been built yet."""
    raw = _read_json(Path(path))
    if raw is None:
        return None
    programs = (ProgramRequirements.model_validate(item) for item in raw.get("programs", []))
    return {program.program_code: program for program in programs}
