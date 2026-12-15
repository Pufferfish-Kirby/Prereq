"""
parse_requirements.py - one-time offline job: prerequisite text and program
requirement lines -> checked structured data.

Why offline: the advisor's check_prereqs / program_progress tools must be exact,
and a model reading prose at chat time is not. So Sonnet reads each distinct
string ONCE here, every answer is validated in plain code (requirements_data),
and only validated data is written to app/data/. Chat time never calls a model
for this.

Steps (run from backend/ with the venv's Python; each is separate and resumable):
    python scripts/parse_requirements.py --pilot 25     # sync, hardest strings, prints results, writes nothing
    python scripts/parse_requirements.py --submit       # Batches API (50% off); batch id -> .parse_requirements_batch.json
    python scripts/parse_requirements.py --collect      # fetch results, validate, write the two JSON files
    python scripts/parse_requirements.py --collect --wait 30   # poll up to 30 minutes first

Strings that are pure calendar notation ("ECO101H1/ ECO105Y1, MAT133Y1") are
parsed in code and never sent to the model. Real API calls cost money; every
step prints its cost from the usage the API reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Make backend/ importable when run as `python scripts/parse_requirements.py`.
sys.path.insert(0, str(Path(__file__).parent.parent))

from pydantic import BaseModel, ConfigDict, ValidationError  # noqa: E402

from requirements_data import (  # noqa: E402
    CourseSetRule,
    CreditsFromRule,
    PrereqEntry,
    ProgramRequirement,
    ProgramRequirements,
    UnstructuredRule,
    build_prereq_entry,
    build_program_requirement,
    find_course_codes,
    is_no_prereq_text,
    parse_expression,
    parse_plain_prereq,
)

MODEL = "claude-sonnet-5-5"
BACKEND = Path(__file__).parent.parent

# Sonnet 5.5 list prices, $ per million tokens; the Batches API is half price.
PRICE_INPUT, PRICE_OUTPUT = 2.00, 10.00
PRICE_CACHE_READ, PRICE_CACHE_WRITE = 0.10, 2.50
BATCH_DISCOUNT = 0.5

# Thinking tokens share max_tokens, so leave room well beyond the JSON itself.
MAX_TOKENS = 16000
# One request per program overflows for the biggest ones (200+ lines), so
# lines go out in chunks that keep every answer comfortably inside max_tokens.
LINES_PER_REQUEST = 60
SUMMARY_CHARS = 1500

_SECTION_ORDER = ("first_year", "second_year", "third_year", "fourth_year", "upper_years")


@dataclass(frozen=True)
class Paths:
    courses: Path
    programs: Path
    prereq_out: Path
    program_out: Path
    batch_file: Path


DEFAULT_PATHS = Paths(
    courses=BACKEND / "courses_all_enriched.json",
    programs=BACKEND / "app" / "data" / "programs.json",
    prereq_out=BACKEND / "app" / "data" / "prereq_trees.json",
    program_out=BACKEND / "app" / "data" / "program_requirements_structured.json",
    batch_file=BACKEND / ".parse_requirements_batch.json",
)


# ── Prompts and schemas ─────────────────────────────────────────────────────
# Structured outputs can't express a recursive tree, so the model writes the
# tree as one short expression string that requirements_data.parse_expression
# turns into a tree (and rejects if it is malformed).
PREREQ_SYSTEM = """You convert University of Toronto course prerequisite text into a checkable structure.

Reply as JSON: {"expr": <string or null>, "notes": [<strings>], "unparsed": [<strings>]}.

Calendar notation: "/" means OR and binds tighter than "," and ";" which both mean AND. Parentheses and square brackets group. A percentage in parentheses, such as (63%), is a minimum grade for the course or group immediately before it. The words "and" / "or" work like the symbols.

expr syntax: all(...) is AND, any(...) is OR, a single course is its code (ECO101H1). Put a minimum grade after a course or after a group's closing parenthesis with @: ECO101H1@63, all(MAT135H1, MAT136H1)@60. Nest as deep as the text needs. A prerequisite that is one course is just that code. Example: "(ECO101H1(63%), ECO102H1(63%))/ ECO105Y1(80%); MAT133Y1/ MAT135H1" is all(any(all(ECO101H1@63, ECO102H1@63), ECO105Y1@80), any(MAT133Y1, MAT135H1)).

Rules:
- Use only course codes written in the text, spelled exactly as written (other campuses' codes such as BIO152H5 or PSYA01H3 are valid). Never invent a code or a grade. A grade is only the one the text states for that course.
- Every course the general requirement names belongs in expr, even when other conditions share its sentence ("TRN303H1. Students must be in the final year..." is expr TRN303H1 plus a note).
- notes holds what the student must check themselves, copied from the text: permission of the department or instructor, credit totals with no course list ("4.0 credits"), program enrolment, grade averages and similar. Keep the courses of a note's clause in the note text, not in expr.
- A clause that applies only to some students (for example "Prerequisite for Faculty of Applied Science and Engineering students: ...") is not part of expr. Copy the whole clause into notes.
- "or permission of ..." is an alternative route: keep expr for the courses and put the permission wording in notes.
- unparsed holds any part of the general requirement that names courses but that you cannot express as all/any safely: "1.0 credit from A, B, C" clauses, text with unbalanced brackets, alternatives you can't place. Copy that text exactly. Prefer unparsed over guessing; an honest gap is better than a wrong tree.
- Advice that sets no condition ("Students are encouraged to contact the department") is neither expr nor a note.
- If the text names no course, expr is null.
- Reply with the JSON only.
"""

PREREQ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "expr": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "notes": {"type": "array", "items": {"type": "string"}},
        "unparsed": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["expr", "notes", "unparsed"],
}

PROGRAM_SYSTEM = """You convert University of Toronto program requirement lines into checkable rules.

You get a program name, its summary, and numbered lines. For EVERY numbered line reply with one object in "lines", using the line's number as id, with one of three kinds:

1. course_set - the line names specific courses with AND/OR. Put the tree in expr: all(...) is AND, any(...) is OR, a course is its code. In these lines "/" and "OR" are OR and bind tighter than "," "and" ";" which are AND, unless parentheses say otherwise. Example: "(ECO101H1 and ECO102H1) OR ECO105Y1" is any(all(ECO101H1, ECO102H1), ECO105Y1). A minimum grade is written @63 after a course or group, only if the line states it.
2. credits_from - the line asks for an amount of credit from a pool of courses ("1.0 credit from 300+ level ECO courses"). Fill credits (the number written in the line, or in the section heading shown beside it when the line omits it), plus the pool: departments (3-letter prefixes written in the line), min_level / max_level (100, 200, 300 or 400 as written; "300-/400-level" is min_level 300, max_level 400; "300+" is min_level 300), codes (explicit course list), exclude_codes (courses the line excludes), group (a label such as "Group A" if the line names one, else null).
3. unstructured - anything else: prose, notes, choices that depend on other lines or groups ("except those in Group B"), approvals, grade averages, "n credits from groups A and B" and so on. Use it whenever a rule can't be written without guessing. A wrong rule is worse than none.

Rules: use only codes, departments, levels and credit amounts that appear in the line (or the credit total in the section heading). Never invent them. For kinds that don't use a field, send null (or an empty list). Do not skip any line."""

PROGRAM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "integer"},
                    "kind": {"type": "string", "enum": ["course_set", "credits_from", "unstructured"]},
                    "expr": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "credits": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                    "departments": {"type": "array", "items": {"type": "string"}},
                    "min_level": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "max_level": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "codes": {"type": "array", "items": {"type": "string"}},
                    "exclude_codes": {"type": "array", "items": {"type": "string"}},
                    "group": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "required": [
                    "id", "kind", "expr", "credits", "departments", "min_level",
                    "max_level", "codes", "exclude_codes", "group",
                ],
            },
        }
    },
    "required": ["lines"],
}


class _PrereqReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expr: str | None
    notes: list[str]
    unparsed: list[str]


class _ProgramLineReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int
    kind: str
    expr: str | None
    credits: float | None
    departments: list[str]
    min_level: int | None
    max_level: int | None
    codes: list[str]
    exclude_codes: list[str]
    group: str | None


class _ProgramReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lines: list[_ProgramLineReply]


# ── Planning: what needs the model ──────────────────────────────────────────
@dataclass(frozen=True)
class Line:
    id: int
    section: str
    heading: str
    text: str


@dataclass
class ProgramJob:
    code: str
    name: str
    summary: str
    lines: list[Line]
    # Lines settled in code (plain notation, or nothing checkable): never sent to the model.
    resolved: dict[int, ProgramRequirement] = field(default_factory=dict)

    @property
    def to_ask(self) -> list[Line]:
        return [line for line in self.lines if line.id not in self.resolved]


@dataclass
class Work:
    deterministic_prereqs: dict[str, PrereqEntry]
    llm_prereqs: list[str]  # sorted, so a custom_id always maps to the same string
    programs: list[ProgramJob]


def _option_text(options: list[list[str]]) -> str:
    # Same shape program_data formats for Claude: OR between options, a
    # parenthesised AND inside an option.
    return " OR ".join("(" + ", ".join(o) + ")" if len(o) > 1 else o[0] for o in options if o)


def _requirement_texts(items: list[Any]) -> list[str]:
    texts: list[str] = []
    for item in items or []:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            options = _option_text(item.get("options") or [])
            text = f"{item.get('text', '').strip()}: {options}" if options else str(item.get("text", "")).strip()
        else:
            continue
        if text:
            texts.append(text)
    return texts


def program_lines(program: dict) -> list[Line]:
    """Flatten a program's completion requirements into numbered, section-tagged lines."""
    completion = program.get("completion_requirements") or {}
    lines: list[Line] = []

    def add(section: str, heading: str, text: str) -> None:
        text = (text or "").strip()
        if text:
            lines.append(Line(len(lines) + 1, section, heading, text))

    for section in _SECTION_ORDER:
        block = completion.get(section)
        if not isinstance(block, dict):
            continue
        heading = block.get("heading") or section
        for text in _requirement_texts(block.get("requirements")):
            add(section, heading, text)
        add(section, heading, block.get("description") or "")
        for group in block.get("groups") or []:
            add(section, heading, f"{group.get('name', 'Group')}: {group.get('courses', '')}")
        for criterion in block.get("criteria") or []:
            add(section, heading, criterion)
        add(section, heading, block.get("integrative_activity") or "")
    top = completion.get("requirements")
    if isinstance(top, list):
        for text in _requirement_texts(top):
            add("requirements", "", text)
    return lines


def _settle_in_code(line: Line) -> ProgramRequirement | None:
    """Plain notation parses in code; a line with no code, credit or level has nothing to check."""
    tree = parse_plain_prereq(line.text)
    if tree is not None:
        return build_program_requirement(line.section, line.text, CourseSetRule(tree=tree), context_text=line.heading)
    if not find_course_codes(line.text) and not re.search(r"credit|level", line.text, re.IGNORECASE):
        reason = "the line names no course, credit amount or level"
        return ProgramRequirement(section=line.section, source_text=line.text, rule=UnstructuredRule(reason=reason))
    return None


def plan_job(program: dict) -> ProgramJob:
    summary = ((program.get("completion_requirements") or {}).get("summary") or "")[:SUMMARY_CHARS]
    job = ProgramJob(program["program_code"], program.get("name", ""), summary, program_lines(program))
    for line in job.lines:
        settled = _settle_in_code(line)
        if settled is not None:
            job.resolved[line.id] = settled
    return job


def plan_work(paths: Paths) -> Work:
    courses = json.loads(paths.courses.read_text(encoding="utf-8"))
    programs = json.loads(paths.programs.read_text(encoding="utf-8"))
    distinct = sorted({c["prerequisites"] for c in courses if (c.get("prerequisites") or "").strip()})
    deterministic: dict[str, PrereqEntry] = {}
    llm: list[str] = []
    for text in distinct:
        if is_no_prereq_text(text):
            deterministic[text] = build_prereq_entry(text, None, [])
            continue
        tree = parse_plain_prereq(text)
        entry = build_prereq_entry(text, tree, []) if tree is not None else None
        # Only a fully validated plain parse is trusted; anything else goes to the model.
        if entry is not None and entry.parse_status == "ok":
            deterministic[text] = entry
        else:
            llm.append(text)
    return Work(deterministic, llm, [plan_job(program) for program in programs])


def hardest_first(strings: list[str]) -> list[str]:
    """Order strings by how likely they are to trip a parser: long, bracketed, wordy."""

    def score(text: str) -> int:
        prose_words = len(re.findall(r"\b[a-z]{4,}\b", text))
        return len(text) + 25 * sum(text.count(char) for char in "([%") + 15 * prose_words

    return sorted(strings, key=score, reverse=True)


def chunk_lines(lines: list[Line]) -> list[list[Line]]:
    return [lines[start : start + LINES_PER_REQUEST] for start in range(0, len(lines), LINES_PER_REQUEST)]


# ── Requests ────────────────────────────────────────────────────────────────
def _base_params(system: str, schema: dict[str, Any], prompt: str) -> dict[str, Any]:
    # No temperature/top_p/top_k or prefill: Sonnet 5.5 rejects them (400).
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
        # Accuracy over cost for a one-time job, hence effort "high".
        "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": schema}},
    }


def build_prereq_request(text: str) -> dict[str, Any]:
    # Tags fence the calendar text so it is read as data, not as instructions.
    prompt = f"<prerequisite_text>\n{text}\n</prerequisite_text>"
    return _base_params(PREREQ_SYSTEM, PREREQ_SCHEMA, prompt)


def build_program_request(job: ProgramJob, chunk: list[Line]) -> dict[str, Any]:
    body = "\n".join(
        f"[{line.id}] ({line.section}{' · ' + line.heading if line.heading else ''}) {line.text}" for line in chunk
    )
    prompt = (
        f"Program: {job.name} ({job.code})\nSummary: {job.summary or '(none)'}\n\n"
        f"Lines:\n{body}\n\nAnswer every line above."
    )
    return _base_params(PROGRAM_SYSTEM, PROGRAM_SCHEMA, prompt)


# ── Reading replies ─────────────────────────────────────────────────────────
def _reply_json(message: Any) -> tuple[Any | None, str | None]:
    """The parsed JSON of a reply, or (None, reason). Reads blocks by type: thinking comes first."""
    if message is None:
        return None, "no result"
    if getattr(message, "stop_reason", None) in ("refusal", "max_tokens"):
        return None, f"stop_reason={message.stop_reason}"
    text = next((block.text for block in message.content if block.type == "text"), "")
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        return None, "reply was not valid JSON"


def _failed(source_text: str, reason: str) -> PrereqEntry:
    return PrereqEntry(source_text=source_text, tree=None, notes=[], parse_status="failed", problems=[reason])


def entry_from_message(source_text: str, message: Any) -> PrereqEntry:
    """Turn one model reply into a validated entry; every failure becomes a 'failed' entry."""
    raw, reason = _reply_json(message)
    if raw is None:
        return _failed(source_text, reason or "no result")
    try:
        reply = _PrereqReply.model_validate(raw)
        tree = parse_expression(reply.expr) if reply.expr else None
    except (ValidationError, ValueError) as error:
        return _failed(source_text, f"unusable reply: {str(error)[:150]}")
    return build_prereq_entry(source_text, tree, reply.notes, reply.unparsed)


def _unstructured(line: Line, reason: str) -> ProgramRequirement:
    return ProgramRequirement(section=line.section, source_text=line.text, rule=UnstructuredRule(reason=reason))


def _requirement_from_reply(line: Line, reply: _ProgramLineReply) -> ProgramRequirement:
    try:
        if reply.kind == "course_set" and reply.expr:
            rule: Any = CourseSetRule(tree=parse_expression(reply.expr))
        elif reply.kind == "credits_from" and reply.credits is not None:
            rule = CreditsFromRule(
                credits=reply.credits, departments=reply.departments, min_level=reply.min_level,
                max_level=reply.max_level, codes=reply.codes, exclude_codes=reply.exclude_codes, group=reply.group,
            )
        else:
            return _unstructured(line, "the model marked it unstructured" if reply.kind == "unstructured" else "incomplete rule")
    except ValueError as error:
        return _unstructured(line, f"unusable rule: {str(error)[:150]}")
    return build_program_requirement(line.section, line.text, rule, context_text=line.heading)


def apply_program_reply(job: ProgramJob, chunk: list[Line], message: Any) -> dict[int, ProgramRequirement]:
    """Validated requirements for the asked lines; any problem leaves a line unstructured."""
    raw, reason = _reply_json(message)
    replies: dict[int, _ProgramLineReply] = {}
    if raw is not None:
        try:
            replies = {item.id: item for item in _ProgramReply.model_validate(raw).lines}
        except ValidationError as error:
            reason = f"unusable reply: {str(error)[:150]}"
    results: dict[int, ProgramRequirement] = {}
    for line in chunk:
        reply = replies.get(line.id)
        if reply is None:
            results[line.id] = _unstructured(line, reason or "no answer for this line")
        else:
            results[line.id] = _requirement_from_reply(line, reply)
    return results


def assemble(job: ProgramJob, answers: dict[int, ProgramRequirement]) -> ProgramRequirements:
    """Merge code-settled and model-answered lines back into the calendar's order."""
    requirements = []
    for line in job.lines:
        found = job.resolved.get(line.id) or answers.get(line.id)
        requirements.append(found or _unstructured(line, "no answer from the model"))
    return ProgramRequirements(program_code=job.code, name=job.name, requirements=requirements)


# ── Cost ────────────────────────────────────────────────────────────────────
def message_cost(usage: Any, *, batch: bool = False) -> float:
    """Dollar cost of one reply from its usage object (None token counts count as 0)."""

    def tokens(name: str) -> int:
        return getattr(usage, name, None) or 0

    dollars = (
        tokens("input_tokens") * PRICE_INPUT
        + tokens("output_tokens") * PRICE_OUTPUT
        + tokens("cache_read_input_tokens") * PRICE_CACHE_READ
        + tokens("cache_creation_input_tokens") * PRICE_CACHE_WRITE
    ) / 1_000_000
    return dollars * (BATCH_DISCOUNT if batch else 1.0)


# ── Pilot ───────────────────────────────────────────────────────────────────
def _count(statuses: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for status in statuses:
        counts[status] = counts.get(status, 0) + 1
    return counts


def run_pilot(
    client: Any, work: Work, *, prereq_count: int, program_count: int, out: Callable[[str], None] = print
) -> dict[str, Any]:
    """
    Synchronous trial on the hardest strings; prints each result, writes no files.

    Use it to tune the prompt: if the validator rejects many results, fix the
    prompt before paying for the full batch. Also extrapolates the batch cost.
    """
    statuses: list[str] = []
    cost = 0.0
    prereq_cost = 0.0
    asked = hardest_first(work.llm_prereqs)[:prereq_count]
    for text in asked:
        message = client.messages.create(**build_prereq_request(text))
        spent = message_cost(message.usage)
        cost += spent
        prereq_cost += spent
        entry = entry_from_message(text, message)
        statuses.append(entry.parse_status)
        out(f"[{entry.parse_status}] {text[:300]}")
        out(f"    tree: {entry.tree.model_dump_json() if entry.tree else None}")
        out(f"    notes: {entry.notes}")
        if entry.problems:
            out(f"    PROBLEMS: {entry.problems}")

    program_cost = 0.0
    chunks_run = 0
    rule_kinds: list[str] = []
    jobs = sorted((job for job in work.programs if job.to_ask), key=lambda job: len(job.to_ask))
    if program_count and jobs:
        step = max(len(jobs) // program_count, 1)
        picked = jobs[::step][:program_count]
    else:
        picked = []
    for job in picked:
        chunk = chunk_lines(job.to_ask)[0]
        message = client.messages.create(**build_program_request(job, chunk))
        spent = message_cost(message.usage)
        cost += spent
        program_cost += spent
        chunks_run += 1
        answers = apply_program_reply(job, chunk, message)
        out(f"-- {job.name} ({job.code}): {len(chunk)} lines asked")
        for line in chunk:
            requirement = answers[line.id]
            rule_kinds.append(requirement.rule.kind)
            detail = requirement.rule.model_dump_json()
            out(f"   [{line.id}] {line.text[:120]}\n        -> {detail[:300]}")

    # Full-run estimate from the pilot's per-call averages, at batch prices.
    all_chunks = sum(len(chunk_lines(job.to_ask)) for job in work.programs)
    estimate = 0.0
    if asked:
        estimate += prereq_cost / len(asked) * len(work.llm_prereqs) * BATCH_DISCOUNT
    if chunks_run:
        estimate += program_cost / chunks_run * all_chunks * BATCH_DISCOUNT
    summary = {
        "status_counts": _count(statuses),
        "rule_counts": _count(rule_kinds),
        "cost": cost,
        "estimated_full_batch_cost": estimate,
    }
    out(f"Pilot: {summary}")
    return summary


# ── Batch submit / collect ──────────────────────────────────────────────────
def _fingerprint(work: Work) -> str:
    """A hash of everything that decides which custom_id means what."""
    digest = hashlib.sha256()
    digest.update(json.dumps(work.llm_prereqs).encode())
    for job in work.programs:
        digest.update(json.dumps([job.code, [line.text for line in job.to_ask]]).encode())
    return digest.hexdigest()


def _batch_requests(work: Work) -> list[dict[str, Any]]:
    requests = [
        {"custom_id": f"prereq-{index}", "params": build_prereq_request(text)}
        for index, text in enumerate(work.llm_prereqs)
    ]
    for job in work.programs:
        for index, chunk in enumerate(chunk_lines(job.to_ask)):
            requests.append({"custom_id": f"program-{job.code}-{index}", "params": build_program_request(job, chunk)})
    return requests


def submit_batch(client: Any, work: Work, paths: Paths) -> str:
    if paths.batch_file.exists():
        # Submitting twice would pay twice for identical work.
        raise RuntimeError(f"already submitted (see {paths.batch_file.name}); delete it only to start over")
    requests = _batch_requests(work)
    batch = client.messages.batches.create(requests=requests)
    paths.batch_file.write_text(
        json.dumps(
            {
                "batch_id": batch.id,
                "submitted_at": datetime.now(timezone.utc).isoformat(),
                "request_count": len(requests),
                "fingerprint": _fingerprint(work),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return batch.id


def collect_batch(
    client: Any, work: Work, paths: Paths, *, wait_seconds: int = 0, poll_seconds: int = 30,
    out: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """Fetch an ended batch, validate every reply, write both data files. None if not finished yet."""
    saved = json.loads(paths.batch_file.read_text(encoding="utf-8"))
    if saved["fingerprint"] != _fingerprint(work):
        raise RuntimeError("the data changed since the batch was submitted; ids no longer match the text")
    deadline = time.monotonic() + wait_seconds
    while True:
        batch = client.messages.batches.retrieve(saved["batch_id"])
        counts = batch.request_counts
        out(f"batch {saved['batch_id']}: {batch.processing_status} (processing {counts.processing}, succeeded {counts.succeeded}, errored {counts.errored})")
        if batch.processing_status == "ended":
            break
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_seconds)

    messages: dict[str, Any] = {}
    cost = 0.0
    for result in client.messages.batches.results(saved["batch_id"]):
        if result.result.type == "succeeded":
            messages[result.custom_id] = result.result.message
            cost += message_cost(result.result.message.usage, batch=True)

    entries = dict(work.deterministic_prereqs)
    for index, text in enumerate(work.llm_prereqs):
        entries[text] = entry_from_message(text, messages.get(f"prereq-{index}"))
    programs = []
    for job in work.programs:
        answers: dict[int, ProgramRequirement] = {}
        for index, chunk in enumerate(chunk_lines(job.to_ask)):
            answers.update(apply_program_reply(job, chunk, messages.get(f"program-{job.code}-{index}")))
        programs.append(assemble(job, answers))

    ordered = [entries[text] for text in sorted(entries)]
    paths.prereq_out.write_text(
        json.dumps({"entries": [entry.model_dump() for entry in ordered]}, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    paths.program_out.write_text(
        json.dumps({"programs": [program.model_dump() for program in programs]}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    summary = {
        "status_counts": _count([entry.parse_status for entry in ordered]),
        "rule_counts": _count([req.rule.kind for program in programs for req in program.requirements]),
        "cost": cost,
    }
    out(f"Wrote {len(ordered)} prerequisite entries and {len(programs)} programs. {summary}")
    return summary


# ── CLI ─────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pilot", type=int, metavar="N", help="sync trial on the N hardest prerequisite strings")
    action.add_argument("--submit", action="store_true", help="submit the full Batches API job")
    action.add_argument("--collect", action="store_true", help="fetch results, validate, write the data files")
    parser.add_argument("--pilot-programs", type=int, default=3, metavar="M", help="programs to include in the pilot")
    parser.add_argument("--wait", type=int, default=0, metavar="MINUTES", help="with --collect: poll this long")
    args = parser.parse_args(argv)
    # Calendar text has zero-width spaces etc.; a Windows cp1252 console would crash mid-run.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import anthropic
    from dotenv import load_dotenv

    load_dotenv(BACKEND / ".env")
    client = anthropic.Anthropic()
    work = plan_work(DEFAULT_PATHS)
    print(
        f"{len(work.deterministic_prereqs)} prerequisite strings parsed in code, "
        f"{len(work.llm_prereqs)} need the model; "
        f"{sum(len(chunk_lines(job.to_ask)) for job in work.programs)} program requests."
    )
    if args.pilot is not None:
        run_pilot(client, work, prereq_count=args.pilot, program_count=args.pilot_programs)
    elif args.submit:
        print("Submitted batch", submit_batch(client, work, DEFAULT_PATHS))
    else:
        summary = collect_batch(client, work, DEFAULT_PATHS, wait_seconds=args.wait * 60)
        if summary is None:
            print("Batch still running; run --collect again later.")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
