"""
advisor_tools.py — lets the advisor look things up in our catalog mid-answer.

Before this, Claude could only use the ~10 courses we pre-fetched for each
message. If the right course wasn't in that sample, it said "that's the only
one" (the B3 no-prereqs bug). Now it also gets read-only tools over the
same real data, and a small loop that runs them:

    Claude replies with tool_use  ->  we run the tool  ->  send the result back
    ...repeat up to max_rounds...  ->  Claude writes the final answer

Kept separate from main.py so the eval script and tests can drive the loop
directly, and so this module never imports main (main imports it).
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from advisor_context import format_course, format_course_list, format_program
from program_data import search_programs_by_message
from requirements_data import (
    PrereqEntry,
    ProgramRequirements,
    Tri,
    check_prereq_entry,
    evaluate_program,
    find_course_codes,
    is_course_code,
)
from scoring import search_courses

# Type-only imports: the objects are passed in via CatalogData at runtime.
if TYPE_CHECKING:
    from program_data import Program
    from query_guard import QueryGuard
    from scoring import Course

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-5-5"

# Hard cap on results per search, whatever the model asks for. Ten full
# course blocks is already a few thousand tokens of context.
MAX_SEARCH_RESULTS = 10

# Sent with the last round of tool results, just before the tool-free call,
# so the model knows why it can't look anything else up.
TOOL_BUDGET_NOTE = "Tool budget used; answer from what you have."


# ── Tool definitions ────────────────────────────────────────────────────────
# Strict mode guarantees Claude's arguments match the schema exactly, so the
# code below never sees a missing key or a wrong type. Strict mode also needs
# every property listed in `required`, so "optional" params are typed as
# nullable (anyOf ... null) and Claude sends null when it has no value.
#
# This list is a module-level constant and must never be rebuilt or reordered
# per request: tools are the first thing in the prompt-cache prefix, so any
# byte change here would invalidate the cached system prompt behind it.
def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_courses",
        "description": (
            "Search Prereq's University of Toronto St. George Arts & Science course "
            "catalog and return full course blocks (prerequisites, exclusions, "
            "breadth, terms, AI difficulty/workload estimates). Results are real "
            "catalog data, formatted exactly like the course context you already have. "
            "Use this when the student wants more or different options than the "
            "context shows: another breadth category, level or term, 'any others?', "
            "or a topic the context doesn't cover. Filters combine with AND; several "
            "breadth numbers combine with OR. Leave query empty to list courses that "
            "just match the filters (intro-friendly order). Don't use it to check one "
            "named course — use get_course for that."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Topic words to match, e.g. 'machine learning' or 'urban "
                        "sociology'. Use an empty string when only the filters matter."
                    ),
                },
                "breadth_categories": _nullable({
                    "type": "array",
                    "items": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                    "description": (
                        "Arts & Science breadth categories 1-5 (B3/BR3 = 3). A course "
                        "matching any listed category passes."
                    ),
                }),
                "year": _nullable({
                    "type": "integer",
                    "enum": [1, 2, 3, 4],
                    "description": "Course level: 1 = 100-level (first year) ... 4 = 400-level.",
                }),
                "no_prereqs": {
                    "type": "boolean",
                    "description": (
                        "true keeps only courses whose calendar lists no prerequisites. "
                        "Such a course can still be restricted (e.g. 'open only to "
                        "first-year students'), so check its Restrictions line."
                    ),
                },
                "term": _nullable({
                    "type": "string",
                    "enum": ["Fall", "Winter"],
                    "description": (
                        "Keep courses offered in this term (full-year courses count for "
                        "both). Summer offerings aren't in our data."
                    ),
                }),
                "difficulty": _nullable({
                    "type": "string",
                    "enum": ["easy", "hard"],
                    "description": (
                        "Nudge the ranking toward easier or harder courses, using the "
                        "AI-estimated difficulty. Topic fit still matters most."
                    ),
                }),
                "exclude_codes": _nullable({
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Full course codes to leave out, e.g. ones already shown to the "
                        "student, so the search returns new options."
                    ),
                }),
                "top_n": _nullable({
                    "type": "integer",
                    "description": "How many courses to return (default and maximum 10).",
                }),
            },
            "required": [
                "query", "breadth_categories", "year", "no_prereqs",
                "term", "difficulty", "exclude_codes", "top_n",
            ],
        },
    },
    {
        "name": "get_course",
        "description": (
            "Look up one course by code and return its full catalog block. Use this "
            "when the student names a course that isn't in your context, or to check "
            "an exact fact (prerequisites, exclusions, breadth, terms) before stating "
            "it. Short codes work ('CSC108' finds CSC108H1). A retired code returns its "
            "replacement courses. An unknown code returns an error that lists nearby "
            "real codes: tell the student we don't have that course rather than "
            "describing it from memory."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "code": {"type": "string", "description": "A course code, e.g. 'ECO101H1' or 'CSC263'."},
            },
            "required": ["code"],
        },
    },
    {
        "name": "get_program",
        "description": (
            "Look up one UofT Arts & Science program (Specialist, Major or Minor) and "
            "return its enrolment rules and completion requirements from our data. "
            "Use this when the student asks about a program that isn't in your "
            "context, or asks how to get into one. Accepts a program code (e.g. "
            "'ASMAJ1689') or a name (e.g. 'Economics Minor'); a name returns the best "
            "match plus other close matches you can look up by code. Check that the "
            "match is the program the student meant."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "code_or_name": {
                    "type": "string",
                    "description": "Program code or name, e.g. 'Computer Science Major'.",
                },
            },
            "required": ["code_or_name"],
        },
    },
    {
        "name": "check_prereqs",
        "description": (
            "Check in code whether a student meets a course's prerequisites, from the "
            "courses they have completed. Use it for any 'can I take X?' / 'do I have "
            "the prerequisites for X?' / 'what am I missing for X?' question. Give every "
            "course the student says they completed, with its percentage grade when "
            "they gave one (null when they didn't). It returns a verdict (MET / NOT MET "
            "/ UNKNOWN), which courses satisfy or are still missing per clause, notes "
            "the student must check themselves, and the calendar's own prerequisite "
            "text. Explain the result; never recompute it. It does not check "
            "corequisites, exclusions or enrolment restrictions."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "course": {"type": "string", "description": "The course to check, e.g. 'ECO200Y1' or 'CSC263'."},
                "completed": {
                    "type": "array",
                    "description": "Courses the student has completed.",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "code": {"type": "string", "description": "Course code, e.g. 'ECO101H1' or 'ECO101'."},
                            "grade": _nullable({
                                "type": "integer",
                                "description": "Percentage grade (0-100), or null if the student didn't say.",
                            }),
                        },
                        "required": ["code", "grade"],
                    },
                },
            },
            "required": ["course", "completed"],
        },
    },
    {
        "name": "program_progress",
        "description": (
            "Check in code how far a student's completed courses go toward a program's "
            "requirements (Specialist, Major or Minor). Use it for 'what do I still "
            "need for the X minor?' / 'how close am I to the X major?'. Returns one line "
            "per requirement: MET, PARTLY MET (credits so far), NOT MET, or CAN'T CHECK "
            "(with the calendar text) when a requirement can't be checked automatically. "
            "Accepts a program code (e.g. 'ASMIN1478') or a name (e.g. 'Economics Minor'). Explain the "
            "result; never recompute it."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "program": {"type": "string", "description": "Program code or name, e.g. 'Economics Minor'."},
                "completed": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Codes of every course the student has completed, e.g. ['ECO101H1', 'ECO102H1'].",
                },
            },
            "required": ["program", "completed"],
        },
    },
]


# ── Running tools ───────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CatalogData:
    """
    The catalog objects the tools read, handed in by the caller.

    Passed in rather than imported from main because main imports this
    module: importing main back would be a circular import. It also lets
    tests build one from the real data without starting the web app.
    """

    courses: list[Course]
    code_to_course: dict[str, Course]
    guard: QueryGuard
    programs: list[Program]
    # Checked structured data from scripts/parse_requirements.py. None means
    # the JSON files aren't built, which the tools report instead of crashing.
    # Defaulted so tests and scripts that predate them still build CatalogData.
    prereq_entries: dict[str, PrereqEntry] | None = None
    program_requirements: dict[str, ProgramRequirements] | None = None


def _search_courses_tool(args: dict[str, Any], data: CatalogData) -> tuple[str, bool]:
    top_n = min(args.get("top_n") or MAX_SEARCH_RESULTS, MAX_SEARCH_RESULTS)
    breadth = set(args.get("breadth_categories") or []) or None
    query = (args.get("query") or "").strip()
    # ValueError (a bad term) propagates to run_tool, which reports it to Claude.
    results = search_courses(
        query,
        data.courses,
        top_n=max(top_n, 1),
        year=args.get("year"),
        breadth_categories=breadth,
        no_prereqs=bool(args.get("no_prereqs")),
        term=args.get("term"),
        difficulty_bias=args.get("difficulty"),
        exclude_codes=[code.upper() for code in args.get("exclude_codes") or []],
    )
    if not results:
        # Not an error: "nothing matches" is a real answer Claude should relay.
        return "No catalog courses match these filters. Try loosening one (term, level or query).", False
    header = f"search_courses results ({len(results)} courses, real catalog data):"
    return format_course_list(results, header=header), False


def _get_course_tool(args: dict[str, Any], data: CatalogData) -> tuple[str, bool]:
    raw = (args.get("code") or "").strip()
    # The query guard already knows how to expand short codes, spot retired
    # ones and suggest neighbours for unknown ones, so reuse it rather than
    # writing a second, slightly different code checker.
    checked = data.guard.check(raw)
    if checked.known_codes:
        blocks = [format_course(data.code_to_course[code]) for code in checked.known_codes[:5]]
        return "\n\n".join(blocks), False
    if checked.retired:
        lines = []
        for old, replacements in checked.retired.items():
            lines.append(f"{old} was retired; its replacement is {' + '.join(replacements)}:")
            lines.extend(format_course(data.code_to_course[code]) for code in replacements)
        return "\n\n".join(lines), False
    if checked.unknown_codes:
        # The guard's notes carry the "nearby codes" and "related" hints.
        return "Course not found. " + " ".join(checked.notes), True
    return (
        f"{raw!r} isn't a course code in Prereq's data. To find courses by topic, "
        f"use search_courses instead."
    ), True


def _lookup_program(key: str, data: CatalogData) -> tuple[Program | None, list[Program]]:
    """Best program for a code or name, plus other close matches (empty for an exact hit)."""
    # Exact code or exact name first: no embedding call, and no chance of a
    # semantic near-miss when the model already knows the precise program.
    for prog in data.programs:
        if key.upper() == prog.program_code.upper() or key.casefold() == prog.name.casefold():
            return prog, []
    matches = search_programs_by_message(key, data.programs, top_n=3)
    if not matches:
        return None, []
    best, *others = [prog for prog, _score in matches]
    return best, others


def _get_program_tool(args: dict[str, Any], data: CatalogData) -> tuple[str, bool]:
    key = (args.get("code_or_name") or "").strip()
    if not key:
        return "Give a program code or name.", True
    best, others = _lookup_program(key, data)
    if best is None:
        return f"No program in our data matches {key!r}. Try the official name, e.g. 'Economics Minor'.", True
    is_exact = key.upper() == best.program_code.upper() or key.casefold() == best.name.casefold()
    if is_exact:
        return format_program(best), False
    text = f"Best match for {key!r}:\n{format_program(best)}"
    if others:
        listed = "; ".join(f"{p.name} [{p.type}] ({p.program_code})" for p in others)
        text += f"\n\nOther close matches (look up by code for details): {listed}"
    return text, False


# ── Requirement checks (check_prereqs / program_progress) ───────────────────
_NOT_LOADED = (
    "{what} isn't loaded on this server (run scripts/parse_requirements.py to build it). "
    "{fallback}"
)
_PREREQ_FOOTER = (
    "Not checked by this tool: corequisites, exclusions, enrolment restrictions, and "
    "equivalent courses taken elsewhere (transfer credit)."
)


_SHORT_CODE_RE = re.compile(r"^(?:[A-Z]{3}\d{3}|[A-Z]{4}\d{2})$")


def _resolve_code(raw: str, data: CatalogData, known_elsewhere: Collection[str] = ()) -> str | None:
    """
    A full code stays as is (other campuses' codes are valid); a short one goes
    through the guard, then falls back to codes the thing being checked mentions.

    The fallback matters because many codes named in prerequisite text (STA247H1)
    aren't in our catalog, so the guard can't expand "STA247". Several matches
    (CSC236H1 / CSC236H5) prefer the St. George suffixes a student means.
    """
    code = raw.strip().upper()
    if is_course_code(code):
        return code
    known = data.guard.check(raw).known_codes
    if len(known) == 1:
        return known[0]
    compact = re.sub(r"[\s\-]", "", code)
    if _SHORT_CODE_RE.match(compact):
        matches = sorted({c for c in known_elsewhere if c.startswith(compact)})
        st_george = [c for c in matches if c.endswith(("H1", "Y1"))]
        if len(st_george) == 1:
            return st_george[0]
        if not st_george and len(matches) == 1:
            return matches[0]
    return None


def _completed_map(
    items: list[Any], data: CatalogData, known_elsewhere: Collection[str] = ()
) -> tuple[dict[str, int | None], list[str], list[str]]:
    """code -> grade for every completed course we could read, a warning per one we couldn't, and the ignored names."""
    completed: dict[str, int | None] = {}
    warnings: list[str] = []
    ignored: list[str] = []
    for item in items or []:
        raw, grade = (item.get("code"), item.get("grade")) if isinstance(item, dict) else (item, None)
        code = _resolve_code(str(raw or ""), data, known_elsewhere)
        if code is None:
            warnings.append(f"Couldn't match {str(raw)!r} to a course code; ignored.")
            ignored.append(str(raw))
            continue
        if grade is not None and not 0 <= grade <= 100:
            warnings.append(f"Grade {grade} for {code} isn't a percentage; treated as not given.")
            grade = None
        # A repeated course keeps the better grade; a missing grade never overwrites a known one.
        previous = completed.get(code)
        completed[code] = grade if previous is None else max(previous, grade or 0)
    return completed, warnings, ignored


def _verdict_line(check: Any, ignored: list[str] | None = None) -> str:
    label = {Tri.MET: "MET", Tri.NOT_MET: "NOT MET", Tri.UNKNOWN: "UNKNOWN"}[check.verdict]
    if ignored and check.verdict is Tri.UNKNOWN and check.parsed_verdict is None and check.clauses:
        # Downgraded from NOT MET: the ignored course could have been the missing one.
        return (
            f"Verdict: {label} (the matched courses fall short, but {', '.join(map(repr, ignored))} "
            f"couldn't be matched and might be the missing course; ask the student for the full code)"
        )
    if check.parse_status == "partial":
        parsed = {Tri.MET: "MET", Tri.NOT_MET: "NOT MET", Tri.UNKNOWN: "UNKNOWN"}[check.parsed_verdict]
        return f"Verdict: {label} (only part of this prerequisite could be parsed; the parsed part alone is {parsed})"
    if check.verdict is Tri.UNKNOWN and not check.clauses:
        return f"Verdict: {label} (this prerequisite isn't structured; read the calendar text below)"
    if check.notes and check.verdict is Tri.MET:
        return f"Verdict: {label} (for the courses listed; the notes below are not checked)"
    if check.notes and check.verdict is Tri.NOT_MET:
        return f"Verdict: {label} (by courses; the notes below may offer other routes)"
    return f"Verdict: {label}"


def _format_prereq_check(
    code: str, name: str, check: Any, warnings: list[str], ignored: list[str] | None = None
) -> str:
    lines = [f"check_prereqs for {code} - {name}", _verdict_line(check, ignored)]
    lines.append(f"Calendar prerequisite text: {check.source_text}")
    total = len(check.clauses)
    for number, clause in enumerate(check.clauses, start=1):
        detail = clause.detail
        if clause.options:
            detail += "; need one of: " + " | ".join(" + ".join(option) for option in clause.options)
        lines.append(f"Clause {number}/{total}: {clause.status.value.upper()} - {detail}")
    needs = [need for clause in check.clauses for need in clause.needs_grade]
    if needs:
        lines.append("Ask the student for their grade in: " + "; ".join(needs))
    if check.unparsed:
        lines.append("Not parsed (read from the calendar text): " + " | ".join(check.unparsed))
    if check.notes:
        lines.append("Also check yourself: " + " | ".join(check.notes))
    lines.extend(warnings)
    lines.append(_PREREQ_FOOTER)
    return "\n".join(lines)


def _check_prereqs_tool(args: dict[str, Any], data: CatalogData) -> tuple[str, bool]:
    if data.prereq_entries is None:
        return _NOT_LOADED.format(
            what="Structured prerequisite data",
            fallback="Use get_course and read the prerequisite text instead.",
        ), True
    raw = (args.get("course") or "").strip()
    checked = data.guard.check(raw)
    if not checked.known_codes:
        if checked.retired:
            old, replacements = next(iter(checked.retired.items()))
            return (
                f"{old} was retired; its replacement is {' + '.join(replacements)}. "
                f"Call check_prereqs again with the replacement the student means."
            ), False
        detail = " ".join(checked.notes) or f"{raw!r} isn't a course code in Prereq's data."
        return f"Course not found. {detail}", True
    code = checked.known_codes[0]
    course = data.code_to_course[code]
    text = course.get_prerequisites()
    entry = data.prereq_entries.get(text)
    # Codes this prerequisite mentions, for expanding short codes the catalog lacks.
    mentioned = find_course_codes(text)
    completed, warnings, ignored = _completed_map(args.get("completed") or [], data, mentioned)
    if entry is None and text.strip():
        # A course whose text isn't in the parsed file: never guess, hand over the text.
        lines = [
            f"check_prereqs for {code} - {course.get_name()}",
            "Verdict: UNKNOWN (this prerequisite isn't structured; read the calendar text below)",
            f"Calendar prerequisite text: {text}", *warnings, _PREREQ_FOOTER,
        ]
        return "\n".join(lines), False
    if entry is None:
        lines = [
            f"check_prereqs for {code} - {course.get_name()}",
            "Verdict: MET (the calendar lists no prerequisites for this course)",
            "Calendar prerequisite text: (none)", *warnings, _PREREQ_FOOTER,
        ]
        return "\n".join(lines), False
    check = check_prereq_entry(entry, completed)
    if ignored and check.verdict is Tri.NOT_MET:
        # An ignored course might be exactly the missing one, so don't claim NOT MET.
        check = dataclasses.replace(check, verdict=Tri.UNKNOWN)
    return _format_prereq_check(code, course.get_name(), check, warnings, ignored), False


def _program_progress_tool(args: dict[str, Any], data: CatalogData) -> tuple[str, bool]:
    if data.program_requirements is None:
        return _NOT_LOADED.format(
            what="Structured program requirements",
            fallback="Use get_program and read the requirements text instead.",
        ), True
    key = (args.get("program") or "").strip()
    if not key:
        return "Give a program code or name.", True
    program, others = _lookup_program(key, data)
    if program is None:
        return f"No program in our data matches {key!r}. Try the official name, e.g. 'Economics Minor'.", True
    structured = data.program_requirements.get(program.program_code)
    if structured is None:
        return (
            f"No structured requirement data for {program.name} ({program.program_code}). "
            f"Use get_program and read its requirements text instead."
        ), True

    mentioned = find_course_codes(" ".join(req.source_text for req in structured.requirements))
    completed, warnings, ignored = _completed_map(args.get("completed") or [], data, mentioned)
    if ignored:
        warnings.append(
            f"Results may under-report: {', '.join(map(repr, ignored))} couldn't be matched and weren't counted."
        )
    results = evaluate_program(structured, list(completed))
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    lines = [f"program_progress for {program.name} [{program.program_code}]"]
    if key.upper() != program.program_code.upper() and key.casefold() != program.name.casefold():
        lines.append(f"(Matched {key!r} to this program; check it is the one the student meant.)")
        if others:
            lines.append("Other close matches: " + "; ".join(f"{p.name} ({p.program_code})" for p in others))
    lines.append(f"Courses counted: {', '.join(completed) or '(none)'}")
    lines.append(
        "Each completed course is counted once, toward one requirement only (greedy), so "
        "where requirements overlap this can under-report real progress."
    )
    lines.append("Summary: " + ", ".join(f"{count} {status}" for status, count in counts.items()))
    for number, result in enumerate(results, start=1):
        source = result.source_text if len(result.source_text) <= 160 else result.source_text[:157] + "..."
        lines.append(f"{number}. [{result.section}] {source} - {result.status.upper()}: {result.detail}")
    lines.extend(warnings)
    return "\n".join(lines), False


_TOOL_FUNCTIONS = {
    "search_courses": _search_courses_tool,
    "get_course": _get_course_tool,
    "get_program": _get_program_tool,
    "check_prereqs": _check_prereqs_tool,
    "program_progress": _program_progress_tool,
}


def run_tool(name: str, args: dict[str, Any], data: CatalogData) -> tuple[str, bool]:
    """
    Run one tool call and return (result text, is_error).

    Every failure becomes an error result instead of an exception: Claude
    reads the message and can retry or answer without that data, and the
    student still gets a reply instead of a 500.
    """
    tool = _TOOL_FUNCTIONS.get(name)
    if tool is None:
        return f"Unknown tool {name!r}.", True
    try:
        return tool(args, data)
    except ValueError as error:
        # Bad arguments (e.g. an unknown term): the message tells Claude how to fix them.
        return f"{name} failed: {error}", True
    except Exception:
        logger.exception("Advisor tool %s crashed with args %r", name, args)
        return f"{name} failed with an internal error; answer without it.", True


# ── The loop ────────────────────────────────────────────────────────────────
@dataclass
class AdvisorResult:
    """What one advisor answer produced, for /chat and the eval script."""

    text: str
    stop_reason: str | None
    stop_details: Any = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


_USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _add_usage(total: dict[str, int], response: Any) -> None:
    # getattr with defaults because test fakes have no usage, and the API
    # sends None (not 0) for cache fields when caching didn't apply.
    usage = getattr(response, "usage", None)
    for name in _USAGE_FIELDS:
        total[name] = total.get(name, 0) + (getattr(usage, name, None) or 0)


def answer(
    client: Any,
    system_blocks: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    *,
    data: CatalogData,
    max_rounds: int = 4,
    model: str = DEFAULT_MODEL,
    use_tools: bool = True,
) -> AdvisorResult:
    """
    Ask Claude, run any tools it calls, and repeat until it gives an answer.

    A hand-written loop rather than the SDK's beta tool runner, for two
    reasons: the runner goes through client.beta.messages, which our tests'
    patch of client.messages.create can't see; and its round cap just stops,
    while this loop forces one last tool-free call so there's always an answer.
    """
    # Copy so the tool turns stay local to this answer and never leak into
    # the caller's chat history (only the final text gets saved).
    convo: list[dict[str, Any]] = list(messages)
    tool_calls: list[dict[str, Any]] = []
    usage: dict[str, int] = {}

    for round_index in range(max_rounds + 1):
        is_last_call = round_index == max_rounds
        request: dict[str, Any] = {
            "model": model,
            # Effort "high" thinks harder, and thinking counts toward
            # max_tokens, so leave plenty of room for the visible answer.
            "max_tokens": 16000,
            "output_config": {"effort": "high"},
            "system": system_blocks,
            # A snapshot, not the live list: we keep appending to convo.
            "messages": list(convo),
            # Passed per call instead of via client.with_options(), which
            # returns a new client object that tests' patches can't see.
            "timeout": 60,
        }
        if use_tools:
            # tools stay in the request even on the last call: the history
            # holds tool_use blocks, and the tool list is part of the cache
            # prefix. "none" (not removing tools) is what stops new calls.
            # Forced choices ("any"/"tool") are a 400 on Haiku 5.5, so the
            # prompt steers when to use tools and "auto" lets Claude decide.
            request["tools"] = TOOLS
            request["tool_choice"] = {"type": "none"} if is_last_call else {"type": "auto"}
        response = client.messages.create(**request)
        _add_usage(usage, response)

        tool_uses = [block for block in response.content if block.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses or is_last_call:
            break

        # Append Claude's turn exactly as it came back. It contains thinking
        # blocks the API checks on the next call; rebuilding the turn (say,
        # keeping only the tool_use blocks) would drop them and fail.
        convo.append({"role": "assistant", "content": response.content})

        # Run every call from this turn and return all results together in
        # one user message: that's the format the API expects for parallel
        # tool calls, and splitting it up discourages parallel calls.
        results: list[dict[str, Any]] = []
        for block in tool_uses:
            tool_calls.append({"name": block.name, "input": block.input})
            text, is_error = run_tool(block.name, block.input, data)
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": block.id, "content": text}
            if is_error:
                result["is_error"] = True
            results.append(result)
        if round_index + 1 == max_rounds:
            # The next call is the tool-free one; say so after the results.
            results.append({"type": "text", "text": TOOL_BUDGET_NOTE})
        convo.append({"role": "user", "content": results})

    # Only the final response holds the answer. Earlier turns may contain
    # preamble like "Let me check that", which isn't meant for the student.
    final_text = "".join(block.text for block in response.content if block.type == "text").strip()
    return AdvisorResult(
        text=final_text,
        stop_reason=response.stop_reason,
        stop_details=getattr(response, "stop_details", None),
        tool_calls=tool_calls,
        usage=usage,
    )
