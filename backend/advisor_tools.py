"""
advisor_tools.py — lets the advisor look things up in our catalog mid-answer.

Before this, Claude could only use the ~10 courses we pre-fetched for each
message. If the right course wasn't in that sample, it said "that's the only
one" (the B3 no-prereqs bug). Now it also gets three read-only tools over the
same real data, and a small loop that runs them:

    Claude replies with tool_use  ->  we run the tool  ->  send the result back
    ...repeat up to max_rounds...  ->  Claude writes the final answer

Kept separate from main.py so the eval script and tests can drive the loop
directly, and so this module never imports main (main imports it).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from advisor_context import format_course, format_course_list, format_program
from program_data import search_programs_by_message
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


def _get_program_tool(args: dict[str, Any], data: CatalogData) -> tuple[str, bool]:
    key = (args.get("code_or_name") or "").strip()
    if not key:
        return "Give a program code or name.", True
    # Exact code or exact name first: no embedding call, and no chance of a
    # semantic near-miss when the model already knows the precise program.
    for prog in data.programs:
        if key.upper() == prog.program_code.upper() or key.casefold() == prog.name.casefold():
            return format_program(prog), False

    matches = search_programs_by_message(key, data.programs, top_n=3)
    if not matches:
        return f"No program in our data matches {key!r}. Try the official name, e.g. 'Economics Minor'.", True
    best, *others = [prog for prog, _score in matches]
    text = f"Best match for {key!r}:\n{format_program(best)}"
    if others:
        listed = "; ".join(f"{p.name} [{p.type}] ({p.program_code})" for p in others)
        text += f"\n\nOther close matches (look up by code for details): {listed}"
    return text, False


_TOOL_FUNCTIONS = {
    "search_courses": _search_courses_tool,
    "get_course": _get_course_tool,
    "get_program": _get_program_tool,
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
