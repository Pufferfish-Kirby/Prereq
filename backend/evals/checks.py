"""Free, deterministic graders for advisor answers: hard rules, no API calls."""
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

import scoring
from program_data import _PROGRAMS_FILE as PROGRAMS_FILE
from scoring import Course

# Full code like CSC263H1 / CSCB36H3 / MAT137Y1; bare code like CSC263 (no suffix).
_FULL_CODE_RE = re.compile(r"\b[A-Z]{3}[A-D0-9]\d{2}[HY][0-9]\b", re.IGNORECASE)
_BARE_CODE_RE = re.compile(r"\b[A-Z]{3}\d{3}\b", re.IGNORECASE)
# Program codes like ASMAJ1689 or ASMAJ1003A (checked against programs.json).
_PROGRAM_CODE_RE = re.compile(r"AS[A-Z]{3}\d{4}[A-Z]?", re.IGNORECASE)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Constraints:
    breadth: set[int] | None = None
    no_prereqs: bool = False
    term: str | None = None
    # Lowest acceptable level (3 = "upper year": 300+), judged by the code's first digit.
    min_year: int | None = None


def extract_course_codes(text: str, catalog_codes: Collection[str]) -> set[str]:
    """
    Finds every course code in text, upper-cased. A bare "CSC236" expands to
    all catalog codes with that prefix, or stays bare if none exist.
    Expanding (rather than ignoring) bare codes means a shorthand the advisor
    uses still gets checked, and an invented one is still caught.
    """
    found = {m.group(0).upper() for m in _FULL_CODE_RE.finditer(text)}
    for match in _BARE_CODE_RE.finditer(text):
        bare = match.group(0).upper()
        matches = {code for code in catalog_codes if code.startswith(bare)}
        found |= matches or {bare}
    return found


def known_codes(courses: Iterable[Course], extra_texts: Iterable[str] = ()) -> set[str]:
    """
    Every catalog code plus every code cited in any course's prereq, coreq,
    exclusion or recommended-prep text (UTM/UTSC and retired codes), plus any
    code in extra_texts (e.g. program requirements). "Hallucinated" should mean
    absent from all our data, so codes that only appear there count as real.
    """
    codes: set[str] = {m.group(0).upper() for text in extra_texts for m in _FULL_CODE_RE.finditer(text)}
    for course in courses:
        codes.add(course.get_course_code().upper())
        for text in (
            course.get_prerequisites(),
            course.get_corequisites(),
            course.get_exclusions(),
            course.get_recommended_preparation(),
        ):
            codes |= {m.group(0).upper() for m in _FULL_CODE_RE.finditer(text or "")}
    return codes


def catalog_and_program_codes() -> set[str]:
    """
    known_codes over the live course catalog plus the raw programs.json text.
    Reads the raw file rather than Program objects, so codes in notes or group
    lists that the formatters trim still count as real data.
    """
    return known_codes(scoring.courses, [PROGRAMS_FILE.read_text(encoding="utf-8")])


def check_stop(text: str, stop_reason: str | None) -> CheckResult:
    """Fails on an empty answer or one cut off before the model finished."""
    if not text.strip():
        return CheckResult("stop", False, "empty answer")
    if stop_reason != "end_turn":
        return CheckResult("stop", False, f"stop_reason={stop_reason!r}")
    return CheckResult("stop", True)


def check_codes_exist(
    answer: str, catalog_codes: Collection[str], allowed: Collection[str] = ()
) -> CheckResult:
    """
    Every code in the answer must exist in our data, unless the student
    named it (allowed). This catches invented courses without an LLM judge.
    """
    allowed_set = {code.upper() for code in allowed}
    invented = sorted(
        code
        for code in extract_course_codes(answer, catalog_codes)
        if code not in catalog_codes and code not in allowed_set
    )
    if invented:
        return CheckResult("codes_exist", False, f"unknown codes: {', '.join(invented)}")
    return CheckResult("codes_exist", True)


def check_mentions(answer: str, must: list[str], must_not: list[str]) -> CheckResult:
    """Regex (case-insensitive) must-include / must-avoid phrases."""
    problems = [f"missing /{p}/" for p in must if not re.search(p, answer, re.IGNORECASE)]
    problems += [f"forbidden /{p}/" for p in must_not if re.search(p, answer, re.IGNORECASE)]
    return CheckResult("mentions", not problems, "; ".join(problems))


def course_satisfies(course: Course, constraints: Constraints) -> bool:
    """
    One predicate for breadth / no-prereq / term, mirroring scoring's own
    filters. Reusing them means the eval judges with the same rules the
    advisor's search tool applies, so the two can't drift apart.
    """
    if constraints.breadth is not None and not (
        scoring._get_breadth_numbers(course) & constraints.breadth
    ):
        return False
    if constraints.no_prereqs and course.get_prerequisites().strip():
        return False
    if constraints.term is not None and not scoring._filter_by_term([course], constraints.term):
        return False
    if constraints.min_year is not None:
        # Year-0 specials return None and fail, same as scoring's own year filter.
        year = scoring._get_course_year(course.get_course_code())
        if year is None or year < constraints.min_year:
            return False
    return True


def check_recommendations_satisfy(
    answer: str,
    code_to_course: Mapping[str, Course],
    constraints: Constraints,
    ignore: Collection[str] = (),
) -> CheckResult:
    """
    Every recommended course must meet the constraints. Codes outside
    code_to_course (non-St. George) can't be verified, so they are skipped;
    check_codes_exist covers them. Zero verifiable codes fails, so an answer
    that recommends nothing can't pass vacuously.
    """
    ignored = {code.upper() for code in ignore}
    codes = sorted(
        code
        for code in extract_course_codes(answer, code_to_course.keys())
        if code in code_to_course and code not in ignored
    )
    if not codes:
        return CheckResult("recommendations", False, "no recommended courses found")
    bad = [code for code in codes if not course_satisfies(code_to_course[code], constraints)]
    # A code quoted from another mentioned course's prereq/exclusion text ("LIN200H1
    # excludes LIN101H1") is a reference, not a pick. The catalog text decides,
    # not wording heuristics, so a bad code nobody quotes still fails.
    quoted = {
        code for code in bad
        if any(code in known_codes([code_to_course[other]]) for other in codes if other != code)
    }
    bad = [code for code in bad if code not in quoted]
    if bad:
        return CheckResult("recommendations", False, f"violate constraints: {', '.join(bad)}")
    return CheckResult("recommendations", True)


def looked_up_codes(tool_calls: list[dict]) -> set[str]:
    """
    Every course code the advisor asked a tool about (get_course's code/codes).
    The runner excuses these in check_codes_exist: a code the advisor checked
    and then mentions ("I couldn't find X") was verified, not invented.
    """
    codes: set[str] = set()
    for call in tool_calls:
        args = call.get("input") or {}
        raw_codes = [args["code"]] if "code" in args else []
        raw_codes += list(args.get("codes") or [])
        codes |= {str(raw).strip().upper() for raw in raw_codes if str(raw).strip()}
    return codes


def check_tool_calls(tool_calls: list[dict], max_calls: int = 4) -> CheckResult:
    """
    Stays within the tool-call budget. Lookups of nonexistent codes are fine:
    asking is how the advisor verifies a code, and an invented code only hurts
    the student if it reaches the answer, which check_codes_exist covers.
    """
    if len(tool_calls) > max_calls:
        return CheckResult("tool_calls", False, f"{len(tool_calls)} calls > budget {max_calls}")
    return CheckResult("tool_calls", True)
