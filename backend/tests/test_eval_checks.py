"""
Tests for the eval suite's deterministic checks (backend/evals/checks.py).

Mocking boundary: none. These are pure functions, so every test runs against
the real catalog (scoring.courses) — no API calls, no fakes.
"""
import scoring
from evals.checks import (
    Constraints,
    catalog_and_program_codes,
    check_codes_exist,
    check_mentions,
    check_recommendations_satisfy,
    check_stop,
    check_tool_calls,
    course_satisfies,
    extract_course_codes,
    known_codes,
    looked_up_codes,
)

CATALOG = known_codes(scoring.courses)
CODE_TO_COURSE = {c.get_course_code(): c for c in scoring.courses}


def test_extract_full_and_bare_codes() -> None:
    # Lower-case input and a bare 3-digit code both have to resolve to real codes.
    found = extract_course_codes("Take csc263h1 or CSC236", CATALOG)
    assert "CSC263H1" in found
    assert "CSC236H1" in found
    # No catalog course has this prefix, so it stays bare instead of vanishing.
    assert extract_course_codes("CSC999", CATALOG) == {"CSC999"}


def test_known_codes_include_codes_mentioned_only_in_prereq_text() -> None:
    # Retired and non-St.-George codes exist only inside other courses' text.
    assert "MAT137Y1" in CATALOG
    assert "CSC236H5" in CATALOG
    assert "CSC999H1" not in CATALOG


def test_known_codes_include_codes_from_extra_texts() -> None:
    # A code that appears only in program requirement text is real data: the
    # advisor can legitimately quote it from a program's course list.
    known = known_codes(scoring.courses, extra_texts=["Group B: CSC399H1, CSC499H1"])
    assert {"CSC399H1", "CSC499H1"} <= known
    # Edge case: without the extra text the same code is unknown.
    assert "CSC399H1" not in CATALOG


def test_catalog_and_program_codes_reads_real_program_data() -> None:
    # G13: the CS Specialist's Group B lists CSC399H1, which has no course entry.
    known = catalog_and_program_codes()
    assert "CSC399H1" in known
    assert CATALOG <= known
    assert "CSC999H1" not in known


def test_codes_exist_flags_invented_code() -> None:
    result = check_codes_exist("Try CSC999H1", CATALOG)
    assert result.passed is False
    assert "CSC999H1" in result.detail


def test_codes_exist_allows_codes_from_question() -> None:
    # The student may name a code we don't have; the advisor repeating it is fine.
    assert check_codes_exist("Try CSC999H1", CATALOG, allowed={"CSC999H1"}).passed


def test_mentions_must_and_must_not() -> None:
    assert check_mentions("they're exclusions", must=[r"exclu"], must_not=[]).passed
    # Case-insensitive: the forbidden phrase is caught despite different casing.
    bad = check_mentions("I am a Friendly, Knowledgeable bot", must=[], must_not=[r"friendly, knowledgeable"])
    assert bad.passed is False


def test_recommendations_satisfy_b3_no_prereq() -> None:
    constraints = Constraints(breadth={3}, no_prereqs=True)
    assert check_recommendations_satisfy("ECO101H1", CODE_TO_COURSE, constraints).passed
    result = check_recommendations_satisfy("CSC263H1", CODE_TO_COURSE, constraints)
    assert result.passed is False
    assert "CSC263H1" in result.detail


def test_recommendations_term_filter() -> None:
    # Pick a real course offered in Fall only, so Winter must reject it.
    fall_only = next(
        c for c in scoring.courses if c.get_terms_offered() == ["Fall"]
    )
    assert not course_satisfies(fall_only, Constraints(term="Winter"))
    assert course_satisfies(fall_only, Constraints(term="Fall"))


def test_min_year_constraint_uses_the_course_code_level() -> None:
    # SOC100H1 is year 1 and SOC356H1 year 3; the 300+ floor must split them.
    floor = Constraints(min_year=3)
    assert not course_satisfies(CODE_TO_COURSE["SOC100H1"], floor)
    assert course_satisfies(CODE_TO_COURSE["SOC356H1"], floor)
    # Edge case: 400-level is "upper year" too, so a floor is not an exact match.
    assert course_satisfies(CODE_TO_COURSE["SOC407H1"], floor)


def test_recommendations_ignore_codes_from_question() -> None:
    # CSC263H1 breaks the constraints but the student named it, so it is ignored.
    constraints = Constraints(breadth={3}, no_prereqs=True)
    result = check_recommendations_satisfy(
        "You asked about CSC263H1; try ECO101H1.", CODE_TO_COURSE, constraints, ignore={"CSC263H1"}
    )
    assert result.passed


def test_recommendations_skip_unverifiable_codes() -> None:
    # A UTM code can't be verified against St. George data, so it is skipped, not failed.
    constraints = Constraints(breadth={3}, no_prereqs=True)
    assert check_recommendations_satisfy("ECO101H1 and CSC236H5", CODE_TO_COURSE, constraints).passed


def test_recommendations_skip_codes_quoted_from_another_courses_data() -> None:
    # Real C3 answer: LIN101H1 is only named as LIN200H1's exclusion, not
    # recommended, so failing the BR2 + Winter constraints must not count.
    constraints = Constraints(breadth={2}, term="Winter")
    answer = "**LIN200H1, Introduction to Language**: no prerequisites. It excludes LIN100Y1, LIN101H1, and LIN102H1."
    assert not course_satisfies(CODE_TO_COURSE["LIN101H1"], constraints)
    assert check_recommendations_satisfy(answer, CODE_TO_COURSE, constraints).passed


def test_recommendations_still_fail_a_bad_code_nobody_references() -> None:
    # Edge case: the exemption needs another mentioned course to quote the code.
    # CSC263H1 on its own is still a recommendation that breaks the constraints.
    constraints = Constraints(breadth={2}, term="Winter")
    result = check_recommendations_satisfy("Try LIN200H1 or CSC263H1.", CODE_TO_COURSE, constraints)
    assert result.passed is False
    assert "CSC263H1" in result.detail


def test_recommendations_require_at_least_one() -> None:
    # An answer that names no course must not pass vacuously.
    assert check_recommendations_satisfy("no courses fit", CODE_TO_COURSE, Constraints()).passed is False


def test_tool_calls_only_enforce_the_budget() -> None:
    good = {"name": "get_course", "input": {"code": "CSC263H1"}}
    assert check_tool_calls([good], max_calls=4).passed
    # Five calls blow the budget of four.
    assert check_tool_calls([good] * 5, max_calls=4).passed is False
    # Edge case: looking up a code that doesn't exist is verification, not
    # invention (G13: both models checked CSC399H1 and said it isn't in our
    # data), so it passes here; inventing shows up in the answer, not the lookup.
    unknown = [
        {"name": "get_course", "input": {"codes": ["CSC999H1", "CSC399H1"]}},
        {"name": "get_program", "input": {"code_or_name": "ASMAJ9999"}},
    ]
    assert check_tool_calls(unknown, max_calls=4).passed


def test_looked_up_codes_collects_single_and_batched_codes() -> None:
    calls = [
        {"name": "get_course", "input": {"code": "csc999h1"}},
        {"name": "get_course", "input": {"codes": ["CSC399H1", "ECO101H1"]}},
        # Edge case: a search call has no code args and contributes nothing.
        {"name": "search_courses", "input": {"query": "philosophy"}},
    ]
    assert looked_up_codes(calls) == {"CSC999H1", "CSC399H1", "ECO101H1"}


def test_check_stop() -> None:
    # Empty text and a truncated reply are both failures even with a clean-looking reason.
    assert check_stop("", "end_turn").passed is False
    assert check_stop("hi", "max_tokens").passed is False
    assert check_stop("hi", "end_turn").passed
