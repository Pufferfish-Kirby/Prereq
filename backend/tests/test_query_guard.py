"""
Tests for query_guard.py — the checking layer between a raw chat message and retrieval.

No mocks: QueryGuard is pure regex + catalog lookups, so these run against the
real courses_all_enriched.json catalog (offline, no Voyage/Claude). That keeps
them honest about real data gaps, e.g. retired codes like MAT137Y1 (now MAT148/149).
"""
import pytest

from query_guard import MAX_SEARCH_CHARS, QueryGuard
from scoring import courses


@pytest.fixture(scope="module")
def guard() -> QueryGuard:
    # Module-scoped: building the catalog indexes once is enough for every test.
    return QueryGuard(courses)


@pytest.mark.parametrize(("message", "expected_text"), [
    ("is csc 108 good?", "is CSC108 good?"),
    ("CSC-108H1 prereqs", "CSC108H1 prereqs"),
    # A level, not a course — joining would invent a fake "MAT200" code.
    ("mat 200 level courses", "mat 200 level courses"),
    ("CSC 300-series options", "CSC 300-series options"),
    # FOR is a real department (Forestry) but also an English word; lowercase stays prose.
    ("courses for 200 students", "courses for 200 students"),
    ("FOR 200 info", "FOR200 info"),
    # Not a department at all, so left untouched.
    ("the 100 best", "the 100 best"),
])
def test_split_codes_are_joined_only_when_they_are_real_codes(guard, message, expected_text):
    assert guard.check(message).search_text == expected_text


def test_short_codes_resolve_to_full_catalog_codes(guard):
    checked = guard.check("compare csc 108 and CSC148")
    assert checked.known_codes == ["CSC108H1", "CSC148H1"]
    assert checked.unknown_codes == []
    assert checked.notes == []  # nothing surprising -> no prompt noise


def test_code_missing_from_catalog_gets_flagged_with_nearby_suggestions(guard):
    # MAT137Y1 was retired (replaced by MAT148H1 + MAT149H1) but students still
    # ask about it — exactly the case where Claude would describe it from memory.
    checked = guard.check("should I take MAT137?")
    assert checked.unknown_codes == ["MAT137"]
    assert checked.suggestions["MAT137"]
    assert all(code.startswith("MAT1") for code in checked.suggestions["MAT137"])
    assert "MAT137 is not in Prereq's course data" in checked.advisor_notes()


@pytest.mark.parametrize("message", [
    "ABC123 is my student number",  # not a department prefix
    "plans for year2025",            # 4 letters, not a course code
    "any CSC300-level courses?",     # a level, not a course
])
def test_non_course_tokens_are_not_flagged(guard, message):
    assert guard.check(message).unknown_codes == []


def test_breadth_filter_reports_how_many_courses_match(guard):
    checked = guard.check("easy BR4 first year courses")
    assert checked.breadth_categories == {4}
    assert checked.year == 1
    assert checked.breadth_pool_size and checked.breadth_pool_size > 0
    # The note must say the list is a sample, or Claude may present 10 courses as "all of them".
    assert "sample" in checked.advisor_notes()


def test_all_breadth_completed_clears_the_filter_instead_of_matching_nothing(guard):
    # Regression: the detector returns set() here, and an empty-set filter used
    # to mask every course out, so the student got zero course context.
    checked = guard.check("I've finished breadth 1, 2, 3, 4 and 5")
    assert checked.breadth_categories is None
    assert "completed all five breadth categories" in checked.advisor_notes()


def test_impossible_breadth_year_combo_drops_the_year(guard, monkeypatch):
    # Real data has courses at every level for every breadth, so force an
    # empty year pool to exercise the relaxation branch.
    monkeypatch.setattr("query_guard._filter_by_year", lambda pool, year: [])
    checked = guard.check("second year breadth 2 courses")
    assert checked.year is None
    assert checked.breadth_categories == {2}
    assert "widened to all years" in checked.advisor_notes()


def test_search_text_is_capped_but_original_is_kept(guard):
    long_message = "machine learning " * 500
    checked = guard.check(long_message)
    assert len(checked.search_text) == MAX_SEARCH_CHARS
    assert checked.original == long_message  # Claude still gets the full text


def test_plain_message_produces_no_notes(guard):
    assert guard.check("what are some fun psychology courses?").advisor_notes() == ""
