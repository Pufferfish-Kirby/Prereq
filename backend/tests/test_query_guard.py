"""
Tests for query_guard.py — the checking layer between a raw chat message and retrieval.

No mocks: QueryGuard is pure regex + catalog lookups, so these run against the
real courses_all_enriched.json catalog (offline, no Voyage/Claude). That keeps
them honest about real data gaps, e.g. retired codes like MAT137Y1 (now MAT148/149).
The one monkeypatch (_filter_by_year) forces an empty pool the real data never has.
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
    # CAR221H1 is cited by programs but has no catalog entry and no successor
    # in any exclusion text, so only the "nearby numbers" hint is available.
    checked = guard.check("is CAR221 worth it?")
    assert checked.unknown_codes == ["CAR221"]
    assert checked.related == {}
    assert all(code.startswith("CAR2") for code in checked.suggestions["CAR221"])
    assert "CAR221 is not in Prereq's course data" in checked.advisor_notes()


@pytest.mark.parametrize(("message", "retired_code", "replacements"), [
    # MAT137Y1 was retired (replaced by MAT148H1 + MAT149H1) but students still
    # ask about it — exactly the case where Claude would describe it from memory.
    ("should I take MAT137?", "MAT137Y1", ["MAT148H1", "MAT149H1"]),
    ("MAT157Y1 vs the new sequence", "MAT157Y1", ["MAT158H1", "MAT159H1"]),
    # HST no longer exists as a department at all (renamed PHS), so the
    # retired lookup must run before the "real department?" check.
    ("is HST209 hard?", "HST209H1", ["PHS209H1"]),
])
def test_retired_codes_point_to_their_replacements(guard, message, retired_code, replacements):
    checked = guard.check(message)
    assert checked.retired == {retired_code: replacements}
    assert checked.unknown_codes == []  # retired is its own, more specific, case
    assert all(code in checked.retrieval_codes() for code in replacements)
    assert f"{retired_code} was retired; its replacement is {' + '.join(replacements)}" in checked.advisor_notes()


def test_every_hand_mapped_replacement_exists_and_excludes_the_old_code():
    # Guards the hand-written map against catalog refreshes: each replacement
    # must still exist and still list the retired code in its exclusions.
    from query_guard import RETIRED_CODES
    by_code = {c.get_course_code(): c for c in courses}
    for old, new in RETIRED_CODES.items():
        assert old not in by_code, f"{old} is back in the catalog; drop it from RETIRED_CODES"
        for code in new:
            assert old in by_code[code].get_exclusions(), f"{code} no longer excludes {old}"


def test_unmapped_missing_code_lists_courses_that_exclude_it(guard):
    # STA248H1 isn't hand-mapped (16 courses exclude it, none is a clear
    # successor), so the hint is labelled related, same department first.
    checked = guard.check("is STA248 still offered?")
    assert checked.unknown_codes == ["STA248"]
    related = checked.related["STA248"]
    assert related and all(code.startswith("STA") for code in related)
    assert "related, not necessarily equivalent" in checked.advisor_notes()
    # The nearby-number hint must not repeat a course already listed as related.
    assert not set(checked.suggestions["STA248"]) & set(related)


def test_retrieval_codes_merge_known_and_replacement_codes_without_duplicates(guard):
    checked = guard.check("CSC108 and MAT137 and MAT148")
    assert checked.retrieval_codes() == ["CSC108H1", "MAT148H1", "MAT149H1"]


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


def test_completed_breadth_reaches_the_filter_as_the_remaining_categories(guard):
    # The guard's note says "treat these as facts", so a filter TO the finished
    # categories would be stated to Claude as verified. It must be the rest.
    checked = guard.check("I took BR1 and BR3, what's left?")
    assert checked.breadth_categories == {2, 4, 5}


def test_students_own_year_is_not_a_course_filter(guard):
    checked = guard.check("I'm done with first year, need breadth 3")
    assert checked.year is None
    assert checked.breadth_categories == {3}


# ── No-prerequisite filter ───────────────────────────────────────────────
from scoring import _filter_by_breadth, _filter_no_prereqs  # noqa: E402


@pytest.mark.parametrize("message", [
    "give me a B3 course with no prerequisites",
    "Can you give me a B3 course with no prereqs?",
])
def test_screenshot_query_gets_breadth_and_no_prereq_filters_with_real_counts(guard, message):
    checked = guard.check(message)
    assert checked.breadth_categories == {3}
    assert checked.no_prereqs is True
    # The counts in the note are stated to Claude as facts, so they must match
    # the real catalog: 958 breadth-3 courses, 279 of them with blank prereqs.
    real_pool = _filter_no_prereqs(_filter_by_breadth(courses, {3}))
    assert checked.breadth_pool_size == 958
    assert checked.no_prereq_pool_size == len(real_pool) == 279
    notes = checked.advisor_notes()
    assert "279" in notes
    # "No prerequisites" can still mean "open only to first-year students", and
    # Claude should say so instead of calling a restricted course open to all.
    assert "open only to" in notes


def test_student_without_prereqs_keeps_breadth_but_gets_no_prereq_filter(guard):
    checked = guard.check("I have no prereqs done, what breadth 3 is good?")
    assert checked.breadth_categories == {3}
    assert checked.no_prereqs is False
    assert checked.no_prereq_pool_size is None


@pytest.mark.parametrize("message", [
    "what can I take with no prereqs?",
    "can I take a B3 with no prerequisites",
    "is there a course I can take without prereqs",
])
def test_first_person_questions_about_prereq_free_courses_get_the_filter(guard, message):
    # "I" appears, but the phrase describes the course ("with no prereqs"),
    # not the student; these are the most common real phrasings.
    assert guard.check(message).no_prereqs is True


def test_waiver_question_about_a_named_course_is_not_a_no_prereq_filter(guard):
    # "Without prereqs" next to a course code asks about skipping that course's
    # prerequisites; filtering would hide the very course being asked about.
    checked = guard.check("can I take ECO200 without prereqs?")
    assert checked.no_prereqs is False


def test_no_prereq_filter_alone_reports_the_catalog_count(guard):
    checked = guard.check("any courses with no prerequisites?")
    assert checked.breadth_categories is None
    assert checked.no_prereqs is True
    assert checked.no_prereq_pool_size == len(_filter_no_prereqs(courses))
    # The rewriter treats any note containing "breadth" as "breadth handled";
    # a breadth-free no-prereq note must not trip that and skip a needed rewrite.
    assert not any("breadth" in note.lower() for note in checked.notes)


def test_empty_no_prereq_pool_relaxes_the_filter_and_says_so(guard, monkeypatch):
    # Real data always has some blank-prereq courses, so force an empty pool
    # to exercise the relaxation branch.
    monkeypatch.setattr("query_guard._filter_no_prereqs", lambda pool: [])
    checked = guard.check("give me a B3 course with no prerequisites")
    assert checked.no_prereqs is False
    assert checked.breadth_categories == {3}  # the breadth filter survives
    assert "dropped" in checked.advisor_notes()
