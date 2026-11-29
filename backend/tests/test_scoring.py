"""
Tests for course-code matching, breadth/year/no-prerequisite detection,
search_courses (the shared filter + search core) and the no-Voyage fallback
ranking in scoring.py.

Covers the "MAT235/236" shorthand bug: students write course-code lists like
"MAT235/236" expecting both courses to be recognized, but the code-matching
regex only attaches subject letters to the first number in the slash — a bare
"236" with no letters was silently dropped from the AI's course context.

Mocking boundary: detection tests are pure functions over strings, no mocks.
Search tests patch only embeddings.semantic_search (the Voyage network call)
and run against the real courses_all_enriched.json catalog, so filters,
fallback ranking and exclusions are all exercised for real.
"""
import pytest

from scoring import BREADTH_CATEGORIES, _detect_breadth_categories, _find_courses_by_code, courses


def _codes(message: str) -> list[str]:
    return sorted(course.get_course_code() for course, _ in _find_courses_by_code(message, courses))


def test_shorthand_slash_expands_to_all_referenced_courses():
    assert _codes("MAT235/236 vs MAT237") == ["MAT235H1", "MAT236H1", "MAT237Y1"]


def test_chained_shorthand_expands_every_segment():
    assert _codes("MAT235/236/237") == ["MAT235H1", "MAT236H1", "MAT237Y1"]


def test_full_codes_separated_by_slash_still_match_independently():
    # regression: shorthand expansion must not interfere with codes that
    # already carry their own letters on both sides of the slash
    assert _codes("CSC108H1/CSC148H1") == ["CSC108H1", "CSC148H1"]


def test_single_code_with_no_slash_still_matches():
    assert _codes("is CSC148 hard?") == ["CSC148H1"]


@pytest.mark.parametrize(("message", "expected"), [
    ("breadth 2", {2}),
    ("breadth 2.", {2}),
    ("breadth 2 and 4", {2, 4}),
    ("BR=2", {2}),
    ("BR2", {2}),
    ("br 2", {2}),
    ("breadth category two", {2}),
    ("category 2 breadth", {2}),
    ("I need a Living Things course", {4}),
    ("Society and Its Institutions", {3}),
    # A bare "society" is everyday English, so it needs breadth wording nearby.
    ("society", None),
    ("I want to help society", None),
    ("courses about media and society", None),
    ("a society breadth course", {3}),
    ("CREATIVE AND CULTURAL", {1}),
    ("thought, belief", {2}),
    ("physical and mathematical", {5}),
    ("breadth categories one, three and five", {1, 3, 5}),
    ("breadth 2 and BR4", {2, 4}),
    ("what breadth am I missing? I'm in year 1", None),
    ("recommend CS courses", None),
    ("breadth 12", None),
    ("breadth 2.5 credits", None),
    ("I've done breadth 1 and 3, what's left?", {2, 4, 5}),
    ("I've done breadth 1; I need breadth 2", {2}),
    ("I've done breadth 1 and want BR2", {2}),
    ("I've completed Living Things, what's left?", {1, 2, 3, 5}),
    ("I've finished breadth 1, 2, 3, 4 and 5", set()),
    ("I haven't done breadth 2", {2}),
    ("I have not completed breadth 2", {2}),
])
def test_detect_breadth_categories(message: str, expected: set[int] | None) -> None:
    assert _detect_breadth_categories(message) == expected


@pytest.mark.parametrize(("message", "expected"), [
    # Completed categories must be subtracted, not used as the filter (the
    # old detector returned {1, 3} for the first case).
    ("I took BR1 and BR3, what's left?", {2, 4, 5}),
    ("I've taken BR2", {1, 3, 4, 5}),
    ("I satisfied BR1 and BR2", {3, 4, 5}),
    ("fulfilled breadth 4", {1, 2, 3, 5}),
    ("I've met BR5", {1, 2, 3, 4}),
    # Completion stated after the mention.
    ("I have BR1 and BR2 already", {3, 4, 5}),
    ("BR1-BR3 done", {4, 5}),
    # No intent word, but "what's left?" means the named ones are finished.
    ("I have BR1 and BR3, what's left?", {2, 4, 5}),
    # Exclusions and negated requests.
    ("anything except breadth 5", {1, 2, 3, 4}),
    ("I don't need breadth 1", {2, 3, 4, 5}),
    ("no longer need BR4", {1, 2, 3, 5}),
    # A request word after a completed list scopes only the later mention.
    ("I've done BR1, any BR3 courses?", {3}),
    ("I already have BR1 and need BR3", {3}),
    # "did" is completion, but not in a question to the advisor.
    ("did BR1-3", {4, 5}),
    ("Did you say BR2 is easy?", {2}),
    # "left" right before a category is a request, not a remaining-cue.
    ("what's left for BR2?", {2}),
    ("which BR2 courses are left?", {2}),
])
def test_breadth_completion_and_exclusion_phrasing(message: str, expected: set[int]) -> None:
    assert _detect_breadth_categories(message) == expected


@pytest.mark.parametrize(("message", "expected"), [
    ("breadth 2 or 3", {2, 3}),
    ("BR2 or BR3", {2, 3}),
    ("BR1-3", {1, 2, 3}),
    ("breadth 1 to 3", {1, 2, 3}),
    ("BR4 - BR5", {4, 5}),
    ("breadth 3-1", {1, 2, 3}),  # reversed range still expands
    # A range end that's really a count stays out ("2 credits"), so only 1 is read.
    ("breadth 1 - 2 credits", {1}),
])
def test_breadth_lists_with_or_and_ranges(message: str, expected: set[int]) -> None:
    assert _detect_breadth_categories(message) == expected


# ── Year-level detection ──────────────────────────────────────────────────
from scoring import _detect_year_level  # noqa: E402


@pytest.mark.parametrize(("message", "expected"), [
    ("200 level courses", 2),
    ("200-level BR2", 2),
    ("300 level BR2", 3),
    ("any CSC300-level courses?", 3),
    ("2nd yr electives", 2),
    ("third-year courses", 3),
    ("first year CS courses", 1),
    ("what should I take in second year?", 2),
    # The student describing themselves is not a course filter...
    ("I'm done with first year, need breadth 3", None),
    ("I'm in second year", None),
    ("I’m a first-year student", None),  # curly apostrophe from phone keyboards
    ("I just finished my first year", None),
    # ...but an explicit level elsewhere in the message still counts.
    ("I'm in first year, any 200 level courses?", 2),
    ("year 2025 plans", None),  # a calendar year, not "year 2"
])
def test_detect_year_level(message: str, expected: int | None) -> None:
    assert _detect_year_level(message) == expected


@pytest.mark.parametrize("name,number", [(name, number) for number, name in BREADTH_CATEGORIES.items()])
def test_detect_full_breadth_names(name: str, number: int) -> None:
    assert _detect_breadth_categories(name) == {number}


@pytest.mark.parametrize("verb", ["done", "completed", "finished", "already have", "already took"])
def test_completed_breadth_returns_remaining_categories(verb: str) -> None:
    assert _detect_breadth_categories(f"I {verb} breadth 1 and 3, what's left?") == {2, 4, 5}


@pytest.mark.parametrize("unit", ["year", "level", "credit", "credits", "FCE", "semester"])
def test_breadth_does_not_capture_unrelated_counts(unit: str) -> None:
    assert _detect_breadth_categories(f"what breadth am I missing? {unit} 1") is None
    assert _detect_breadth_categories(f"breadth {unit} 1") is None
    assert _detect_breadth_categories(f"breadth 1 {unit}") is None
    assert _detect_breadth_categories(f"breadth 2 and 1 {unit}") == {2}


# ── Breadth access without embeddings ─────────────────────────────────────
# These patch embeddings.semantic_search (the Voyage network boundary) to fail,
# then check search_by_message still answers breadth/year questions from the
# local catalog. Everything below that boundary (filters, ranking) is real code.
from unittest.mock import patch  # noqa: E402

import voyageai  # noqa: E402

from scoring import _get_breadth_numbers, search_by_message  # noqa: E402

_VOYAGE_DOWN = voyageai.error.APIConnectionError("voyage unreachable")


def test_breadth_query_falls_back_to_local_ranking_when_voyage_fails():
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        results = search_by_message("breadth 2 courses", courses, top_n=5)
    assert len(results) == 5
    assert all(2 in _get_breadth_numbers(course) for course, _ in results)


def test_fallback_respects_breadth_and_year_together():
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        results = search_by_message("first year BR5 courses", courses, top_n=5)
    assert results
    for course, _ in results:
        assert 5 in _get_breadth_numbers(course)
        assert course.get_course_code()[3] == "1"


def test_fallback_prefers_topic_matches_within_the_breadth_pool():
    # "psychology" should outrank arbitrary breadth-2 courses via keyword overlap.
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        results = search_by_message("psychology breadth 2", courses, top_n=3)
    assert any(course.get_course_code().startswith("PSY") for course, _ in results)


def test_unfiltered_query_falls_back_to_keyword_matches_when_voyage_fails():
    # During a (rare) Voyage outage an unfiltered topic query used to
    # re-raise and leave the advisor with zero course context.
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        results = search_by_message("machine learning courses", courses, top_n=5)
    assert results
    assert any("learning" in course.get_name().lower() for course, _ in results)


def test_unfiltered_fallback_returns_nothing_without_keyword_overlap():
    # Over the whole catalog a zero keyword score means "no signal", so it
    # must not pad the context with arbitrary easy first-year courses.
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        assert search_by_message("fun courses", courses, top_n=5) == []


def test_fallback_keeps_exact_code_hits_with_voyage_down():
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        results = search_by_message("What are the prereqs for CSC263?", courses, top_n=5)
    assert results[0][0].get_course_code() == "CSC263H1"


def test_missing_embedding_index_uses_the_same_fallback():
    # FileNotFoundError (index never built) must degrade exactly like an outage.
    with patch("embeddings.semantic_search", side_effect=FileNotFoundError("course_embeddings.npy")):
        assert search_by_message("breadth 2 courses", courses, top_n=3)


# ── Fallback ranking quality ──────────────────────────────────────────────
from scoring import _keyword_rank  # noqa: E402

_CODE_TO_COURSE = {c.get_course_code(): c for c in courses}


def _fallback_codes(message: str, top_n: int = 10) -> list[str]:
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        return [c.get_course_code() for c, _ in search_by_message(message, courses, top_n=top_n)]


@pytest.mark.parametrize("message", [
    "easy BR5 courses", "first year BR1 courses", "what breadth 4 courses can I take?",
])
def test_fallback_hides_bridging_seminar_and_independent_study_courses(message: str) -> None:
    # These used to top the list: ABP101Y1 for "easy BR5", ABP10x + AFR199H1
    # for "first year BR1", and 5/10 19x seminars for "breadth 4".
    for code in _fallback_codes(message):
        assert not code.startswith("ABP")
        assert code[3:5] != "19", f"{code} is a first-year seminar"
        assert "Research Opportunity" not in _CODE_TO_COURSE[code].get_name()


def test_fallback_shows_hidden_kinds_when_the_student_asks_for_them():
    assert any(code[3:5] == "19" for code in _fallback_codes("first year seminar BR1"))
    research = _fallback_codes("research opportunity in biology")
    assert any("Research Opportunity" in _CODE_TO_COURSE[code].get_name() for code in research)


def test_keyword_rank_breaks_ties_by_lower_difficulty():
    # Two otherwise-identical candidates (same score, prereqs, level) differ
    # only in difficulty; the easier one must come first.
    from scoring import Course
    hard = Course("AAA101H1", "Topic", "desc", difficulty=8)
    easy = Course("ZZZ101H1", "Topic", "desc", difficulty=2)
    ranked = _keyword_rank("anything", [hard, easy], top_n=2)
    assert [c.get_course_code() for c, _ in ranked] == ["ZZZ101H1", "AAA101H1"]


def test_all_breadth_completed_is_not_an_empty_filter():
    # Regression: set() used to become an allowed_codes mask that excluded
    # every course. It must mean "no breadth filter" instead.
    with patch("embeddings.semantic_search", return_value=[("CSC108H1", 0.9)]) as search:
        search_by_message("I've finished breadth 1, 2, 3, 4 and 5", courses, top_n=1)
    assert search.call_args.kwargs["allowed_codes"] is None


def test_explicit_filters_override_detection():
    # query_guard passes checked filters with detect_filters=False; the raw text
    # mentions no breadth, so only the explicit value can produce this mask.
    # "film" gives the query a real topic: a topic-less query ("fun courses")
    # now skips Voyage entirely, and this test is about the mask, not ranking.
    with patch("embeddings.semantic_search", return_value=[]) as search:
        search_by_message("film courses", courses, top_n=3, detect_filters=False, breadth_categories={4})
    allowed = search.call_args.kwargs["allowed_codes"]
    assert allowed and all(code in {c.get_course_code() for c in courses} for code in allowed)
    code_to_course = {c.get_course_code(): c for c in courses}
    assert all(4 in _get_breadth_numbers(code_to_course[code]) for code in allowed)


# ── "B3"-style breadth shorthand ──────────────────────────────────────────
# Students write "B3" as often as "BR3" (the screenshot bug: "a B3 course with
# no prerequisites" got no breadth filter at all). The capital B is required,
# because a lowercase "b" next to a digit is almost always something else.
from scoring import mentions_breadth_label  # noqa: E402


@pytest.mark.parametrize(("message", "expected"), [
    ("give me a B3 course", {3}),
    ("B3", {3}),
    ("B-2 courses", {2}),
    ("B 4 options", {4}),
    ("B1 and B3", {1, 3}),       # repeated label after a separator stays one mention
    ("B1-B3", {1, 2, 3}),        # range written with the label on both ends
    ("I took B1, any B3 courses?", {3}),  # completion scoped to the first mention only
    # Negatives: each is a real way a capital B sits next to letters or digits.
    ("is BIO130H1 hard?", None),       # a course code, not a breadth label
    ("I got a B in CSC108", None),     # a letter grade
    ("a B2B marketing course", None),  # business jargon: digit is followed by a letter
    ("I'm at French B2", None),        # CEFR language level, the most likely collision
    ("B2 French conversation", None),  # same level written before the language
    ("courses with b3 vitamins", None),  # lowercase b is never treated as breadth
])
def test_b_digit_breadth_shorthand(message: str, expected: set[int] | None) -> None:
    assert _detect_breadth_categories(message) == expected


@pytest.mark.parametrize(("message", "expected"), [
    ("give me a B3 course", True),
    ("BR3 options", True),
    ("which breadth requirement is easiest", True),
    ("I'm at French B2", False),   # must agree with the detector's CEFR rejection
    ("is BIO130H1 hard?", False),
    ("fun psychology courses", False),
])
def test_mentions_breadth_label_agrees_with_the_detector(message: str, expected: bool) -> None:
    # The rewriter's gate calls this, so it must reject exactly what the
    # detector rejects; otherwise "French B2" would trigger a paid rewrite.
    assert mentions_breadth_label(message) is expected


def test_done_about_prereqs_does_not_mark_the_later_breadth_as_completed():
    # "done" here is about prerequisites; the comma + "what" starts a new
    # question. Reading it as "breadth 3 is done" flipped the filter to {1,2,4,5}.
    assert _detect_breadth_categories("I have no prereqs done, what breadth 3 is good?") == {3}


# ── "No prerequisites" detection and filter ──────────────────────────────
from scoring import (  # noqa: E402
    _detect_no_prereqs,
    _filter_no_prereqs,
    _strip_no_prereq_phrases,
)


@pytest.mark.parametrize("message", [
    "give me a B3 course with no prerequisites",
    "Can you give me a B3 course with no prereqs?",
    "courses without any prerequisites",
    "electives with no pre-reqs please",
    "prereq-free electives",
    "courses that don't require prerequisites",
    "anything with zero prereqs?",
    # An "I" nearby is fine when a preposition ties the phrase to the course:
    # these are the most common real phrasings and the old 15-char rule missed them.
    "what can I take with no prereqs?",
    "can I take a B3 with no prerequisites",
    "is there a course I can take without prereqs",
    "I want courses that have no prereqs",
    "I'd like something requiring no prerequisites",
])
def test_detect_no_prereqs_positives(message: str) -> None:
    assert _detect_no_prereqs(message) is True


@pytest.mark.parametrize("message", [
    # The student describing themselves, not the course: filtering to
    # no-prereq courses would hide everything they could actually take.
    "I have no prereqs done, what breadth 3 is good?",
    "I've no prerequisites yet, what should I take?",
    "I've got no prereqs",
    "I don't have any prereqs, what can I take?",
    "I have zero prerequisites",
    "my no prereq situation",
    "my transcript has no prereqs",
    # Completion wording right after the phrase is about the student, even
    # with no "I" in sight.
    "no prereqs done yet, what breadth 3 is good?",
    "no prerequisites completed so far",
    # Asking about prerequisites is not asking for courses without them.
    "what are the prereqs for ECO101?",
    "does PSY100 have prerequisites?",
])
def test_detect_no_prereqs_negatives(message: str) -> None:
    assert _detect_no_prereqs(message) is False


def test_detect_no_prereqs_rejects_waiver_questions_about_named_courses():
    # "Can I take X without Y" is about skipping a prerequisite for X, not a
    # request for prerequisite-free courses; the caller passes the named codes.
    assert _detect_no_prereqs("is CSC263 ok without prereqs?", ["CSC263H1"]) is False
    assert _detect_no_prereqs("can I take CSC263 without CSC236", ["CSC263H1", "CSC236H1"]) is False
    assert _detect_no_prereqs("any course without prereqs?", []) is True


def test_strip_no_prereq_phrases_removes_only_the_filter_wording():
    # The filter already handles the intent; leaving "prerequisites" in the
    # query pulls the embedding toward courses whose text talks about prereqs.
    assert _strip_no_prereq_phrases("a B3 course with no prerequisites") == "a B3 course with"
    assert _strip_no_prereq_phrases("prereq-free economics electives") == "economics electives"


def test_filter_no_prereqs_keeps_only_blank_prerequisite_courses():
    kept = _filter_no_prereqs(courses)
    # 846 is the real catalog count of blank prerequisite fields; the calendar
    # omits the line entirely when there are none, so blank means "none".
    assert len(kept) == 846
    assert all(not course.get_prerequisites().strip() for course in kept)


# ── search_courses: the reusable filter + search core ─────────────────────
# Patches only embeddings.semantic_search, so the filters, hidden-course
# exclusion and fallback below all run for real on the real catalog.
from scoring import _is_hidden_by_default, search_courses  # noqa: E402

_SCREENSHOT_QUERY = "give me a B3 course with no prerequisites"
# Same filters plus a real topic, so this one still goes through Voyage.
_TOPIC_QUERY = "any good B3 courses about cities with no prereqs?"
_BLANK_B3 = {
    c.get_course_code() for c in courses
    if 3 in _get_breadth_numbers(c) and not c.get_prerequisites().strip()
}


def test_topic_query_masks_to_blank_prereq_breadth3_and_excludes_shells():
    with patch("embeddings.semantic_search", return_value=[]) as search:
        search_by_message(_TOPIC_QUERY, courses, top_n=10)
    kwargs = search.call_args.kwargs
    # Exactly the 279 breadth-3 courses with blank prerequisites, nothing else.
    assert kwargs["allowed_codes"] == _BLANK_B3
    assert len(_BLANK_B3) == 279
    excluded = kwargs["excluded_codes"]
    # Independent-study shells and bridging courses must be masked on the
    # semantic path too, not only in the keyword fallback. CSC299H1/TRN300H1
    # carry no breadth, so they're masked even though the pool drops them anyway.
    assert {"ECO295H1", "ABP100Y1", "CSC299H1", "TRN300H1"} <= excluded
    assert all(_is_hidden_by_default(_CODE_TO_COURSE[code], _TOPIC_QUERY) for code in excluded)
    # Real candidates like ECO101H1 must stay searchable.
    assert "ECO101H1" not in excluded


def test_topic_query_strips_filter_words_from_the_embedded_text():
    with patch("embeddings.semantic_search", return_value=[]) as search:
        search_by_message(_TOPIC_QUERY, courses, top_n=10)
    embedded = search.call_args.args[0]
    # Both filters already narrowed the pool; the words left over would only
    # skew the embedding toward courses that mention "prerequisites".
    assert "prereq" not in embedded
    assert "cities" in embedded  # the topic itself must survive the stripping


@pytest.mark.parametrize("message", [_TOPIC_QUERY, "Can you give me a B3 course about cities with no prereqs?"])
def test_topic_query_fallback_returns_only_blank_prereq_breadth3(message: str) -> None:
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN):
        results = search_by_message(message, courses, top_n=10)
    assert len(results) == 10
    for course, _ in results:
        assert course.get_course_code() in _BLANK_B3
        assert not _is_hidden_by_default(course, message)


# ── Topic-less queries: deterministic ranking, no Voyage call ─────────────
from scoring import _get_course_year, _query_has_topic  # noqa: E402


@pytest.mark.parametrize(("query", "expected"), [
    ("3 course", False),               # what "a B3 course" leaves after stripping
    ("what can I take with?", False),  # _strip_filler's "nothing left" fallback text
    ("good easy courses please", False),
    ("cities", True),
    ("law courses", True),   # a 3-letter topic still counts as a topic
    ("film", True),
])
def test_query_has_topic(query: str, expected: bool) -> None:
    assert _query_has_topic(query) is expected


@pytest.mark.parametrize("message", [_SCREENSHOT_QUERY, "Can you give me a B3 course with no prereqs?"])
def test_topicless_filtered_query_skips_voyage_and_surfaces_intro_courses(message: str) -> None:
    # Embedding "3 course" ranked the 279-course pool close to randomly
    # (EDS363H1 "Teaching Math" came first). With no topic, a fixed order
    # favouring foundational intro courses is both better and free.
    with patch("embeddings.semantic_search") as search:
        results = search_by_message(message, courses, top_n=12)
    search.assert_not_called()
    codes = [course.get_course_code() for course, _ in results]
    assert len(codes) == 12 and set(codes) <= _BLANK_B3
    assert {"ECO101H1", "SOC100H1", "POL101H1"} <= set(codes)
    assert not any(_is_hidden_by_default(_CODE_TO_COURSE[code], message) for code in codes)


def test_topicless_ranking_puts_lower_levels_first():
    with patch("embeddings.semantic_search") as search:
        results = search_courses("courses", courses, top_n=300, breadth_categories={3}, no_prereqs=True)
    search.assert_not_called()
    levels = [_get_course_year(course.get_course_code()) or 9 for course, _ in results]
    # Level is the primary sort key, so the sequence must never step back down.
    assert levels == sorted(levels)


def test_topicless_query_with_no_filters_still_uses_voyage():
    # Without a filter the deterministic order would just list the catalog's
    # most-cited intro courses for any vague message; Voyage on the vague text
    # is no worse, and keeps "no filter" behaving exactly as before.
    with patch("embeddings.semantic_search", return_value=[("CSC108H1", 0.5)]) as search:
        results = search_by_message("any courses?", courses, top_n=3)
    search.assert_called_once()
    assert search.call_args.kwargs["allowed_codes"] is None
    assert [course.get_course_code() for course, _ in results] == ["CSC108H1"]


def test_student_without_prereqs_gets_breadth_filter_but_no_prereq_filter():
    # "I have no prereqs done" describes the student, so only breadth 3 applies.
    # The query is topic-less, so the whole visible breadth-3 pool comes back
    # in ranked order and can be compared directly.
    message = "I have no prereqs done, what breadth 3 is good?"
    results = search_by_message(message, courses, top_n=2000)
    breadth3_visible = {
        c.get_course_code() for c in courses
        if 3 in _get_breadth_numbers(c) and not _is_hidden_by_default(c, message)
    }
    assert {course.get_course_code() for course, _ in results} == breadth3_visible
    # Courses with prerequisites are still there; only breadth narrowed the pool.
    assert any(course.get_prerequisites().strip() for course, _ in results)


def test_explicit_no_prereqs_flag_is_honoured_without_detection():
    # query_guard passes its own checked value with detect_filters=False.
    with patch("embeddings.semantic_search", return_value=[]) as search:
        search_by_message("economics", courses, top_n=5, detect_filters=False, no_prereqs=True)
    allowed = search.call_args.kwargs["allowed_codes"]
    assert allowed and all(not _CODE_TO_COURSE[code].get_prerequisites().strip() for code in allowed)


def test_search_courses_without_filters_keeps_allowed_codes_none():
    # None means "no filter" to the fallback's require_match rule, so hidden
    # courses must travel separately in excluded_codes, never shrink allowed.
    with patch("embeddings.semantic_search", return_value=[]) as search:
        search_courses("economics", courses, top_n=5)
    assert search.call_args.kwargs["allowed_codes"] is None
    assert search.call_args.kwargs["excluded_codes"]


def test_search_courses_term_filter_and_exclude_codes():
    with patch("embeddings.semantic_search", return_value=[]) as search:
        search_courses("economics", courses, top_n=5, term="Winter", exclude_codes={"ECO101H1"})
    kwargs = search.call_args.kwargs
    assert kwargs["allowed_codes"]
    assert all("Winter" in _CODE_TO_COURSE[code].get_terms_offered() for code in kwargs["allowed_codes"])
    # Codes the caller already shows (exact code hits) are masked out, so the
    # search doesn't waste a slot returning them again.
    assert "ECO101H1" in kwargs["excluded_codes"]


def test_search_courses_rejects_an_unknown_term():
    # Stage C's tool passes model-written arguments; a bad term should fail
    # loudly (a tool error Claude can read) rather than silently match nothing.
    with pytest.raises(ValueError):
        search_courses("economics", courses, term="Autumnish")


def test_search_courses_resolves_semantic_hits_and_honours_top_n():
    with patch("embeddings.semantic_search", return_value=[("ECO101H1", 0.9), ("SOC100H1", 0.8)]):
        results = search_courses("intro social science", courses, top_n=1, breadth_categories={3}, no_prereqs=True)
    assert [(c.get_course_code(), score) for c, score in results] == [("ECO101H1", 0.9)]
