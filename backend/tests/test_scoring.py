"""
Tests for course-code matching and breadth detection in scoring.py.

Covers the "MAT235/236" shorthand bug: students write course-code lists like
"MAT235/236" expecting both courses to be recognized, but the code-matching
regex only attaches subject letters to the first number in the slash — a bare
"236" with no letters was silently dropped from the AI's course context.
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
    ("society", {3}),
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


def test_unfiltered_query_still_raises_when_voyage_fails():
    # Keyword ranking over the whole catalog is too noisy, so the caller's
    # "no context" handling (main._build_course_context) stays in charge.
    with patch("embeddings.semantic_search", side_effect=_VOYAGE_DOWN), pytest.raises(voyageai.error.VoyageError):
        search_by_message("fun courses", courses, top_n=5)


def test_all_breadth_completed_is_not_an_empty_filter():
    # Regression: set() used to become an allowed_codes mask that excluded
    # every course. It must mean "no breadth filter" instead.
    with patch("embeddings.semantic_search", return_value=[("CSC108H1", 0.9)]) as search:
        search_by_message("I've finished breadth 1, 2, 3, 4 and 5", courses, top_n=1)
    assert search.call_args.kwargs["allowed_codes"] is None


def test_explicit_filters_override_detection():
    # query_guard passes checked filters with detect_filters=False; the raw text
    # mentions no breadth, so only the explicit value can produce this mask.
    with patch("embeddings.semantic_search", return_value=[]) as search:
        search_by_message("fun courses", courses, top_n=3, detect_filters=False, breadth_categories={4})
    allowed = search.call_args.kwargs["allowed_codes"]
    assert allowed and all(code in {c.get_course_code() for c in courses} for code in allowed)
    code_to_course = {c.get_course_code(): c for c in courses}
    assert all(4 in _get_breadth_numbers(code_to_course[code]) for code in allowed)
