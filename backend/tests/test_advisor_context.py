"""
Tests for the course formatters in advisor_context.py and the static advisor prompt.

Mocking boundary: none. format_course is a pure function of a Course, so the
tests use real courses from the loaded catalog (scoring.courses) where the
real data shows the bug, and small hand-built Course objects for edge cases
the catalog doesn't cover cleanly. No Claude or Voyage call is involved.
"""
import pytest

import main
from advisor_context import (
    DATA_DICTIONARY,
    format_course,
    format_course_list,
)
from scoring import Course, courses


@pytest.fixture(scope="module")
def catalog() -> dict[str, Course]:
    return {course.get_course_code(): course for course in courses}


def _field(block: str, label: str) -> str:
    """Return the text after `label:` on its line in a course block ('' if absent)."""
    prefix = f"  {label}: "
    for line in block.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):]
    return ""


# ── Header and core fields ───────────────────────────────────────────────

def test_header_line_is_unchanged(catalog):
    # test_chat_endpoint matches on "- CODE —", so the header shape is a contract.
    block = format_course(catalog["CSC108H1"])
    assert block.splitlines()[0] == "- CSC108H1 — Introduction to Computer Programming (0.5 credit)"


def test_blank_prerequisite_renders_as_none(catalog):
    # Blank means the calendar lists no prerequisite, not "unknown" — the
    # screenshot bug was Claude treating blank as missing data.
    assert _field(format_course(catalog["ECO101H1"]), "Prerequisites") == "none"


def test_empty_calendar_fields_say_none_listed(catalog):
    # Printed (not omitted) so Claude can tell "no corequisite" from "field not shown".
    assert _field(format_course(catalog["ECO101H1"]), "Corequisites") == "none listed"
    assert _field(format_course(catalog["CSC108H1"]), "Recommended preparation (not required)") == "none listed"


def test_exclusions_are_shown(catalog):
    # Exclusions were never shown before, so "can I take both?" had no data.
    assert _field(format_course(catalog["ECO101H1"]), "Exclusions").startswith("ECO105Y1")
    assert _field(format_course(Course("AAA101H1", "Intro", "desc")), "Exclusions") == "none listed"


def test_recommended_preparation_is_labelled_not_required(catalog):
    # The label itself carries "not required", so even a skimming model can't
    # present MCV4U as a prerequisite for ECO101H1.
    block = format_course(catalog["ECO101H1"])
    assert "MCV4U" in _field(block, "Recommended preparation (not required)")


# ── Restrictions / notes ─────────────────────────────────────────────────

def test_note_past_the_description_cut_is_kept(catalog):
    # CSC108H1's sequencing rule sits after char 280, so the truncated
    # Description loses it; the Restrictions/notes line must bring it back.
    block = format_course(catalog["CSC108H1"])
    rule = "You may not take CSC108H1 in the same term"
    assert rule not in _field(block, "Description")
    notes = _field(block, "Restrictions/notes")
    assert notes.startswith("NOTE: You may take CSC148H1 after CSC108H1.")
    # The sentence after "NOTE:" doesn't match any keyword itself; it's kept
    # because a NOTE block runs on to the following sentences.
    assert rule in notes


def test_restriction_phrases_are_extracted():
    # "Restricted to" and "CR/NCR" sentences are pulled out; the topic
    # sentence in between is not.
    course = Course(
        "AAA199H1", "Seminar",
        "A seminar on cities. Restricted to first-year students. Lots of reading. Not eligible for CR/NCR option.",
    )
    assert _field(format_course(course), "Restrictions/notes") == (
        "Restricted to first-year students. Not eligible for CR/NCR option."
    )


def test_no_restriction_line_when_nothing_matches():
    # The line is regex-derived, not a calendar field, so it's omitted rather
    # than printed as "none" — "none" would claim more than the regex knows.
    course = Course("AAA101H1", "Intro", "A plain description about topics.")
    assert "Restrictions/notes" not in format_course(course)


def test_lowercase_note_word_is_not_a_marker():
    # Only "NOTE"/"Note" start a note; "students note the..." is ordinary prose.
    course = Course("AAA101H1", "Intro", "Students take note of the stars. Nothing else here.")
    assert "Restrictions/notes" not in format_course(course)


def test_restriction_line_is_capped():
    # A wall of matching sentences must not blow up the per-course budget.
    sentence = "Priority is given to students enrolled in the specialist program in this department."
    course = Course("AAA301H1", "Topic", " ".join([sentence] * 10))
    notes = _field(format_course(course), "Restrictions/notes")
    assert 0 < len(notes) <= 301
    assert notes.endswith("…")


# ── Breadth ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw", [["None"], [], [""]])
def test_breadth_none_and_blank_mean_no_breadth(raw):
    # 261 courses store the literal string "None" and 109 store nothing;
    # both must read as "doesn't count", never as a category called "None".
    course = Course("AAA101H1", "Intro", "desc", breadth=raw)
    assert _field(format_course(course), "Breadth") == "none (doesn't count toward breadth)"


def test_breadth_tba_is_not_yet_assigned():
    # TBA is different from None: a category may still be assigned later.
    course = Course("AAA101H1", "Intro", "desc", breadth=["TBA"])
    assert _field(format_course(course), "Breadth").startswith("not yet assigned")


def test_real_breadth_is_shown_verbatim(catalog):
    assert _field(format_course(catalog["ECO101H1"]), "Breadth") == "Society and its Institutions (3)"


# ── Terms ────────────────────────────────────────────────────────────────

def test_y_course_says_full_year(catalog):
    # PHL100Y1 runs Sept–Apr; the old "Fall, Winter" read like a choice of terms.
    assert _field(format_course(catalog["PHL100Y1"]), "Terms offered") == "full year (Sept–Apr)"


def test_h_course_in_both_terms_is_offered_twice(catalog):
    # Same sessions as PHL100Y1, but an H course is a one-term course run twice.
    assert _field(format_course(catalog["ECO101H1"]), "Terms offered") == "offered in Fall and again in Winter"


def test_single_term_courses():
    fall_h = Course("AAA101H1", "Intro", "desc", sessions=["20269"])
    winter_y = Course("AAA101Y1", "Intro", "desc", credits=1.0, sessions=["20271"])
    assert fall_h.get_terms_label() == "Fall only"
    # A Y course in one term is rare (4 in the data) and worth flagging as intensive.
    assert winter_y.get_terms_label().startswith("Winter only")


def test_no_sessions_is_not_listed():
    assert Course("AAA101H1", "Intro", "desc").get_terms_label() == "not listed"


def test_get_terms_offered_is_unchanged(catalog):
    # Retrieval's term filter reads this list; Stage B must not change it.
    assert catalog["PHL100Y1"].get_terms_offered() == ["Fall", "Winter"]


_SPANS_LABEL = "runs across Fall and Winter (one half-course spread over both terms)"


def test_h_course_with_year_long_section_spans_both_terms():
    # Same sessions as an H course run twice; only the timetable section code
    # ("Y" = one section spanning Fall and Winter) tells the two apart.
    spread = Course("AAA401H1", "Seminar", "desc", sessions=["20269", "20271"], section_code="Y")
    assert spread.get_terms_label() == _SPANS_LABEL


def test_h_course_without_section_code_is_still_offered_twice():
    # Edge case: no section code recorded means we can't claim it spans.
    twice = Course("AAA101H1", "Intro", "desc", sessions=["20269", "20271"])
    assert twice.get_terms_label() == "offered in Fall and again in Winter"


def test_real_eth401_spans_both_terms(catalog):
    # The calendar says ETH401H1 "meets bi-weekly over the entire academic year".
    assert _field(format_course(catalog["ETH401H1"]), "Terms offered") == _SPANS_LABEL


# ── Data fixes (Stage D) ─────────────────────────────────────────────────

def test_credit_weight_matches_the_code_letter(catalog):
    # The calendar defines H = 0.5 credit and Y = 1.0. 12 Y courses (CSC110Y1,
    # ABP102Y1, EUR200Y1...) said 0.5 and 12 H courses (ETH401H1...) said 1.0,
    # because the old credit came from the timetable section code.
    wrong = [
        code for code, course in catalog.items()
        if code[6] in "HY" and course.get_credits() != (1.0 if code[6] == "Y" else 0.5)
    ]
    assert wrong == []
    assert "(1.0 credit)" in format_course(catalog["CSC110Y1"]).splitlines()[0]


def test_eng395_has_its_department(catalog):
    # Listed under English on the calendar; the scraped department was blank.
    assert "Department of English" in catalog["ENG395H1"].tags


# ── Lists ────────────────────────────────────────────────────────────────

def test_course_list_has_header_then_blocks(catalog):
    text = format_course_list([(catalog["ECO101H1"], 0.9), (catalog["CSC108H1"], 0.5)], header="HEADER:")
    assert text.startswith("HEADER:\n\n- ECO101H1 —")
    assert "\n\n- CSC108H1 —" in text


def test_empty_course_list_is_empty_string():
    # Callers append the block only when non-empty, keeping the prompt clean.
    assert format_course_list([], header="HEADER:") == ""


# ── Static prompt ────────────────────────────────────────────────────────

def test_prompt_includes_data_dictionary_and_new_sections():
    assert DATA_DICTIONARY in main.ADVISOR_SYSTEM_PROMPT
    for section in ("DATA DICTIONARY", "ANSWER STYLE", "COMMON MISCONCEPTIONS", "STUDENT SLANG"):
        assert section in main.ADVISOR_SYSTEM_PROMPT


def test_prompt_no_longer_says_student_picks_breadth():
    # The calendar doesn't let the student choose which category a two-category
    # H course counts toward, so the old wording was a false claim.
    assert "the student picks which" not in main.ADVISOR_SYSTEM_PROMPT


def test_prompt_is_static_text():
    # Stage C caches this as block 0, so it must stay a plain str with no
    # unfilled format fields.
    assert isinstance(main.ADVISOR_SYSTEM_PROMPT, str)
    assert "{" not in main.ADVISOR_SYSTEM_PROMPT
