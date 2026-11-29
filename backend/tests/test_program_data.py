"""
Tests for program_data.py: search's no-embeddings fallback, and how programs
are loaded and formatted for the advisor (advisor_context.format_program).

Mocking boundary: only embeddings.program_semantic_search (the Voyage call) is
patched to fail, in the search tests. The loading/formatting tests use no
mocks at all: they read the real programs.json, since the bugs they guard
against (dropped section text, cut notes, mislabelled enrolment) live in the
real data's shape.
"""
from unittest.mock import patch

import pytest
import voyageai

from advisor_context import format_program
from program_data import Program, _course_codes_for_year, _format_year_section, keyword_match_programs, load_programs, search_programs_by_message

_OUTAGE = voyageai.error.APIConnectionError("voyage unreachable")


@pytest.fixture(scope="module")
def programs():
    return load_programs()


def _names(message: str, programs, top_n: int = 2) -> list[str]:
    with patch("embeddings.program_semantic_search", side_effect=_OUTAGE):
        return [p.name for p, _ in search_programs_by_message(message, programs, top_n=top_n)]


def test_voyage_outage_falls_back_to_program_name_matching(programs):
    # "CS" must expand to "computer science", and "major" must restrict the type.
    assert _names("CS Major requirements", programs) == ["Computer Science Major (Science Program)"]


def test_missing_program_index_uses_the_same_fallback(programs):
    with patch("embeddings.program_semantic_search", side_effect=FileNotFoundError("program_embeddings.npy")):
        results = search_programs_by_message("economics minor", programs, top_n=1)
    assert [p.name for p, _ in results] == ["Economics Minor (Arts Program)"]


@pytest.mark.parametrize("message", ["what should I take?", "fun courses", "hi there"])
def test_non_program_messages_get_no_programs(programs, message):
    # Zero name overlap must return nothing, not the first N programs.
    assert _names(message, programs) == []


def test_filler_only_message_does_not_leak_stop_words_into_matching(programs):
    # _strip_program_filler returns the raw text when everything is filler;
    # keyword matching tokenizes on its own so "should"/"take" never count.
    assert keyword_match_programs("what should I take", programs) == []


# ── Loading and formatting for the advisor ───────────────────────────────

@pytest.fixture(scope="module")
def by_code(programs) -> dict[str, Program]:
    return {p.program_code: p for p in programs}


@pytest.mark.parametrize("code, status", [
    ("ASMAJ1689", "limited"),
    # Says "open enrolment" first and only mentions "more limited" ASIP space
    # later; the first enrolment phrase must win.
    ("ASMAJ1707", "open"),
    # Administratively suspended: the old two-state label called it "open".
    ("ASMIN1017", "suspended"),
    ("ASSPE1682", "suspended"),
    # enrolment_requirements is null in the data.
    ("ASMAJ1021", "not stated"),
])
def test_enrolment_status_has_three_states(by_code, code, status):
    assert by_code[code].enrolment_status() == status


@pytest.mark.parametrize("code, label", [
    ("ASMAJ1689", "limited enrolment"),
    ("ASMAJ1707", "open enrolment"),
    ("ASMIN1017", "enrolment suspended"),
    ("ASMAJ1021", "enrolment type not stated"),
])
def test_format_program_header_shows_enrolment_label(by_code, code, label):
    assert label in format_program(by_code[code]).splitlines()[0]


def test_enrolment_notes_and_pathways_are_kept(by_code):
    cs_major = by_code["ASMAJ1689"]
    assert len(cs_major.enrolment_notes) == 3
    assert len(cs_major.enrolment_pathways) == 2
    text = format_program(cs_major)
    # Pathway heading + its grade requirements: the core of a "CS POSt" answer.
    assert "Year 1 Computer Science (CMP1) admission category" in text
    assert "CSC111H1 (77%)" in text
    assert "Requests for admission will be considered in the first program request period only." in text


def test_asip_is_rendered(by_code):
    # Stored since the first scrape but never shown to Claude.
    assert "ASIP" in format_program(by_code["ASMAJ1689"])
    assert "ASIP" not in format_program(by_code["ASMIN1017"])


def test_enrolment_general_text_is_not_capped(by_code):
    # The CS Specialist's grade minimums sit at the very end of a ~800-char
    # paragraph, so any cap on this text would drop the admission rule itself.
    general = by_code["ASSPE1689"].enrolment_general
    assert general.rstrip().endswith("MAT157Y1")
    assert general in format_program(by_code["ASSPE1689"])


def test_section_description_restores_cs_specialist_required_courses(by_code):
    # The Specialist's "3. CSC369H1, CSC373H1" lives only in the section's
    # description key, which was dropped, hiding two required courses.
    assert "3. CSC369H1, CSC373H1" in by_code["ASSPE1689"].formatted_requirements


def test_section_description_restores_cs_major_item_3(by_code):
    # The integrative-activity text says "The choices in 3"; item 3 must exist.
    text = by_code["ASMAJ1689"].formatted_requirements
    assert "3. 3.0 credits of courses in total selected from among the following groups:" in text
    assert text.index("3. 3.0 credits") < text.index("Group A")


def test_notes_are_not_cut_at_150_chars(by_code):
    # This note is ~330 chars; its advice was lost at the old 150-char cut.
    text = by_code["ASMAJ1689"].formatted_requirements
    assert "please base your course choice on what you are ready to take" in text


def test_very_long_notes_are_still_capped():
    # Some scraped notes run past 2,000 chars; ~800 keeps one program from
    # crowding the rest of the context.
    section = {"heading": "First year", "notes": ["word " * 400]}
    note_line = _format_year_section(section).splitlines()[1]
    assert len(note_line) < 830
    assert note_line.endswith("…")


# --- Year 3/4 section lookups (Stage D) -------------------------------------
# Pure dict tests for the key mapping, plus real-data checks on programs that
# split third and fourth year apart.

def test_year_3_and_4_use_their_own_sections_when_present():
    comp = {
        "third_year": {"requirements": ["CHM317H1"]},
        "fourth_year": {"requirements": ["CHM399H1"]},
        "upper_years": {"requirements": ["CHM999H1"]},
    }
    assert _course_codes_for_year(comp, 3) == ["CHM317H1"]
    assert _course_codes_for_year(comp, 4) == ["CHM399H1"]


def test_year_3_and_4_fall_back_to_upper_years():
    # Most programs lump years 3-4 into upper_years; both years must find it.
    comp = {"upper_years": {"requirements": ["CSC369H1"]}}
    assert _course_codes_for_year(comp, 3) == ["CSC369H1"]
    assert _course_codes_for_year(comp, 4) == ["CSC369H1"]


def test_only_the_missing_year_falls_back():
    # Edge case: Chemistry Minor shape, fourth_year exists but third_year does
    # not. Year 3 falls back to upper_years; year 4 keeps its own section.
    comp = {
        "fourth_year": {"requirements": ["CHM399Y1"]},
        "upper_years": {"requirements": ["CHM300H1"]},
    }
    assert _course_codes_for_year(comp, 3) == ["CHM300H1"]
    assert _course_codes_for_year(comp, 4) == ["CHM399Y1"]


def test_years_1_and_2_never_fall_back_to_upper_years():
    # Edge case: a missing first_year means "no first-year rules", not "use the
    # upper-year list" (that would pin 300-level courses on a first-year).
    comp = {"upper_years": {"requirements": ["CSC369H1"]}}
    assert _course_codes_for_year(comp, 1) == []
    assert _course_codes_for_year(comp, 2) == []


def test_real_chemistry_major_third_year_codes(by_code):
    # The Chemistry Major has third_year/fourth_year keys and no upper_years,
    # so year 3 used to come back empty.
    major = by_code["ASMAJ1376"]
    assert "CHM317H1" in major.get_course_codes_for_year(3)
    assert "CHM399H1" in major.get_course_codes_for_year(4)
    assert "CHM399H1" not in major.get_course_codes_for_year(3)


# --- Economics Minor data fix (Stage D) --------------------------------------
# Checked against https://artsci.calendar.utoronto.ca/program/asmin1478.

def test_economics_minor_first_year_lines_are_split(by_code):
    # The ECO line and the MAT line used to run together as one requirement.
    text = by_code["ASMIN1478"].formatted_requirements
    assert "  - (ECO101H1 and ECO102H1) OR ECO105Y1\n" in text
    assert "  - MAT133Y1 OR (MAT130H1 OR MAT135H1 and MAT136H1)" in text
    assert "ECO105Y1 MAT133Y1" not in text


def test_economics_minor_has_third_year_electives(by_code):
    # The 1.0 credit of 300+ ECO electives was missing, so the minor summed to
    # 3.0 of its 4.0 credits.
    minor = by_code["ASMIN1478"]
    text = minor.formatted_requirements
    assert "Third and Higher Years (ECO Electives, 1.0 credit)" in text
    assert "1.0 credit from 300+ level ECO courses" in text
