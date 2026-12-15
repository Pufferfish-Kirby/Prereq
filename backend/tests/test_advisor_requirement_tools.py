"""
Tests for the check_prereqs and program_progress advisor tools.

Mocking boundary: no Anthropic client at all (the tools are plain functions
called through run_tool). The catalog, QueryGuard and program list are the
real ones, so short-code resolution and program lookup behave exactly as in
chat. The structured prerequisite / requirement data is built in each test
from the real calendar text with requirements_data's own parser, which keeps
these tests independent of the generated JSON files; the last section checks
the generated files themselves when they exist.
"""
import dataclasses
import json

import pytest

from advisor_tools import TOOLS, CatalogData, run_tool
from program_data import load_programs
from query_guard import QueryGuard
from requirements_data import (
    CourseSetRule,
    CreditsFromRule,
    PROGRAM_REQUIREMENTS_FILE,
    PREREQ_TREES_FILE,
    ProgramRequirements,
    UnstructuredRule,
    build_prereq_entry,
    build_program_requirement,
    load_prereq_entries,
    load_program_requirements,
    parse_expression,
    parse_plain_prereq,
)
from scoring import courses as course_catalog


@pytest.fixture(scope="module")
def base_data() -> CatalogData:
    return CatalogData(
        courses=course_catalog,
        code_to_course={c.get_course_code(): c for c in course_catalog},
        guard=QueryGuard(course_catalog),
        programs=load_programs(),
    )


def _entry_for(base_data: CatalogData, code: str, expression: str | None = None, notes=None, unparsed=None):
    # Keyed by the course's real prerequisite text, exactly as the loader keys the JSON.
    text = base_data.code_to_course[code].get_prerequisites()
    if notes == "audience-clause":
        # The calendar appends the Engineering-only clause after the general requirement.
        notes = [text[text.index("Prerequisite for") :]]
    tree = parse_expression(expression) if expression else parse_plain_prereq(text)
    return text, build_prereq_entry(text, tree, notes or [], unparsed)


@pytest.fixture(scope="module")
def data(base_data) -> CatalogData:
    entries = dict([
        _entry_for(base_data, "ECO200Y1"),
        _entry_for(
            base_data, "CSC263H1",
            "all(any(CSC236H1, CSC240H1, CSC236H5, CSCB36H3), any(STA237H1, STA247H1, STA255H1, STA257H1, STAB57H3, STAB52H3))",
            notes="audience-clause",
        ),
        _entry_for(base_data, "CSC111H1", "CSC110Y1@70"),
    ])
    econ = ProgramRequirements(
        program_code="ASMIN1478",
        name="Economics Minor (Arts Program)",
        requirements=[
            build_program_requirement("first_year", "(ECO101H1 and ECO102H1) OR ECO105Y1",
                                      CourseSetRule(tree=parse_expression("any(all(ECO101H1, ECO102H1), ECO105Y1)"))),
            build_program_requirement("upper_years", "1.0 credit from 300+ level ECO courses",
                                      CreditsFromRule(credits=1.0, departments=["ECO"], min_level=300)),
            build_program_requirement("upper_years", "Complete the capstone.", UnstructuredRule()),
        ],
    )
    return dataclasses.replace(base_data, prereq_entries=entries, program_requirements={"ASMIN1478": econ})


def _completed(*pairs) -> list[dict]:
    return [{"code": code, "grade": grade} for code, grade in pairs]


# ── Definitions ─────────────────────────────────────────────────────────────
def test_new_tool_schemas_are_strict_and_fully_required():
    by_name = {tool["name"]: tool for tool in TOOLS}
    assert {"check_prereqs", "program_progress"} <= set(by_name)
    for name in ("check_prereqs", "program_progress"):
        tool = by_name[name]
        schema = tool["input_schema"]
        assert tool["strict"] is True and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
    item = by_name["check_prereqs"]["input_schema"]["properties"]["completed"]["items"]
    # Strict mode needs the nested object closed too, with a nullable grade.
    assert item["additionalProperties"] is False and set(item["required"]) == {"code", "grade"}


def test_catalog_data_still_builds_without_the_new_fields(base_data):
    # Older tests (and the eval harness) build CatalogData with only four fields.
    assert base_data.prereq_entries is None and base_data.program_requirements is None


# ── check_prereqs ───────────────────────────────────────────────────────────
def test_check_prereqs_met_names_the_satisfying_courses(data):
    text, is_error = run_tool(
        "check_prereqs",
        {"course": "ECO200Y1", "completed": _completed(("ECO101", 70), ("ECO102", 65), ("MAT135", None), ("MAT136", None))},
        data,
    )
    assert not is_error
    assert "Verdict: MET" in text
    assert "ECO101H1 (70%)" in text  # short codes resolved, grades shown
    assert "Calendar prerequisite text" in text


def test_check_prereqs_not_met_lists_what_is_missing(data):
    text, is_error = run_tool(
        "check_prereqs", {"course": "ECO200", "completed": _completed(("ECO101H1", 70), ("ECO102H1", 65))}, data
    )
    assert not is_error and "Verdict: NOT MET" in text
    # The cheapest way to the missing math clause leads the options.
    assert "MAT133Y1" in text and "MAT135H1 + MAT136H1" in text


def test_check_prereqs_below_the_grade_is_not_met_and_says_retake(data):
    text, _ = run_tool(
        "check_prereqs",
        {"course": "ECO200Y1", "completed": _completed(("ECO101H1", 60), ("ECO102H1", 65), ("MAT133Y1", 70))},
        data,
    )
    assert "Verdict: NOT MET" in text and "retake ECO101H1" in text


def test_check_prereqs_unknown_when_a_needed_grade_is_missing(data):
    text, _ = run_tool(
        "check_prereqs",
        {"course": "ECO200Y1", "completed": _completed(("ECO101H1", None), ("ECO102H1", 65), ("MAT133Y1", 70))},
        data,
    )
    assert "Verdict: UNKNOWN" in text
    assert "ask the student" in text.lower() and "ECO101H1" in text


def test_check_prereqs_always_shows_notes_the_student_must_check(data):
    text, _ = run_tool(
        "check_prereqs",
        {"course": "CSC263H1", "completed": _completed(("CSC240H1", 80), ("STA257H1", 70))},
        data,
    )
    # Courses are satisfied, but the Engineering-only clause is surfaced rather than lost.
    assert "Verdict: MET" in text and "Engineering students" in text


def test_check_prereqs_the_csc263_example_is_not_met(data):
    text, _ = run_tool("check_prereqs", {"course": "CSC263", "completed": _completed(("CSC148", None), ("MAT223", None))}, data)
    assert "Verdict: NOT MET" in text
    assert "CSC236H1" in text and "CSC240H1" in text and "STA237H1" in text


def test_check_prereqs_cross_campus_completed_codes_pass_through(data):
    text, _ = run_tool(
        "check_prereqs", {"course": "CSC263H1", "completed": _completed(("CSC236H5", 75), ("STAB57H3", 80))}, data
    )
    assert "Verdict: MET" in text and "CSC236H5" in text


def test_check_prereqs_reports_completed_codes_it_cannot_match(data):
    text, _ = run_tool(
        "check_prereqs", {"course": "CSC111H1", "completed": _completed(("CSC110Y1", 75), ("ZZZ", None))}, data
    )
    assert "Verdict: MET" in text
    assert "'ZZZ'" in text  # said out loud instead of silently dropped


def test_check_prereqs_course_without_prerequisites_is_met(data):
    # ANT204H1 lists no prerequisites in the calendar.
    text, is_error = run_tool("check_prereqs", {"course": "ANT204H1", "completed": []}, data)
    assert not is_error and "no prerequisites" in text.lower()


def test_check_prereqs_without_a_structured_entry_gives_the_raw_text_and_unknown(data):
    # PSY100H1-style courses absent from the entry map: never guess, show the text.
    code = next(
        c.get_course_code() for c in data.courses
        if c.get_prerequisites().strip() and c.get_prerequisites() not in data.prereq_entries
    )
    text, is_error = run_tool("check_prereqs", {"course": code, "completed": []}, data)
    assert not is_error and "Verdict: UNKNOWN" in text and "isn't structured" in text


def test_check_prereqs_unknown_course_is_an_error_with_hints(data):
    text, is_error = run_tool("check_prereqs", {"course": "CSC9999", "completed": []}, data)
    assert is_error and "not found" in text.lower()


def test_check_prereqs_retired_code_points_to_replacements(data):
    text, is_error = run_tool("check_prereqs", {"course": "MAT137Y1", "completed": []}, data)
    assert not is_error and "MAT148H1" in text and "retired" in text.lower()


def test_check_prereqs_missing_data_is_a_clear_error_not_a_crash(base_data):
    text, is_error = run_tool("check_prereqs", {"course": "ECO200Y1", "completed": []}, base_data)
    assert is_error and "isn't loaded" in text


# ── program_progress ────────────────────────────────────────────────────────
def test_program_progress_lists_one_line_per_requirement(data):
    text, is_error = run_tool(
        "program_progress", {"program": "ASMIN1478", "completed": ["ECO101", "ECO102", "ECO310H1"]}, data
    )
    assert not is_error
    assert "Economics Minor" in text
    assert "MET" in text and "PARTLY MET" in text and "CAN'T CHECK" in text
    assert "0.5 of 1.0" in text
    # The unchecked line echoes the calendar text so Claude can read it out.
    assert "Complete the capstone." in text
    # The limitation is stated where the numbers are, not buried.
    assert "once" in text.lower()


def test_program_progress_accepts_an_exact_program_name(data):
    text, is_error = run_tool("program_progress", {"program": "economics minor (arts program)", "completed": []}, data)
    assert not is_error and "NOT MET" in text


def test_program_progress_unknown_program_is_an_error(data):
    from unittest.mock import patch

    import advisor_tools

    # No semantic match: stub the embedding search so the test stays offline.
    with patch.object(advisor_tools, "search_programs_by_message", return_value=[]):
        text, is_error = run_tool("program_progress", {"program": "Basket Weaving Major", "completed": []}, data)
    assert is_error and "No program" in text


def test_program_progress_program_without_structured_rules_says_so(data):
    other = next(p.program_code for p in data.programs if p.program_code != "ASMIN1478")
    text, is_error = run_tool("program_progress", {"program": other, "completed": []}, data)
    assert is_error and "get_program" in text


def test_program_progress_missing_data_is_a_clear_error(base_data):
    text, is_error = run_tool("program_progress", {"program": "ASMIN1478", "completed": []}, base_data)
    assert is_error and "isn't loaded" in text


# ── Generated data files (skipped until the offline job has produced them) ──
needs_prereq_file = pytest.mark.skipif(not PREREQ_TREES_FILE.exists(), reason="prereq_trees.json not generated yet")
needs_program_file = pytest.mark.skipif(
    not PROGRAM_REQUIREMENTS_FILE.exists(), reason="program_requirements_structured.json not generated yet"
)


@needs_prereq_file
def test_generated_prereq_file_covers_every_catalog_prerequisite_string():
    entries = load_prereq_entries()
    texts = {c.get_prerequisites() for c in course_catalog if c.get_prerequisites().strip()}
    assert texts <= set(entries)
    # No invalid entry survives: failed entries carry no tree, ok entries are internally consistent.
    for entry in entries.values():
        if entry.parse_status == "failed":
            assert entry.tree is None


@needs_program_file
def test_generated_program_file_only_references_real_programs():
    structured = load_program_requirements()
    real = {p.program_code for p in load_programs()}
    assert set(structured) <= real
    raw = json.loads(PROGRAM_REQUIREMENTS_FILE.read_text(encoding="utf-8"))
    assert len(raw["programs"]) == len(structured)


# ── Wiring in main.py ───────────────────────────────────────────────────────
def test_system_prompt_tells_claude_when_to_use_the_new_tools():
    import main

    prompt = main.ADVISOR_SYSTEM_PROMPT
    assert "check_prereqs" in prompt and "program_progress" in prompt
    # Claude must explain results, not recompute them (that was the whole point).
    assert "never" in prompt.lower() and "recompute" in prompt.lower()


def test_main_loads_the_structured_data_into_the_advisor_catalog():
    import main

    # None when the files are absent, a dict when present: never an exception at import.
    expected_prereq = PREREQ_TREES_FILE.exists()
    expected_programs = PROGRAM_REQUIREMENTS_FILE.exists()
    assert (main._ADVISOR_DATA.prereq_entries is not None) == expected_prereq
    assert (main._ADVISOR_DATA.program_requirements is not None) == expected_programs


def test_load_optional_swallows_a_corrupt_file_and_returns_none(tmp_path, caplog):
    import main

    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    # A corrupt data file must not stop the whole chat server from starting.
    assert main._load_optional(lambda: load_prereq_entries(bad), "prerequisite data") is None
    assert "prerequisite data" in caplog.text


# ── The eval cases' expected answers, against the real generated data ───────
@pytest.fixture(scope="module")
def real_data(base_data) -> CatalogData:
    if not (PREREQ_TREES_FILE.exists() and PROGRAM_REQUIREMENTS_FILE.exists()):
        pytest.skip("generated requirement files not built yet")
    return dataclasses.replace(
        base_data, prereq_entries=load_prereq_entries(), program_requirements=load_program_requirements()
    )


def test_real_data_eco200_yes_for_the_g16_student(real_data):
    text, is_error = run_tool(
        "check_prereqs",
        {"course": "ECO200Y1", "completed": _completed(("ECO101", 70), ("ECO102", 65), ("MAT135", None), ("MAT136", None))},
        real_data,
    )
    assert not is_error and "Verdict: MET" in text


def test_real_data_eco200_no_when_eco101_is_under_the_minimum(real_data):
    text, _ = run_tool(
        "check_prereqs",
        {"course": "ECO200Y1", "completed": _completed(("ECO101", 60), ("ECO102", 65), ("MAT133", 72))},
        real_data,
    )
    assert "Verdict: NOT MET" in text and "retake ECO101H1" in text


def test_real_data_eco200_unknown_without_grades(real_data):
    text, _ = run_tool(
        "check_prereqs",
        {"course": "ECO200Y1", "completed": _completed(("ECO101", None), ("ECO102", None), ("MAT133", None))},
        real_data,
    )
    assert "Verdict: UNKNOWN" in text


def test_real_data_csc263_no_for_csc148_and_mat223(real_data):
    text, _ = run_tool(
        "check_prereqs", {"course": "CSC263", "completed": _completed(("CSC148", None), ("MAT223", None))}, real_data
    )
    assert "Verdict: NOT MET" in text
    assert "CSC236H1" in text and "CSC240H1" in text and "STA237H1" in text


def test_real_data_econ_minor_only_upper_year_credit_is_left(real_data):
    text, _ = run_tool(
        "program_progress",
        {"program": "ASMIN1478", "completed": ["ECO101", "ECO102", "MAT133", "ECO200Y1"]},
        real_data,
    )
    assert "1 partly met" not in text and "0.0 of 1.0" in text
    assert text.count("- MET") == 3 and "NOT MET" in text


def test_real_data_csc236_reads_its_minimum_grades(real_data):
    # "60% or higher in CSC148H1 ..." is the wording most prerequisites use for grades.
    ok, _ = run_tool(
        "check_prereqs", {"course": "CSC236H1", "completed": _completed(("CSC148H1", 75), ("CSC165H1", 70))}, real_data
    )
    low, _ = run_tool(
        "check_prereqs", {"course": "CSC236H1", "completed": _completed(("CSC148H1", 55), ("CSC165H1", 70))}, real_data
    )
    assert "Verdict: MET" in ok and "Verdict: NOT MET" in low


# ── Short codes for courses outside the catalog; ignored-course safety ──────
def test_short_code_for_a_course_only_named_in_the_prereq_text_still_resolves(data):
    # STA247H1 is in CSC263H1's prerequisite text but not in our catalog, so the
    # guard can't expand "STA247"; the entry's own codes must.
    text, _ = run_tool(
        "check_prereqs", {"course": "CSC263", "completed": _completed(("CSC236", None), ("STA247", None))}, data
    )
    assert "Verdict: MET" in text and "Couldn't match" not in text


def test_fallback_prefers_st_george_suffixes_over_other_campuses(data):
    # CSC236 matches CSC236H1 and CSC236H5 in the text; H1 is the student's likely meaning.
    text, _ = run_tool(
        "check_prereqs", {"course": "CSC263", "completed": _completed(("CSC236", None), ("STA247", None))}, data
    )
    assert "CSC236H1" in text and "CSC236H5" not in text.split("Clause 1/2")[1].split("\n")[0]


def test_unresolved_short_code_keeps_its_warning(data):
    text, _ = run_tool(
        "check_prereqs", {"course": "CSC263", "completed": _completed(("CSC236", None), ("ZZZ999", None))}, data
    )
    assert "'ZZZ999'" in text


def test_an_ignored_course_turns_not_met_into_unknown(data):
    # The ignored course might be exactly the missing one, so "NOT MET" would be a guess.
    text, _ = run_tool(
        "check_prereqs", {"course": "CSC263", "completed": _completed(("CSC236", None), ("ZZZ999", None))}, data
    )
    assert "Verdict: UNKNOWN" in text and "ZZZ999" in text
    assert "NOT MET" not in text.split("Clause")[0]


def test_an_ignored_course_does_not_change_a_met_verdict(data):
    text, _ = run_tool(
        "check_prereqs",
        {"course": "CSC263", "completed": _completed(("CSC236H1", None), ("STA257H1", None), ("ZZZ999", None))},
        data,
    )
    assert "Verdict: MET" in text


def test_program_progress_resolves_short_codes_from_the_programs_own_rules(data):
    # ECO310H1 isn't named in the minor's rules, but ECO101 is; the fallback uses rule codes.
    text, _ = run_tool("program_progress", {"program": "ASMIN1478", "completed": ["ECO101", "ZZZ999"]}, data)
    assert "ECO101H1" in text and "'ZZZ999'" in text
