"""
Tests for the program-requirement half of requirements_data: rule validation,
progress evaluation, and the JSON loaders.

Mocking boundary: none. These are pure functions over plain strings and
pydantic models; loaders are pointed at tmp_path files, so no real data file
or Anthropic client is involved.
"""
import json

import pytest

from requirements_data import (
    CreditsFromRule,
    CourseSetRule,
    ProgramRequirements,
    UnstructuredRule,
    build_program_requirement,
    evaluate_program,
    is_no_prereq_text,
    load_prereq_entries,
    load_program_requirements,
    parse_expression,
    build_prereq_entry,
    check_prereq_entry,
    Tri,
)


def _credits_rule(**overrides) -> CreditsFromRule:
    fields = {"credits": 1.0, "departments": [], "min_level": None, "max_level": None, "codes": [], "group": None}
    fields.update(overrides)
    return CreditsFromRule(**fields)


def _program(*requirements) -> ProgramRequirements:
    return ProgramRequirements(program_code="TEST1", name="Test Program", requirements=list(requirements))


def _req(source: str, rule, section: str = "first_year"):
    return build_program_requirement(section, source, rule)


# ── Validation: anything unsafe collapses to unstructured ───────────────────
def test_valid_course_set_is_kept():
    source = "(ECO101H1 and ECO102H1) OR ECO105Y1"
    req = _req(source, CourseSetRule(tree=parse_expression("any(all(ECO101H1, ECO102H1), ECO105Y1)")))
    assert req.rule.kind == "course_set"
    assert req.source_text == source


def test_course_set_with_an_invented_code_becomes_unstructured():
    req = _req("ECO101H1 OR ECO105Y1", CourseSetRule(tree=parse_expression("any(ECO101H1, ECO999H1)")))
    assert req.rule.kind == "unstructured"
    assert "ECO999H1" in (req.rule.reason or "")


def test_course_set_that_drops_a_source_code_becomes_unstructured():
    # Program lines have no notes field, so a dropped code can't be "accounted
    # for" the way it can in a prerequisite: the whole line goes unstructured.
    req = _req("CSC207H1 OR CSC209H1", CourseSetRule(tree=parse_expression("CSC207H1")))
    assert req.rule.kind == "unstructured"


def test_credits_from_requires_filters_to_be_visible_in_the_text():
    source = "1.0 credit from 300+ level ECO courses"
    ok = _req(source, _credits_rule(departments=["ECO"], min_level=300))
    assert ok.rule.kind == "credits_from"
    # A department the line never mentions is an invention.
    assert _req(source, _credits_rule(departments=["MAT"], min_level=300)).rule.kind == "unstructured"
    # So is a level the line never mentions.
    assert _req(source, _credits_rule(departments=["ECO"], min_level=400)).rule.kind == "unstructured"


def test_credits_from_number_may_come_from_the_section_context():
    # The calendar often puts "(ECO Electives, 1.0 credit)" in the heading, not the line.
    req = build_program_requirement(
        "upper_years",
        "300+ level ECO courses",
        _credits_rule(credits=1.0, departments=["ECO"], min_level=300),
        context_text="Third and Higher Years (ECO Electives, 1.0 credit)",
    )
    assert req.rule.kind == "credits_from"


def test_credits_from_rejects_a_credit_total_not_in_the_text():
    req = _req("1.0 credit from 300+ level ECO courses", _credits_rule(credits=2.0, departments=["ECO"], min_level=300))
    assert req.rule.kind == "unstructured"


def test_credits_from_explicit_codes_must_appear_in_the_source():
    source = "1.0 credit from: CRI205H1, CRI210H1"
    assert _req(source, _credits_rule(codes=["CRI205H1", "CRI210H1"])).rule.kind == "credits_from"
    assert _req(source, _credits_rule(codes=["CRI205H1", "CRI999H1"])).rule.kind == "unstructured"


def test_credits_from_needs_some_filter_and_positive_credits():
    assert _req("1.0 credit from anything", _credits_rule()).rule.kind == "unstructured"
    assert _req("0 credit from ECO", _credits_rule(credits=0, departments=["ECO"])).rule.kind == "unstructured"


def test_credits_from_by_level_alone_is_an_overlay_so_stays_unstructured():
    # "including at least 2.0 credits at the 300+ level" is a constraint ON the
    # courses that already fill other requirements. Counting it separately
    # (each course once) would wrongly report it unmet.
    req = _req("including at least 2.0 credits at the 300+ level", _credits_rule(credits=2.0, min_level=300))
    assert req.rule.kind == "unstructured"
    assert "overlap" in req.rule.reason


def test_credits_from_a_named_group_needs_an_explicit_pool():
    # Seen in the real data: "1.0 credit at the 300-/400-level from Group A" came back
    # as levels + a group label only, which would count ANY 300+ course toward Group A.
    source = "at least 1.0 credit at the 300-/400-level from Group A"
    risky = _credits_rule(min_level=300, max_level=400, group="Group A")
    assert _req(source, risky).rule.kind == "unstructured"
    # With the pool spelled out (departments or codes) the label is just a label.
    pooled = _credits_rule(min_level=300, max_level=400, group="Group A", departments=["CSC"])
    assert _req(source + " (CSC courses)", pooled).rule.kind == "credits_from"


def test_credits_numbers_match_with_or_without_the_trailing_zero():
    # "1" and "1.0" are the same number in the calendar's text.
    assert _req("1 credit from ECO courses", _credits_rule(departments=["ECO"])).rule.kind == "credits_from"
    assert _req("0.5 credit from ECO courses", _credits_rule(credits=0.5, departments=["ECO"])).rule.kind == "credits_from"
    # 0.5 must not match inside "10.5".
    assert _req("10.5 credits from ECO courses", _credits_rule(credits=0.5, departments=["ECO"])).rule.kind == "unstructured"


# ── Evaluation ──────────────────────────────────────────────────────────────
def _econ_minor() -> ProgramRequirements:
    return _program(
        _req("(ECO101H1 and ECO102H1) OR ECO105Y1",
             CourseSetRule(tree=parse_expression("any(all(ECO101H1, ECO102H1), ECO105Y1)"))),
        _req("ECO200Y1 OR ECO204Y1 OR ECO206Y1",
             CourseSetRule(tree=parse_expression("any(ECO200Y1, ECO204Y1, ECO206Y1)")), "second_year"),
        _req("1.0 credit from 300+ level ECO courses",
             _credits_rule(departments=["ECO"], min_level=300), "upper_years"),
        build_program_requirement("upper_years", "Take the integrative activity.", UnstructuredRule(reason=None)),
    )


def _status(results, index: int) -> str:
    return results[index].status


def test_progress_reports_met_partly_not_met_and_unchecked():
    results = evaluate_program(_econ_minor(), ["ECO101H1", "ECO102H1", "ECO310H1"])
    assert [r.status for r in results] == ["met", "not met", "partly met", "can't check"]
    # Half a credit of the 1.0 needed, said in credits so the student sees the gap.
    assert "0.5 of 1.0" in results[2].detail
    # Unstructured lines echo the calendar text instead of guessing.
    assert "integrative activity" in results[3].detail


def test_progress_not_met_names_the_smallest_missing_options():
    results = evaluate_program(_econ_minor(), [])
    assert results[0].status == "not met"
    assert "ECO105Y1" in results[0].detail


def test_progress_does_not_count_one_course_toward_two_requirements():
    program = _program(
        _req("ECO200Y1", CourseSetRule(tree=parse_expression("ECO200Y1"))),
        _req("1.0 credit from ECO courses", _credits_rule(departments=["ECO"])),
    )
    # ECO200Y1 is 1.0 credit but already used by the first requirement, so
    # the elective requirement must still be unmet.
    results = evaluate_program(program, ["ECO200Y1"])
    assert [r.status for r in results] == ["met", "not met"]


def test_progress_specific_requirements_claim_courses_before_broad_ones():
    # The broad elective is listed first, but must not steal ECO200Y1 from
    # the named-course requirement that follows it.
    program = _program(
        _req("1.0 credit from ECO courses", _credits_rule(departments=["ECO"])),
        _req("ECO200Y1", CourseSetRule(tree=parse_expression("ECO200Y1"))),
    )
    results = evaluate_program(program, ["ECO200Y1", "ECO220Y1"])
    # Output stays in the calendar's order even though evaluation order differs.
    assert [r.source_text for r in results] == ["1.0 credit from ECO courses", "ECO200Y1"]
    assert [r.status for r in results] == ["met", "met"]


def test_progress_credit_weight_follows_the_h_or_y_letter():
    program = _program(_req("1.0 credit from ECO courses", _credits_rule(departments=["ECO"])))
    assert evaluate_program(program, ["ECO204Y1"])[0].status == "met"
    assert evaluate_program(program, ["ECO101H1", "ECO102H1"])[0].status == "met"
    assert evaluate_program(program, ["ECO101H1"])[0].status == "partly met"


def test_progress_level_bounds_and_exclusions_filter_courses():
    program = _program(
        _req("0.5 credit from 300-/400-level ECO courses except ECO325H1",
             _credits_rule(credits=0.5, departments=["ECO"], min_level=300, max_level=400))
    )
    # 200-level doesn't count.
    assert evaluate_program(program, ["ECO200Y1"])[0].status == "not met"
    assert evaluate_program(program, ["ECO310H1"])[0].status == "met"


def test_progress_explicit_code_list_counts_only_listed_courses():
    program = _program(
        _req("1.0 credit from: CRI205H1, CRI210H1, CRI225H1",
             _credits_rule(codes=["CRI205H1", "CRI210H1", "CRI225H1"]))
    )
    results = evaluate_program(program, ["CRI205H1", "ECO200Y1"])
    assert results[0].status == "partly met"
    assert "CRI205H1" in results[0].detail


def test_progress_course_set_partly_met_when_some_clauses_are_done():
    program = _program(
        _req("CSC108H1, CSC148H1", CourseSetRule(tree=parse_expression("all(CSC108H1, CSC148H1)")))
    )
    results = evaluate_program(program, ["CSC108H1"])
    assert results[0].status == "partly met"
    assert "CSC148H1" in results[0].detail


def test_progress_course_with_a_grade_floor_cannot_be_confirmed():
    program = _program(_req("ECO101H1 (63%)", CourseSetRule(tree=parse_expression("ECO101H1@63"))))
    # Progress takes codes only (no grades), so a graded requirement is "can't check".
    results = evaluate_program(program, ["ECO101H1"])
    assert results[0].status == "can't check"
    assert "63" in results[0].detail


# ── "None" prerequisite text ────────────────────────────────────────────────
def test_literal_none_is_treated_as_no_prerequisite():
    # The catalog has courses whose prerequisite field is the string "None".
    assert is_no_prereq_text("None") and is_no_prereq_text(" n/a ")
    assert not is_no_prereq_text("Permission of instructor")
    entry = build_prereq_entry("None", None, [])
    assert check_prereq_entry(entry, {}).verdict is Tri.MET


# ── Loaders ─────────────────────────────────────────────────────────────────
def test_loaders_return_none_when_the_file_is_missing(tmp_path):
    assert load_prereq_entries(tmp_path / "nope.json") is None
    assert load_program_requirements(tmp_path / "nope.json") is None


def test_loaders_read_what_the_script_writes(tmp_path):
    entry = build_prereq_entry("CSC108H1", parse_expression("CSC108H1"), [])
    prereq_path = tmp_path / "prereq_trees.json"
    prereq_path.write_text(json.dumps({"entries": [entry.model_dump()]}), encoding="utf-8")
    loaded = load_prereq_entries(prereq_path)
    assert loaded is not None and loaded["CSC108H1"].parse_status == "ok"

    program_path = tmp_path / "programs.json"
    program_path.write_text(json.dumps({"programs": [_econ_minor().model_dump()]}), encoding="utf-8")
    programs = load_program_requirements(program_path)
    assert programs is not None and "TEST1" in programs


def test_loader_rejects_a_corrupt_file_loudly(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_prereq_entries(path)
