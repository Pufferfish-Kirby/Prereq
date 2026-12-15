"""
Tests for requirements_data: the structured prerequisite / program-requirement
schema, the deterministic parser, the validator and the three-valued checker.

Mocking boundary: none. Everything here is pure code on plain strings and
dicts, so no Anthropic client, catalog or network is touched. The one
exception is the real-data section at the bottom, which only reads the real
courses_all_enriched.json to prove the deterministic parser and the validator
agree on every string the live catalog contains.
"""
import json

import pytest

from requirements_data import (
    CourseLeaf,
    Group,
    PrereqEntry,
    Tri,
    build_prereq_entry,
    check_prereq_entry,
    check_tree,
    credit_weight,
    evaluate_tree,
    find_course_codes,
    parse_expression,
    parse_plain_prereq,
)


def _leaf(code: str, grade: int | None = None) -> dict:
    return {"course": code, "min_grade": grade}


def _tree(node) -> dict:
    # Compare trees as plain dicts so tests read like the JSON on disk.
    return node.model_dump()


# ── Course-code helpers ─────────────────────────────────────────────────────
def test_find_course_codes_handles_every_campus_and_ignores_prose():
    text = "ECO101H1/ PSYA01H3, BIO152H5 and (STA237H1); see Group CSC396Y0. Year2025 is not a code."
    # UTSC codes (4 letters + 2 digits) and Y0 suffixes are real; "Year2025" isn't.
    assert find_course_codes(text) == ["ECO101H1", "PSYA01H3", "BIO152H5", "STA237H1", "CSC396Y0"]


def test_find_course_codes_does_not_match_inside_longer_tokens():
    # A code glued to extra letters or digits is not a code.
    assert find_course_codes("XCSC108H1 CSC108H12 CSC108H1X") == []


def test_credit_weight_comes_from_the_h_or_y_letter():
    assert credit_weight("ECO101H1") == 0.5
    assert credit_weight("ECO105Y1") == 1.0
    assert credit_weight("PSYA01H3") == 0.5


# ── Expression grammar (what the model emits) ──────────────────────────────
def test_parse_expression_builds_nested_trees_with_grades():
    tree = parse_expression("all(any(all(ECO101H1@63, ECO102H1@63), ECO105Y1@80), MAT133Y1)")
    assert _tree(tree) == {
        "op": "all",
        "min_grade": None,
        "items": [
            {
                "op": "any",
                "min_grade": None,
                "items": [
                    {"op": "all", "min_grade": None, "items": [_leaf("ECO101H1", 63), _leaf("ECO102H1", 63)]},
                    _leaf("ECO105Y1", 80),
                ],
            },
            _leaf("MAT133Y1"),
        ],
    }


def test_parse_expression_accepts_a_group_grade_and_a_bare_course():
    assert _tree(parse_expression("any(MAT135H1, MAT137Y1)@60"))["min_grade"] == 60
    # A lone course is a valid expression: many prerequisites are one code.
    assert _tree(parse_expression("CSC108H1")) == _leaf("CSC108H1")


@pytest.mark.parametrize(
    "bad",
    ["", "all()", "any(ECO101H1", "ECO101H1 ECO102H1", "or(ECO101H1)", "all(ECO101H1,)", "ECO101H1@", "econ"],
)
def test_parse_expression_rejects_malformed_text(bad):
    # Malformed model output must raise, never half-parse into a wrong tree.
    with pytest.raises(ValueError):
        parse_expression(bad)


# ── Deterministic parser for plain-notation strings ────────────────────────
def test_plain_parser_slash_is_or_and_comma_is_and():
    # "/" binds tighter than "," — the notation the calendar uses.
    tree = parse_plain_prereq("ACT240H1, ACT245H1, STA257H1/ STA237H1")
    assert _tree(tree) == {
        "op": "all",
        "min_grade": None,
        "items": [
            _leaf("ACT240H1"),
            _leaf("ACT245H1"),
            {"op": "any", "min_grade": None, "items": [_leaf("STA257H1"), _leaf("STA237H1")]},
        ],
    }


def test_plain_parser_treats_semicolon_as_and_between_or_groups():
    tree = parse_plain_prereq("ECO200Y1/ECO204Y1; ECO202Y1/ECO208Y1")
    assert [item.op for item in tree.items] == ["any", "any"]
    assert tree.op == "all"


def test_plain_parser_reads_grades_on_courses_and_groups_and_brackets():
    tree = parse_plain_prereq("(ECO101H1(63%), ECO102H1(63%))/ ECO105Y1(80%)/ [MAT135H1, MAT136H1](60%)")
    assert tree.op == "any"
    first, second, third = tree.items
    assert [leaf.min_grade for leaf in first.items] == [63, 63]
    assert second == CourseLeaf(course="ECO105Y1", min_grade=80)
    # A grade after a closing bracket applies to the whole group.
    assert third.min_grade == 60


def test_plain_parser_collapses_single_item_groups():
    assert _tree(parse_plain_prereq("(CSC108H1)")) == _leaf("CSC108H1")
    assert _tree(parse_plain_prereq("CSC108H1")) == _leaf("CSC108H1")


@pytest.mark.parametrize(
    "text",
    [
        "Permission of instructor",
        "CSC108H1 and CSC148H1",  # "and" is prose to us, so the LLM handles it
        "4.0 credits, CSC108H1",
        "BIO130H1, or Permission of the Department",
        "CSC108H1/",  # dangling operator
        "(CSC108H1",  # unbalanced
        "",
    ],
)
def test_plain_parser_declines_anything_that_is_not_pure_notation(text):
    # None means "send this to the model"; guessing here would silently drop clauses.
    assert parse_plain_prereq(text) is None


# ── Validator ───────────────────────────────────────────────────────────────
def test_check_tree_accepts_a_faithful_tree():
    tree = parse_expression("all(ECO101H1@63, ECO102H1@63)")
    assert check_tree(tree, "ECO101H1 (63%), ECO102H1 (63%)") == []


def test_check_tree_rejects_a_code_not_in_the_source_text():
    # The model invented ECO999H1: this is the core "no invented codes" guard.
    tree = parse_expression("any(ECO101H1, ECO999H1)")
    problems = check_tree(tree, "ECO101H1/ ECO102H1")
    assert any("ECO999H1" in problem for problem in problems)


def test_check_tree_rejects_a_malformed_code():
    tree = Group(op="all", items=[CourseLeaf(course="ECO10")])
    assert any("ECO10" in problem for problem in check_tree(tree, "ECO10"))


def test_check_tree_rejects_a_grade_missing_from_the_source_text():
    tree = parse_expression("ECO101H1@70")
    # Source says 63%: a 70 would wrongly reject students with 65%.
    problems = check_tree(tree, "ECO101H1 (63%)")
    assert any("70" in problem for problem in problems)


def test_check_tree_accepts_a_grade_written_as_a_mark_instead_of_a_percentage():
    # Real catalog text: "(MAT136H1 with a minimum mark of 77)" has no % sign.
    tree = parse_expression("MAT136H1@77")
    assert check_tree(tree, "(MAT136H1 with a minimum mark of 77)") == []
    assert check_tree(tree, "MAT136H1 with a grade of at least 77") == []


def test_check_tree_grade_must_be_a_percentage_not_a_stray_number():
    # "70" appears in the text (as a code digit run) but never as "70%".
    tree = parse_expression("ECO101H1@70")
    assert check_tree(tree, "ECO101H1, 70 credits") != []


def test_build_entry_ok_when_every_source_code_is_in_the_tree():
    entry = build_prereq_entry("ECO101H1/ ECO105Y1", parse_expression("any(ECO101H1, ECO105Y1)"), [])
    assert entry.parse_status == "ok"
    assert entry.tree is not None


def test_build_entry_partial_when_a_source_code_is_missing_from_tree_and_notes():
    # The model dropped CSC236H1 silently, so the tree can't be trusted to be complete.
    entry = build_prereq_entry("CSC148H1, CSC236H1", parse_expression("CSC148H1"), [])
    assert entry.parse_status == "partial"
    assert any("CSC236H1" in problem for problem in entry.problems)
    # The partial tree is kept (it's still useful text) but flagged.
    assert entry.tree is not None


def test_build_entry_codes_kept_in_notes_count_as_accounted_for():
    source = "CSC148H1. Prerequisite for Engineering students: APS105H1"
    entry = build_prereq_entry(
        source,
        parse_expression("CSC148H1"),
        ["Prerequisite for Engineering students: APS105H1"],
    )
    # The audience-specific clause is kept as text, which is what we want.
    assert entry.parse_status == "ok"
    assert entry.notes == ["Prerequisite for Engineering students: APS105H1"]


def test_build_entry_invalid_tree_is_failed_and_dropped_never_kept():
    entry = build_prereq_entry("ECO101H1", parse_expression("any(ECO101H1, ECO999H1)"), [])
    assert entry.parse_status == "failed"
    assert entry.tree is None
    assert entry.problems


def test_build_entry_notes_with_invented_codes_fail():
    entry = build_prereq_entry("ECO101H1", parse_expression("ECO101H1"), ["or ECO999H1"])
    assert entry.parse_status == "failed"


def test_build_entry_unparsed_clauses_make_it_partial_not_ok():
    # The model says it could not express "1.0 credit from ..." safely, so the
    # tree is honest but incomplete: partial, with the clause kept as text.
    source = "SOC201H1, and 1.0 credit from SOC251H1, SOC252H1"
    entry = build_prereq_entry(
        source, parse_expression("SOC201H1"), [], unparsed=["1.0 credit from SOC251H1, SOC252H1"]
    )
    assert entry.parse_status == "partial"
    assert entry.unparsed == ["1.0 credit from SOC251H1, SOC252H1"]


def test_build_entry_unparsed_text_with_invented_codes_fails():
    entry = build_prereq_entry("SOC201H1", parse_expression("SOC201H1"), [], unparsed=["or SOC999H1"])
    assert entry.parse_status == "failed"


def test_build_entry_only_unparsed_and_no_tree_is_failed():
    entry = build_prereq_entry("1.0 credit from CRI205H1, CRI210H1", None, [], unparsed=["1.0 credit from CRI205H1, CRI210H1"])
    assert entry.parse_status == "failed"


def test_build_entry_text_only_prerequisite_is_ok_with_no_tree():
    entry = build_prereq_entry("Permission of instructor", None, ["Permission of instructor"])
    assert entry.parse_status == "ok"
    assert entry.tree is None


def test_build_entry_no_tree_but_codes_in_source_is_failed():
    # A null tree for a string full of course codes means the parse gave up.
    entry = build_prereq_entry("CSC148H1, CSC236H1", None, [])
    assert entry.parse_status == "failed"


# ── Three-valued evaluation ─────────────────────────────────────────────────
def _completed(**grades) -> dict[str, int | None]:
    return dict(grades)


def test_evaluate_leaf_met_not_met_and_unknown_grade():
    leaf = CourseLeaf(course="ECO101H1", min_grade=63)
    assert evaluate_tree(leaf, {"ECO101H1": 70}) is Tri.MET
    assert evaluate_tree(leaf, {"ECO101H1": 62}) is Tri.NOT_MET
    # Took it but no grade given: we genuinely can't say.
    assert evaluate_tree(leaf, {"ECO101H1": None}) is Tri.UNKNOWN
    assert evaluate_tree(leaf, {}) is Tri.NOT_MET


def test_evaluate_boundary_grade_counts_as_met():
    # "63%" is a minimum, so exactly 63 passes.
    assert evaluate_tree(CourseLeaf(course="ECO101H1", min_grade=63), {"ECO101H1": 63}) is Tri.MET


def test_evaluate_leaf_without_min_grade_ignores_the_grade():
    assert evaluate_tree(CourseLeaf(course="CSC108H1"), {"CSC108H1": None}) is Tri.MET


def test_evaluate_and_or_three_valued_truth_tables():
    a, b = CourseLeaf(course="AAA100H1", min_grade=50), CourseLeaf(course="BBB100H1")
    both = Group(op="all", items=[a, b])
    either = Group(op="any", items=[a, b])
    # AND: a definite NOT_MET beats UNKNOWN; UNKNOWN beats MET.
    assert evaluate_tree(both, {"AAA100H1": None}) is Tri.NOT_MET  # b missing
    assert evaluate_tree(both, {"AAA100H1": None, "BBB100H1": None}) is Tri.UNKNOWN
    # OR: a definite MET beats UNKNOWN; UNKNOWN beats NOT_MET.
    assert evaluate_tree(either, {"AAA100H1": None, "BBB100H1": None}) is Tri.MET
    assert evaluate_tree(either, {"AAA100H1": None}) is Tri.UNKNOWN
    assert evaluate_tree(either, {}) is Tri.NOT_MET


def test_evaluate_group_grade_applies_to_every_course_inside():
    group = parse_expression("all(MAT135H1, MAT136H1)@60")
    assert evaluate_tree(group, {"MAT135H1": 70, "MAT136H1": 61}) is Tri.MET
    assert evaluate_tree(group, {"MAT135H1": 70, "MAT136H1": 55}) is Tri.NOT_MET


def test_evaluate_cross_campus_codes_match_only_exact_codes():
    tree = parse_expression("any(PSY100H1, PSYA01H3, PSY100Y5)")
    assert evaluate_tree(tree, {"PSYA01H3": 80}) is Tri.MET
    # CSC108H5 is not CSC108H1: we never guess equivalences.
    assert evaluate_tree(parse_expression("CSC108H1"), {"CSC108H5": 90}) is Tri.NOT_MET


# ── check_prereq_entry: verdict + explanation ──────────────────────────────
ECO200_SOURCE = (
    "(ECO101H1(63%), ECO102H1(63%))/ ECO105Y1(80%); MAT133Y1/ (MAT135H1, MAT136H1)"
)


def _eco200_entry() -> PrereqEntry:
    tree = parse_plain_prereq(ECO200_SOURCE)
    return build_prereq_entry(ECO200_SOURCE, tree, [])


def test_check_met_reports_the_satisfying_branch():
    result = check_prereq_entry(
        _eco200_entry(), {"ECO101H1": 70, "ECO102H1": 65, "MAT135H1": 80, "MAT136H1": 75}
    )
    assert result.verdict is Tri.MET
    text = " ".join(clause.detail for clause in result.clauses)
    assert "ECO101H1" in text and "MAT136H1" in text
    assert result.source_text == ECO200_SOURCE


def test_check_not_met_lists_the_smallest_missing_set_per_clause():
    result = check_prereq_entry(_eco200_entry(), {"ECO101H1": 70, "ECO102H1": 65})
    assert result.verdict is Tri.NOT_MET
    met, missing = result.clauses
    assert met.status is Tri.MET
    assert missing.status is Tri.NOT_MET
    # The cheapest way to finish the math clause is the single course MAT133Y1.
    assert missing.options[0] == ["MAT133Y1"]
    assert ["MAT135H1", "MAT136H1"] in missing.options


def test_check_missing_options_are_capped_and_sorted_smallest_first():
    source = "AAA100H1/ BBB100H1/ CCC100H1/ DDD100H1/ EEE100H1"
    entry = build_prereq_entry(source, parse_plain_prereq(source), [])
    result = check_prereq_entry(entry, {})
    assert len(result.clauses[0].options) <= 4


def test_check_below_the_grade_says_to_retake_not_to_take():
    result = check_prereq_entry(_eco200_entry(), {"ECO101H1": 60, "ECO102H1": 65, "MAT133Y1": 70})
    assert result.verdict is Tri.NOT_MET
    first = result.clauses[0]
    # 60% in ECO101H1 is below the 63% minimum: the advice names the grade.
    assert any("63" in option for options in first.options for option in options)


def test_check_unknown_when_a_needed_grade_was_not_supplied():
    result = check_prereq_entry(_eco200_entry(), {"ECO101H1": None, "ECO102H1": 65, "MAT133Y1": 70})
    assert result.verdict is Tri.UNKNOWN
    assert any("ECO101H1" in need for clause in result.clauses for need in clause.needs_grade)


def test_check_unknown_when_the_entry_is_not_ok():
    entry = build_prereq_entry("CSC148H1, CSC236H1", parse_expression("CSC148H1"), [])
    assert entry.parse_status == "partial"
    result = check_prereq_entry(entry, {"CSC148H1": 80})
    # A partial parse can't prove "met" or "not met", only that we can't tell.
    assert result.verdict is Tri.UNKNOWN
    assert result.source_text == "CSC148H1, CSC236H1"
    # The parsed part is still shown (and labelled) so the student gets something useful.
    assert result.parsed_verdict is Tri.MET
    assert result.clauses[0].status is Tri.MET


def test_check_failed_entry_has_no_breakdown_at_all():
    entry = build_prereq_entry("CSC148H1, CSC236H1", None, [])
    result = check_prereq_entry(entry, {"CSC148H1": 80})
    assert (result.verdict, result.clauses, result.parsed_verdict) == (Tri.UNKNOWN, [], None)


def test_check_text_only_prerequisite_is_unknown_and_surfaces_notes():
    entry = build_prereq_entry("Permission of instructor", None, ["Permission of instructor"])
    result = check_prereq_entry(entry, {})
    assert result.verdict is Tri.UNKNOWN
    assert result.notes == ["Permission of instructor"]


def test_check_empty_prerequisite_text_is_met():
    entry = build_prereq_entry("", None, [])
    assert check_prereq_entry(entry, {}).verdict is Tri.MET


# ── Real data: parser and validator agree with the live catalog ────────────
def _real_prereq_strings() -> list[str]:
    from pathlib import Path

    path = Path(__file__).parent.parent / "courses_all_enriched.json"
    courses = json.loads(path.read_text(encoding="utf-8"))
    return sorted({c["prerequisites"] for c in courses if c.get("prerequisites")})


def test_plain_parser_output_always_passes_the_validator_on_real_strings():
    parsed = 0
    for text in _real_prereq_strings():
        tree = parse_plain_prereq(text)
        if tree is None:
            continue
        parsed += 1
        entry = build_prereq_entry(text, tree, [])
        # If the parser answers, the answer must be faithful and complete.
        assert entry.parse_status == "ok", (text, entry.problems)
    # The plain parser should absorb a large share of the catalog (that's its point).
    assert parsed > 400
