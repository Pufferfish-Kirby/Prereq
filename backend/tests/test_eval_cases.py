"""
Tests for the eval case set (evals/cases.py).

Nothing is mocked: these are data-integrity checks against the real catalog
and program files, so a typo in a case fails here instead of silently
weakening a paid eval run (build_reference skips unknown codes).
"""

import re

from evals.cases import CASES, CATEGORIES
from evals.retrieval_cases import RETRIEVAL_CASES
from program_data import load_programs
from scoring import courses


def test_case_ids_unique() -> None:
    ids = [case.id for case in CASES]
    assert len(ids) == len(set(ids))


def test_reference_codes_exist() -> None:
    # Checked against the catalog itself, not known_codes: unknown reference
    # codes would be dropped without warning when the judge reference is built.
    catalog = {course.get_course_code() for course in courses}
    for case in CASES:
        missing = set(case.reference_codes) - catalog
        assert not missing, f"{case.id}: {missing}"


def test_reference_programs_exist() -> None:
    known = {program.program_code for program in load_programs()}
    for case in CASES:
        missing = set(case.reference_programs) - known
        assert not missing, f"{case.id}: {missing}"


def test_every_case_has_a_grader() -> None:
    # A case with no rubric, mention list or constraints would always pass.
    for case in CASES:
        assert case.rubric or case.must_mention or case.must_not_mention or case.constraints, case.id


def test_categories_known() -> None:
    assert all(case.category in CATEGORIES for case in CASES)
    # Every category should actually be used.
    assert {case.category for case in CASES} == set(CATEGORIES)


def test_must_mention_patterns_compile() -> None:
    # must_mention entries are regexes; a bad pattern would crash mid-run, after API spend.
    for case in CASES:
        for pattern in case.must_mention + case.must_not_mention:
            re.compile(pattern)


def test_retrieval_cases_unique_and_gold_exists() -> None:
    ids = [case.id for case in RETRIEVAL_CASES]
    assert len(ids) == len(set(ids))
    catalog = {course.get_course_code() for course in courses}
    for case in RETRIEVAL_CASES:
        assert not set(case.must_include) - catalog, case.id
