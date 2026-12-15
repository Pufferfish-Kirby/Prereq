"""
Tests for the retrieval eval's cases and metrics (evals/retrieval_cases.py).

Mocking boundary: none. The metrics are pure functions and the gold-code test
reads the real catalog, so nothing here calls Voyage or Claude.
"""
import scoring
from advisor_context import format_course_list
from evals.checks import Constraints
from evals.retrieval_cases import RETRIEVAL_CASES, constraint_precision, recall, retrieved_codes

CODE_TO_COURSE = {c.get_course_code(): c for c in scoring.courses}


def test_retrieval_gold_codes_exist() -> None:
    # A typo in a gold code would silently score every run as a miss.
    for case in RETRIEVAL_CASES:
        for code in case.must_include:
            assert code in CODE_TO_COURSE, f"{case.id}: {code} not in catalog"


def test_recall_math() -> None:
    assert recall({"A", "B"}, ["A", "C"]) == 0.5


def test_recall_empty_gold_is_one() -> None:
    # Constraint-only cases have no gold codes; recall must not divide by zero.
    assert recall({"A"}, []) == 1.0


def test_constraint_precision_math() -> None:
    constraints = Constraints(breadth={3}, no_prereqs=True)
    # ECO101H1 fits, CSC263H1 does not (breadth and prereqs): 1 of 2.
    assert constraint_precision({"ECO101H1", "CSC263H1"}, CODE_TO_COURSE, constraints) == 0.5
    # Codes we can't look up are skipped, and nothing verifiable gives 1.0
    # (nothing violated) rather than a crash.
    assert constraint_precision({"CSC236H5"}, CODE_TO_COURSE, constraints) == 1.0


def test_retrieved_codes_ignores_codes_only_mentioned() -> None:
    # CSC263H1's prereq text names CSC236H1, but only CSC263H1 is an entry.
    course = CODE_TO_COURSE["CSC263H1"]
    context = format_course_list([(course, 1.0)])
    assert "CSC236H1" in context
    assert retrieved_codes(context) == {"CSC263H1"}
