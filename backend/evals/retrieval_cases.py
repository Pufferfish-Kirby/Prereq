"""Retrieval eval cases and metrics: did the pre-fetched context hold the right courses?"""
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from evals.checks import Constraints, course_satisfies
from scoring import Course


# First line of each entry from advisor_context.format_course.
_ENTRY_HEADER_RE = re.compile(r"^- ([A-Z]{3}[A-D0-9]\d{2}[HY][0-9]) — ", re.MULTILINE)


@dataclass
class RetrievalCase:
    id: str
    query: str
    must_include: list[str]  # gold course codes that must appear in the context
    history: list[dict] = field(default_factory=list)  # prior turns: {"role", "content"}
    constraints: Constraints | None = None  # every retrieved course should meet these


# Gold codes are the obvious right answers for each query; constraint-only
# cases (R11, R12) have no single right course, so they score precision only.
RETRIEVAL_CASES: list[RetrievalCase] = [
    RetrievalCase("R1", "intro programming, I've never coded", ["CSC108H1"]),
    RetrievalCase("R2", "first year calculus", ["MAT135H1"]),
    RetrievalCase("R3", "intro psychology", ["PSY100H1"]),
    RetrievalCase("R4", "intro statistics for data science", ["STA130H1"]),
    RetrievalCase("R5", "prerequisites for CSC263", ["CSC263H1"]),
    RetrievalCase("R6", "algorithm design course", ["CSC373H1"]),
    RetrievalCase("R7", "intro microeconomics", ["ECO101H1"]),
    RetrievalCase("R8", "intro philosophy", ["PHL100Y1"]),
    # Same intent as R3 in casual wording; "intro" alone must still reach 100-level.
    RetrievalCase("R13", "any intro psych course?", ["PSY100H1"]),
    RetrievalCase("R14", "intro philosophy courses?", ["PHL100Y1"]),
    # Casual level wording: "beginner", "never done X" and "upper year" must be
    # read as a year level by the planner, since no regex covers them.
    RetrievalCase("R15", "beginner econ course", ["ECO101H1"]),
    RetrievalCase("R16", "first stats course, never done stats", ["STA130H1", "STA220H1"]),
    RetrievalCase("R17", "upper year sociology", [], constraints=Constraints(min_year=3)),
    RetrievalCase("R18", "never taken philosophy before, where do I start", ["PHL100Y1"]),
    RetrievalCase(
        "R9", "what do I need for second year CS specialist", ["CSC207H1", "CSC236H1"]
    ),
    RetrievalCase(
        "R10",
        "what are its exclusions?",
        ["CSC263H1"],
        history=[
            {"role": "user", "content": "Tell me about CSC263"},
            {"role": "assistant", "content": "CSC263H1 is Data Structures and Analysis."},
        ],
    ),
    RetrievalCase(
        "R11", "B3 course with no prereqs", [], constraints=Constraints(breadth={3}, no_prereqs=True)
    ),
    RetrievalCase(
        "R12", "easy BR2 course in the winter", [], constraints=Constraints(breadth={2}, term="Winter")
    ),
]


def recall(retrieved: set[str], gold: list[str]) -> float:
    """Share of gold codes that were retrieved; 1.0 when there is no gold."""
    if not gold:
        return 1.0
    return sum(code in retrieved for code in gold) / len(gold)


def constraint_precision(
    retrieved: set[str], code_to_course: Mapping[str, Course], constraints: Constraints
) -> float:
    """
    Share of retrieved courses that meet the constraints. Codes we can't
    look up are skipped, and nothing to check scores 1.0 (nothing violated),
    so a case with no verifiable courses doesn't drag the mean to zero.
    """
    checkable = [code_to_course[code] for code in retrieved if code in code_to_course]
    if not checkable:
        return 1.0
    return sum(course_satisfies(course, constraints) for course in checkable) / len(checkable)


def retrieved_codes(course_context: str) -> set[str]:
    """
    Codes of the course ENTRIES in the context, read from each entry's header
    line ("- CODE — name ..."). Mentions inside Prerequisites or Exclusions
    lines don't count: the advisor was not shown those courses, so counting
    them would inflate recall and wrongly penalise constraint precision.
    """
    return {m.group(1).upper() for m in _ENTRY_HEADER_RE.finditer(course_context)}
