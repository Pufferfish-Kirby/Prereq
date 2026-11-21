"""
Query guard — checks a student's chat message before retrieval uses it.

Sits between the raw /chat message and the search layer. It normalizes how
students type course codes, verifies every code against the catalog, and
sanity-checks the breadth/year filters, so retrieval never runs on a misread
query and the advisor is told plainly what the data does and doesn't cover.

Deterministic (regex + catalog lookups) rather than an extra LLM call: it adds
no latency or cost per message, and every check is unit-testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from scoring import (
    BREADTH_CATEGORIES,
    Course,
    _detect_breadth_categories,
    _detect_year_level,
    _filter_by_breadth,
    _filter_by_year,
)

# Retrieval only needs the gist of a message. Capping what reaches the
# embedding call keeps a pasted transcript from inflating Voyage cost, while
# Claude still receives the full message text.
MAX_SEARCH_CHARS = 2000

# Department prefixes that are also everyday words ("courses FOR 200 level").
# For these, "for 200" is only read as a code when typed in capitals.
_WORD_LIKE_DEPARTMENTS = frozenset({"ACT", "CAR", "COG", "FOR", "NEW"})

# "csc 108", "CSC-108", "csc 108h1" -> joined into one code token. The
# lookahead skips "MAT 200 level" / "CSC 300-series", which describe a level,
# not a specific course.
_SPLIT_CODE_RE = re.compile(
    r"\b([A-Za-z]{3})[\s\-]+(\d{3})([HYhy]\d?)?\b(?![\s\-]*(?:level|lvl|series|years?)\b)"
)

# A code-shaped token: 3-letter department + 3 digits + optional H/Y suffix.
# Narrower than scoring._COURSE_CODE_RE (2–4 letters) on purpose: every St.
# George prefix is exactly 3 letters, so this can't flag "year2025" as a course.
_CODE_TOKEN_RE = re.compile(
    r"\b([A-Za-z]{3}\d{3}(?:[HYhy]\d?)?)\b(?![\s\-]*(?:level|lvl|series)\b)"
)

_SUGGESTION_COUNT = 3


@dataclass
class CheckedQuery:
    """Everything the guard verified about one message, ready for retrieval."""

    original: str
    # Code-normalized, length-capped text for search (never shown to Claude).
    search_text: str
    # Full catalog codes the student referred to, e.g. "CSC108" -> "CSC108H1".
    known_codes: list[str] = field(default_factory=list)
    # Code-shaped tokens with a real department prefix but no catalog entry.
    unknown_codes: list[str] = field(default_factory=list)
    suggestions: dict[str, list[str]] = field(default_factory=dict)
    # Filters retrieval should apply, already sanity-checked (see check()).
    year: int | None = None
    breadth_categories: set[int] | None = None
    # How many catalog courses pass the breadth (+ year) filter, if one is active.
    breadth_pool_size: int | None = None
    notes: list[str] = field(default_factory=list)

    def advisor_notes(self) -> str:
        """Format the checks as a system-prompt block; empty when nothing to say."""
        if not self.notes:
            return ""
        lines = [
            "QUERY CHECK (verified by the server against Prereq's course data "
            "before retrieval — treat these as facts):"
        ]
        lines.extend(f"- {note}" for note in self.notes)
        return "\n".join(lines)


class QueryGuard:
    """
    Built once at startup from the course catalog; check() runs per message.

    A class (not bare functions) so the catalog indexes — sorted codes,
    department set, per-department number lists — are computed once, not per request.
    """

    def __init__(self, course_list: list[Course]) -> None:
        self._courses = course_list
        self._codes = sorted(c.get_course_code() for c in course_list)
        self._departments = {code[:3] for code in self._codes}
        # department -> [(course number, full code)] for "did you mean" lookups.
        self._by_department: dict[str, list[tuple[int, str]]] = {}
        for code in self._codes:
            self._by_department.setdefault(code[:3], []).append((int(code[3:6]), code))

    # ── Step 1: normalize ────────────────────────────────────────────────────
    def _join_split_codes(self, text: str) -> str:
        """Rewrite "csc 108" as "CSC108" when the letters are a real department."""

        def _join(match: re.Match) -> str:
            letters, digits, suffix = match.group(1), match.group(2), match.group(3) or ""
            department = letters.upper()
            if department not in self._departments:
                return match.group(0)
            if department in _WORD_LIKE_DEPARTMENTS and not letters.isupper():
                return match.group(0)
            return f"{department}{digits}{suffix.upper()}"

        return _SPLIT_CODE_RE.sub(_join, text)

    # ── Step 2: verify codes ─────────────────────────────────────────────────
    def _resolve(self, token: str) -> list[str]:
        """Catalog codes a token refers to; "CSC108" expands to "CSC108H1"."""
        return [code for code in self._codes if code.startswith(token)]

    def _suggest(self, token: str) -> list[str]:
        """Same-department codes with the nearest course numbers."""
        number = int(token[3:6])
        neighbours = self._by_department.get(token[:3], [])
        ranked = sorted(neighbours, key=lambda pair: (abs(pair[0] - number), pair[1]))
        return [code for _, code in ranked[:_SUGGESTION_COUNT]]

    def check(self, message: str) -> CheckedQuery:
        """Normalize, verify, and annotate one chat message."""
        normalized = self._join_split_codes(re.sub(r"\s+", " ", message).strip())
        result = CheckedQuery(original=message, search_text=normalized[:MAX_SEARCH_CHARS])

        for raw in _CODE_TOKEN_RE.findall(normalized):
            token = raw.upper()
            # Only real department prefixes count — "ABC123" is noise, not a typo'd course.
            if token[:3] not in self._departments:
                continue
            matches = self._resolve(token)
            if matches:
                result.known_codes.extend(m for m in matches if m not in result.known_codes)
            elif token not in result.unknown_codes:
                result.unknown_codes.append(token)
                result.suggestions[token] = self._suggest(token)

        for token in result.unknown_codes:
            hint = ", ".join(result.suggestions[token])
            result.notes.append(
                f"{token} is not in Prereq's course data (it may be offered at another "
                f"campus, retired, or missing from our scrape). Say you don't have its "
                f"details instead of describing it from memory."
                + (f" Nearby {token[:3]} courses in the data: {hint}." if hint else "")
            )

        self._check_filters(normalized, result)
        return result

    # ── Step 3: sanity-check filters ─────────────────────────────────────────
    def _check_filters(self, text: str, result: CheckedQuery) -> None:
        """
        Detect breadth/year once, and fix combinations that would return nothing.

        Each fix becomes a note, so the advisor explains why a filter was relaxed
        instead of presenting an empty or off-filter list as a direct answer.
        """
        year = _detect_year_level(text)
        breadth = _detect_breadth_categories(text)

        if breadth is not None and not breadth:
            # The detector returns an empty set for "I've done all five" — no filter left to apply.
            result.notes.append(
                "The student says they have completed all five breadth categories, "
                "so breadth no longer constrains their choices."
            )
            breadth = None

        if breadth:
            pool = _filter_by_breadth(self._courses, breadth)
            if year is not None:
                pool_with_year = _filter_by_year(pool, year)
                if not pool_with_year:
                    result.notes.append(
                        f"No course in Prereq's data is both year-{year} and in breadth "
                        f"{_breadth_label(breadth)}; the course list was widened to all years."
                    )
                    year = None
                else:
                    pool = pool_with_year
            result.breadth_pool_size = len(pool)
            year_phrase = f" at the {year}00 level" if year is not None else ""
            result.notes.append(
                f"Breadth filter applied: {_breadth_label(breadth)}. {len(pool)} courses "
                f"in Prereq's data match{year_phrase}; the course list below is a sample "
                f"of them, not the full set."
            )

        result.year = year
        result.breadth_categories = breadth


def _breadth_label(categories: set[int]) -> str:
    """e.g. "2 (Thought, Belief and Behaviour) and 4 (Living Things ...)"."""
    parts = [f"{n} ({BREADTH_CATEGORIES[n]})" for n in sorted(categories)]
    return " and ".join(parts)
