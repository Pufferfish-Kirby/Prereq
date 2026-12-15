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
    _detect_no_prereqs,
    _detect_year_level,
    _filter_by_breadth,
    _filter_by_year,
    _filter_no_prereqs,
)

# Every no-prerequisite note starts with this, so the rewriter can find and
# replace a stale one when it re-checks filters (see apply_interpretation).
NO_PREREQ_NOTE_PREFIX = "No-prerequisite filter"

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
_RELATED_COUNT = 4

# Retired St. George codes -> the current course(s) that replaced them.
# Hand-checked against courses_all_enriched.json: every replacement exists and
# its exclusions list the retired code (e.g. MAT148H1 and MAT149H1 both exclude
# MAT137Y1). Exclusions alone aren't proof of replacement (they also list
# UTM/UTSC twins), so only same-subject successors are listed here; anything
# else gets the softer "related" hint below. Ordered by how often the catalog's
# prerequisite/exclusion text still cites the old code.
RETIRED_CODES: dict[str, list[str]] = {
    "MAT157Y1": ["MAT158H1", "MAT159H1"],   # confirmed: MAT158/159 each exclude MAT157Y1
    "MAT137Y1": ["MAT148H1", "MAT149H1"],   # confirmed by the project owner + exclusions
    "MAT235Y1": ["MAT235H1", "MAT236H1"],   # Vector Calculus I/II, both exclude MAT235Y1
    "INS201Y1": ["INS201H1", "INS202H1"],   # each excludes only INS201Y1
    "POL208Y1": ["POL208H1"],               # same title, excludes POL208Y1
    "DTS200Y1": ["DTS200H1"],               # same title, excludes DTS200Y1
    "NEW240Y1": ["CSE240H1"],               # New College program renamed CSE; excludes NEW240H1/Y1
    "HST209H1": ["PHS209H1"],               # HST -> PHS rename; PHS209H1 excludes only HST209H1
    "HST250H1": ["PHS250H1"],               # HST -> PHS rename; PHS250H1 excludes only HST250H1
}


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
    # Retired code -> its current replacement(s), e.g. {"MAT137Y1": ["MAT148H1", "MAT149H1"]}.
    # Retired codes are NOT also listed in unknown_codes.
    retired: dict[str, list[str]] = field(default_factory=dict)
    # Unknown code -> current courses whose exclusions mention it. Related, not equivalent.
    related: dict[str, list[str]] = field(default_factory=dict)
    # Filters retrieval should apply, already sanity-checked (see check()).
    year: int | None = None
    breadth_categories: set[int] | None = None
    # How many catalog courses pass the breadth (+ year) filter, if one is active.
    breadth_pool_size: int | None = None
    # True when retrieval should keep only courses with blank prerequisites.
    no_prereqs: bool = False
    # Courses left after every active filter (breadth, year, no-prereq), when no_prereqs is on.
    no_prereq_pool_size: int | None = None
    notes: list[str] = field(default_factory=list)

    def retrieval_codes(self) -> list[str]:
        """
        Codes whose details retrieval should always inject: what the student
        named plus the replacements for any retired code, so asking about
        MAT137 puts MAT148H1/MAT149H1's real data in front of the advisor.
        """
        codes = list(self.known_codes)
        for replacements in self.retired.values():
            codes.extend(code for code in replacements if code not in codes)
        return codes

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
        # Missing code -> current courses whose exclusions cite it. Built once
        # from exclusion text, so a retired code nobody hand-mapped still gets
        # a pointer to the courses that took its place in the calendar.
        catalog = set(self._codes)
        self._excluded_by: dict[str, list[str]] = {}
        for course in course_list:
            for cited in _CODE_TOKEN_RE.findall(course.get_exclusions().upper()):
                # St. George codes only (suffix campus digit 1): UTM/UTSC twins
                # like MAT137Y5 are missing by design, not retired.
                if cited not in catalog and cited.endswith("1"):
                    self._excluded_by.setdefault(cited, []).append(course.get_course_code())
        # Only keep replacements that really exist, so a future catalog
        # refresh that drops one can't make the guard inject a dead code.
        self._retired = {
            old: [code for code in new if code in catalog]
            for old, new in RETIRED_CODES.items()
            if any(code in catalog for code in new)
        }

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

    def _retired_match(self, token: str) -> tuple[str, list[str]] | None:
        """(retired code, replacements) when a token like "MAT137" names a retired course."""
        for old, new in self._retired.items():
            if old.startswith(token):
                return old, new
        return None

    def _related(self, token: str) -> list[str]:
        """
        Current courses whose exclusions mention the token (any H/Y suffix).
        Same-department courses first: STA248H1 is cited by 16 courses, and
        the STA ones are far likelier successors than ECO or PSY stats courses.
        """
        found: list[str] = []
        for cited, citing in self._excluded_by.items():
            if cited.startswith(token):
                found.extend(code for code in citing if code not in found)
        found.sort(key=lambda code: (code[:3] != token[:3], code))
        return found[:_RELATED_COUNT]

    def check(self, message: str) -> CheckedQuery:
        """Normalize, verify, and annotate one chat message."""
        normalized = self._join_split_codes(re.sub(r"\s+", " ", message).strip())
        result = CheckedQuery(original=message, search_text=normalized[:MAX_SEARCH_CHARS])

        for raw in _CODE_TOKEN_RE.findall(normalized):
            token = raw.upper()
            matches = self._resolve(token)
            # Checked before the department test: a retired code's department
            # can be gone entirely (HST was renamed PHS).
            retired = None if matches else self._retired_match(token)
            # Only real department prefixes count — "ABC123" is noise, not a typo'd course.
            if retired is None and token[:3] not in self._departments:
                continue
            if matches:
                result.known_codes.extend(m for m in matches if m not in result.known_codes)
            elif retired is not None:
                old, new = retired
                result.retired.setdefault(old, new)
            elif token not in result.unknown_codes:
                result.unknown_codes.append(token)
                result.suggestions[token] = self._suggest(token)
                related = self._related(token)
                if related:
                    result.related[token] = related
                    # Don't repeat a related course in the "nearby" hint too.
                    result.suggestions[token] = [s for s in result.suggestions[token] if s not in related]

        for old, new in result.retired.items():
            result.notes.append(
                f"{old} was retired; its replacement is {' + '.join(new)}. Their details "
                f"are in the course list below — answer about the replacement, and say "
                f"so, rather than describing {old} from memory."
            )
        for token in result.unknown_codes:
            hint = ", ".join(result.suggestions[token])
            related = result.related.get(token)
            result.notes.append(
                f"{token} is not in Prereq's course data (it may be offered at another "
                f"campus, retired, or missing from our scrape). Say you don't have its "
                f"details instead of describing it from memory."
                + (f" Courses that list {token} as an exclusion (related, not "
                   f"necessarily equivalent): {', '.join(related)}." if related else "")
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
        # Any named code (known, retired or unknown) makes "without prereqs" a
        # question about that course, not a request for prereq-free courses.
        no_prereqs = _detect_no_prereqs(text, result.retrieval_codes() + result.unknown_codes)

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

        if no_prereqs:
            # Narrow whatever the breadth/year checks settled on, so the count
            # Claude is told matches the exact pool retrieval will search.
            if breadth:
                base = pool
            elif year is not None:
                base = _filter_by_year(self._courses, year)
            else:
                base = self._courses
            narrowed = _filter_no_prereqs(base)
            scope = _scope_phrase(breadth, year)
            if not narrowed:
                # Keep the other filters and drop this one, rather than
                # handing Claude an empty course list.
                result.notes.append(
                    f"{NO_PREREQ_NOTE_PREFIX} dropped: no course{scope} in Prereq's data "
                    f"has a blank prerequisite field, so the list below includes courses "
                    f"with prerequisites. Say so, and name each suggestion's prerequisites."
                )
                no_prereqs = False
            else:
                result.no_prereq_pool_size = len(narrowed)
                result.notes.append(
                    f"{NO_PREREQ_NOTE_PREFIX} applied: {len(narrowed)} courses{scope} in "
                    f"Prereq's data have no prerequisites (a blank prerequisite field means "
                    f"none, not unknown); the course list below is drawn only from them. "
                    f"No prerequisites can still come with an enrolment restriction, e.g. "
                    f"'open only to first-year students' — check each description before "
                    f"calling a course open to everyone."
                )

        result.year = year
        result.breadth_categories = breadth
        result.no_prereqs = no_prereqs


def _scope_phrase(breadth: set[int] | None, year: int | None) -> str:
    """
    Describe the active filters for a note, e.g. " in breadth 3 (...) at the 100 level".
    Says nothing about breadth when none is set, so the rewriter's "breadth
    already handled?" check isn't fooled by a breadth-free note.
    """
    phrase = f" in breadth {_breadth_label(breadth)}" if breadth else ""
    if year is not None:
        phrase += f" at the {year}00 level"
    return phrase


def _breadth_label(categories: set[int]) -> str:
    """e.g. "2 (Thought, Belief and Behaviour) and 4 (Living Things ...)"."""
    parts = [f"{n} ({BREADTH_CATEGORIES[n]})" for n in sorted(categories)]
    return " and ".join(parts)
