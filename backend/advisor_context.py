"""
advisor_context.py — turns Course and Program objects into the text Claude reads.

Holds the data dictionary (what each field in that text means) and the
formatters for course and program blocks. Kept out of main.py so the advisor's
tools (which look up a course or program mid-answer) render data exactly the
way the prefetched context does. It never imports main, so it can't create an
import cycle.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

# Type-only imports: importing scoring for real loads the whole course catalog,
# and these formatters only need the objects they're handed.
if TYPE_CHECKING:
    from program_data import Program
    from scoring import Course


# The field guide for the course/program blocks below, written once here so
# the prompt describes exactly the labels these formatters print. Plain text
# with no braces, because main.py runs the prompt through str.format().
DATA_DICTIONARY = """DATA DICTIONARY — how to read the course and program context:
- Course codes, e.g. ECO101H1: department (3 letters; codes starting with J are
  joint courses shared by departments), level (1xx introductory up to 4xx
  advanced; the level alone doesn't bar anyone, but first-years should be
  careful above 100-level), H = half course (0.5 credit) or Y = full course
  (1.0 credit), then a campus digit (1 = St. George). Our data covers St. George
  only. Codes ending in 5 are UTM (Mississauga) courses and codes ending in 3
  are UTSC (Scarborough) courses (UTSC levels are letters, e.g. CSCB63H3). In
  prerequisite and exclusion lists they are the other campuses' versions, not
  older versions of the course. A few codes end in 0 instead (e.g. CSC396Y0); our data doesn't say what
  that digit means, so don't explain it, but if a program lists one it counts
  for that program. 0xx numbers (e.g. CSC099Y1, IFP020Y1) are learning
  communities and foundation courses, not regular subject courses.
- "Prerequisites: none" means the calendar lists no prerequisite. It does NOT
  mean unknown. The course may still limit who can enrol (see
  Restrictions/notes). In prerequisite text, "/" or "OR" = any one of; "," or
  "and" = all of; brackets group options; "(67%)" = a minimum grade.
  Departments can remove students who lack a prerequisite, and can also waive one.
- Corequisites: take it at the same time, or have already completed it.
- Exclusions: the courses overlap heavily. A student won't get degree credit for
  both; the second one taken becomes "Extra" (no degree credit, not in the GPA),
  though it can still serve as a prerequisite. "none listed" = no exclusions.
- Recommended preparation (not required): suggested background only. Never
  present it as a prerequisite.
- Restrictions/notes: sentences pulled from the full calendar description
  (enrolment limits, permission, CR/NCR, sequencing notes). The Description line
  is cut short, so check this line for rules. If the line is absent, our data
  found no such sentence, which is not a promise that none exist.
- Breadth: the number in parentheses is the category (1–5); students write it
  as BR3, B3 or "breadth 3". "none (doesn't count toward breadth)" means exactly
  that; "not yet assigned" means the calendar says TBA.
- Terms offered: Fall = Sept–Dec, Winter = Jan–Apr. "full year (Sept–Apr)" is one
  Y course spanning both terms; "offered in Fall and again in Winter" is a
  one-term course the student can take in either. Summer offerings are not in
  our data, so never say a course has no summer section.
- Difficulty and Workload: AI estimates on a 1–10 scale, not student reviews or
  grade averages.
- Programs: "open enrolment" = a student with 4.0 completed credits can enrol.
  "limited enrolment" = minimum courses/grades, often competitive; meeting a
  minimum doesn't guarantee a spot. "enrolment suspended" = not accepting new
  students. A year section that's missing means no requirements are listed for
  that year. Group A/B/C are pick-lists governed by the Criteria lines.
  Specialists are usually 10–14 credits, Majors 6–8, Minors 4. A degree needs
  1 Specialist, or 2 Majors, or 1 Major + 2 Minors."""


# ── Courses ──────────────────────────────────────────────────────────────

# Descriptions run 500–1500+ chars; at 10 courses the full text would bloat the
# prompt for little gain. ~280 chars says what a course is about, and the
# Restrictions/notes line recovers the rules that the cut drops.
DESCRIPTION_CHAR_BUDGET = 280
# Cap on the Restrictions/notes line. Most notes are 1–3 sentences (<250 chars);
# the cap only stops a wall of repeated rules from crowding out other courses.
NOTES_CHAR_BUDGET = 300

DEFAULT_COURSE_LIST_HEADER = (
    "Relevant UofT courses for this query, including courses mentioned earlier "
    "in this conversation. Use these to ground any specific course claim — do "
    "not cite course codes that are not listed here:"
)

# A sentence starting a calendar note. Case-sensitive on purpose: "NOTE:" and
# "Note that…" are markers, but lowercase "take note of" is ordinary prose.
_NOTE_MARKER_RE = re.compile(r"^\(?(?:NOTE|Note)\b")
# Phrases that carry an enrolment rule wherever they appear in a sentence.
# Case-insensitive since the calendar writes both "Restricted to" and "restricted to".
_RESTRICTION_RE = re.compile(
    r"(?-i:\bNOTE\b|\bNote\b)|open only to|restricted to|permission|CR/NCR|priority",
    re.IGNORECASE,
)
# Split after . ! ? only when the next sentence starts with a capital or "(",
# so abbreviations followed by lowercase ("e.g. the") don't split mid-sentence.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"])")
# Breadth values the scraper stores when a course has no category.
_NO_BREADTH_VALUES = {"", "none"}


def truncate_text(text: str, limit: int) -> str:
    """
    Shorten text to roughly `limit` chars, cutting at a word boundary and
    adding an ellipsis. A hard slice can end mid-word ("...introduc"), which
    reads as broken data; we only back up to a space that's past the halfway
    mark, so one very long token can't shrink the result to almost nothing.
    """
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    last_space = cut.rfind(" ")
    if last_space > limit * 0.5:
        cut = cut[:last_space]
    return cut.rstrip() + "…"


def extract_restriction_notes(description: str, limit: int = NOTES_CHAR_BUDGET) -> str:
    """
    Pull the rule-carrying sentences out of a full course description.

    A sentence is kept if it matches a restriction phrase, or if it follows a
    sentence that opened with "NOTE"/"Note" (a note usually runs to the end of
    the description, e.g. CSC108H1's "You may not take..." comes after its
    NOTE). Searching the full text matters because most notes sit past the
    280-char Description cut. Returns "" when nothing matches.
    """
    kept: list[str] = []
    in_note = False
    for sentence in _SENTENCE_SPLIT_RE.split((description or "").strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        if _NOTE_MARKER_RE.search(sentence):
            in_note = True
        if in_note or _RESTRICTION_RE.search(sentence):
            kept.append(sentence)
    return truncate_text(" ".join(kept), limit)


def format_breadth(breadth: list[str]) -> str:
    """
    Render a course's breadth list, mapping the scraper's placeholder values.
    "None" (261 courses) and blank (109) both mean the course earns no breadth;
    "TBA" (4) is kept distinct because a category may still be assigned.
    """
    real = [value.strip() for value in breadth if value.strip().lower() not in _NO_BREADTH_VALUES | {"tba"}]
    if real:
        return "; ".join(real)
    if any(value.strip().lower() == "tba" for value in breadth):
        return "not yet assigned (the calendar says TBA)"
    return "none (doesn't count toward breadth)"


def _or_none_listed(text: str) -> str:
    # Calendar fields always print, even when empty, so Claude can tell "this
    # course has no exclusions" apart from "the exclusions weren't shown".
    return text.strip() or "none listed"


def format_course(course: Course) -> str:
    """
    Format one course as a labelled block, one field per line.

    Explicit labels (rather than a dense one-liner) make it unambiguous which
    text is the prerequisite and which is the breadth. Prerequisite and
    exclusion text is passed through verbatim: it encodes OR-choices and
    grouped options, and "simplifying" it would misstate what a student needs.
    The header line's shape is relied on by tests and must not change.
    """
    description = truncate_text(course.get_description(), DESCRIPTION_CHAR_BUDGET) or "(no description available)"
    lines = [
        f"- {course.get_course_code()} — {course.get_name()} ({course.get_credits()} credit)",
        f"  Description: {description}",
        # Blank prerequisites mean the calendar lists none, so say "none", not "none listed".
        f"  Prerequisites: {course.get_prerequisites().strip() or 'none'}",
        f"  Corequisites: {_or_none_listed(course.get_corequisites())}",
        f"  Exclusions: {_or_none_listed(course.get_exclusions())}",
        f"  Recommended preparation (not required): {_or_none_listed(course.get_recommended_preparation())}",
    ]
    # Unlike the calendar fields above, this line is found by a regex, so it's
    # omitted when empty: printing "none" would claim more than the regex knows.
    notes = extract_restriction_notes(course.get_description())
    if notes:
        lines.append(f"  Restrictions/notes: {notes}")
    lines += [
        f"  Breadth: {format_breadth(course.get_breadth())}",
        f"  Terms offered: {course.get_terms_label()}",
        f"  Difficulty: {course.difficulty}/10, Workload: {course.workload}/10 "
        f"(AI-estimated; 1 = easiest/lightest, 10 = hardest/heaviest)",
    ]
    return "\n".join(lines)


def format_course_list(
    pairs: Iterable[tuple[Course, float]],
    header: str = DEFAULT_COURSE_LIST_HEADER,
) -> str:
    """
    Format (course, score) pairs, as search returns them, under one header.
    Scores are ignored: Claude ranks by fit to the question, and a raw cosine
    number would only invite it to quote meaningless precision. Returns "" for
    no courses, so callers can skip the block and keep the prompt clean.
    """
    blocks = [format_course(course) for course, _score in pairs]
    if not blocks:
        return ""
    return header + "\n\n" + "\n\n".join(blocks)


# ── Programs ─────────────────────────────────────────────────────────────

# Wording for each Program.enrolment_status() value. "not stated" says so
# plainly rather than defaulting to "open", which is how ASMAJ1021 (no
# enrolment text at all) used to be mislabelled.
_ENROLMENT_LABELS = {
    "limited": "limited enrolment",
    "open": "open enrolment",
    "suspended": "enrolment suspended (not accepting new students)",
    "not stated": "enrolment type not stated in our data (check the calendar)",
}


def format_program(prog: Program) -> str:
    """
    Format one program: a header line, its enrolment rules, ASIP, then the
    completion requirements.

    Enrolment text is shown in full, never capped: the CS Specialist's grade
    minimums sit at the very end of its paragraph, and a "how do I get into
    CS" answer depends on exactly that text.
    """
    lines = [
        f"- {prog.name} [{prog.type}] ({prog.program_code}): "
        f"{prog.completion_summary}, {_ENROLMENT_LABELS[prog.enrolment_status()]}"
    ]
    if prog.enrolment_general or prog.enrolment_pathways or prog.enrolment_notes:
        lines.append("Enrolment requirements:")
        if prog.enrolment_general:
            lines.append(f"  {prog.enrolment_general.strip()}")
        for pathway in prog.enrolment_pathways:
            lines.append(f"  Admission path: {(pathway.get('heading') or '').strip()}")
            if pathway.get("description"):
                lines.append(f"    {pathway['description'].strip()}")
            for requirement in pathway.get("requirements") or []:
                if requirement.strip():
                    lines.append(f"    - {requirement.strip()}")
        for note in prog.enrolment_notes:
            if note.strip():
                lines.append(f"  Note: {note.strip()}")
    if prog.asip:
        lines.append(f"ASIP (Arts & Science Internship Program): {prog.asip.strip()}")
    if prog.formatted_requirements:
        lines.append(prog.formatted_requirements)
    return "\n".join(lines)
