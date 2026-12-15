"""
Scrapes all Arts & Science programs from the UofT Academic Calendar.

The search-programs page renders programs as an accordion/collapsible list.
Each row shows "Program Name (Type) - PROGRAMCODE" and expands in-place to
show requirements.  requests.get() receives the full HTML including all
collapsed accordion content — JavaScript only toggles visibility, the data
is already in the DOM.  So we only need to fetch this one page (plus any
paginated continuations) and parse the accordion structure directly.

Saves results to backend/app/data/programs.json.
Run from backend/: python scripts/scrape_programs.py
"""

import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

# ── Constants ─────────────────────────────────────────────────────────────────

BASE_URL = "https://artsci.calendar.utoronto.ca"
SEARCH_URL = (
    f"{BASE_URL}/search-programs"
    "?combine=&type=All&field_subject_area_prog_search_value=All"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

MAX_RETRIES = 3
PAGE_DELAY = 1.0

# The title format is "African Studies Major (Arts Program) - ASMAJ1707".
# Code is always at the end after " - ".  Name is everything before it.
# WHY end-anchored: program names can contain hyphens ("French-English
# Translation Minor") so we must match the LAST " - CODE" occurrence.
TITLE_RE = re.compile(
    r'^(.+?)\s*-\s*([A-Z]{2,6}\d{3,4}[A-Z0-9]*)\s*$',
    re.IGNORECASE,
)

# /course/CSC108H1 style hrefs — course code is after the last slash
COURSE_URL_RE = re.compile(r"/course/([A-Z]{2,4}\d{3}[HY]\d)", re.IGNORECASE)

OUTPUT_PATH = Path(__file__).parent.parent / "app" / "data" / "programs.json"

# ── Type inference ─────────────────────────────────────────────────────────────

NAME_TYPE_KEYWORDS = [
    ("Specialist", "Specialist"),
    ("Minor", "Minor"),
    ("Major", "Major"),
]

CODE_PREFIX_TO_TYPE = {
    "ASMAJ": "Major",
    "ASMIN": "Minor",
    "ASSPE": "Specialist",
}


def infer_type(name: str, code: str) -> str:
    for keyword, program_type in NAME_TYPE_KEYWORDS:
        if keyword.upper() in name.upper():
            return program_type
    return CODE_PREFIX_TO_TYPE.get(code[:5].upper(), "Other")


# ── HTTP helper ────────────────────────────────────────────────────────────────

def fetch_html(url: str, retries: int = MAX_RETRIES):
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            # WHY force apparent_encoding: when the server omits a charset in the
            # Content-Type header, requests defaults r.encoding to ISO-8859-1,
            # which turns the calendar's UTF-8 smart quotes/dashes into mojibake
            # (e.g. "saving" → "�saving�").  apparent_encoding sniffs the real
            # encoding from the byte stream so r.text decodes correctly.
            if r.encoding is None or r.encoding.lower() == "iso-8859-1":
                r.encoding = r.apparent_encoding
            return BeautifulSoup(r.text, "html.parser")
        except Exception as exc:
            print(f"    Fetch error (attempt {attempt}/{retries}): {exc}")
            time.sleep(1.5 * attempt)
    return None


# ── Course extraction helpers ──────────────────────────────────────────────────

def extract_courses(el) -> list[str]:
    """Pull /course/CODE hrefs from an element, deduped, in document order."""
    seen = set()
    codes = []
    for a in el.find_all("a", href=True):
        m = COURSE_URL_RE.search(a["href"])
        if m:
            code = m.group(1).upper()
            if code not in seen:
                seen.add(code)
                codes.append(code)
    return codes


def extract_courses_from_text_block(elements: list) -> list[str]:
    """
    Extract courses from a list of BeautifulSoup elements.
    WHY a separate helper: during the state-machine parse we accumulate
    elements into lists before we know the section is complete; this lets
    us call extract_courses on each element and merge.
    """
    seen = set()
    codes = []
    for el in elements:
        if isinstance(el, Tag):
            for code in extract_courses(el):
                if code not in seen:
                    seen.add(code)
                    codes.append(code)
    return codes


def extract_raw(el) -> str:
    raw = el.get_text(separator="\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()


def element_text(el) -> str:
    """Get the stripped text of a single element, with zero-width characters
    removed so every text field (description, summary, notes, asip) is clean —
    not just the ones that pass through clean_requirement."""
    if isinstance(el, NavigableString):
        return _strip_zero_width(str(el)).strip()
    return _strip_zero_width(el.get_text(separator=" ", strip=True))


# ── Section detection helpers ──────────────────────────────────────────────────

def is_bold(el) -> bool:
    """
    True if el is a <strong> or <b> tag, OR if it is a tag whose sole
    meaningful content is wrapped in one.  WHY: the calendar sometimes uses
    <p><strong>Enrolment Requirements</strong></p> rather than a bare <strong>.
    """
    if not isinstance(el, Tag):
        return False
    if el.name in ("strong", "b"):
        return True
    # Single child that is bold
    children = [c for c in el.children if not (isinstance(c, NavigableString) and not c.strip())]
    return len(children) == 1 and isinstance(children[0], Tag) and children[0].name in ("strong", "b")


def bold_text(el) -> str:
    """Return the text of the bold element (or its bold child)."""
    if not isinstance(el, Tag):
        return ""
    if el.name in ("strong", "b"):
        return el.get_text(separator=" ", strip=True)
    child = el.find(["strong", "b"])
    return child.get_text(separator=" ", strip=True) if child else ""


# Heading phrases that mark the 3rd/4th-year block. "higher year" was added
# after the Economics Minor's "Third and Higher Years" heading matched none of
# them, so that whole 1.0-credit section was silently merged into second year.
_UPPER_YEAR_KEYWORDS = ("later year", "upper year", "third year", "fourth year", "higher year")


def is_italic_heading(el) -> bool:
    """
    True if the element is (or contains) an <em>/<i> tag that looks like a
    year heading such as 'First year (2.5 credits):'.
    WHY italic: the UofT calendar consistently uses italic for sub-section
    headings within Completion Requirements.
    """
    if not isinstance(el, Tag):
        return False
    em = el.find(["em", "i"])
    if not em:
        return False
    txt = em.get_text(separator=" ", strip=True).lower()
    return any(kw in txt for kw in ("first year", "second year") + _UPPER_YEAR_KEYWORDS)


def italic_heading_text(el) -> str:
    """
    Join every <em>/<i> in the heading, not just the first. The calendar
    sometimes splits one heading over two tags ("...1.0 credit</em><em>):"),
    and reading only the first one cut the heading off mid-bracket.
    """
    ems = el.find_all(["em", "i"])
    if len(ems) <= 1:
        em = el.find(["em", "i"])
        return em.get_text(separator=" ", strip=True) if em else ""
    text = " ".join(em.get_text(separator=" ", strip=True) for em in ems)
    # Re-close the bracket the tag split opened up: "credit ):" -> "credit):".
    text = re.sub(r"\s+([):])", r"\1", text)
    return text.rstrip(":").strip()


def parse_credits_from_heading(heading_text: str) -> str | None:
    """
    Extract the credit count from headings like 'First year (2.5 credits):'.
    Returns '2.5' or None.
    WHY: downstream consumers want the credit value separately from the label
    so they don't have to parse it again.
    """
    m = re.search(r"\((\d+(?:\.\d+)?)\s+credits?\)", heading_text, re.IGNORECASE)
    return m.group(1) if m else None


def classify_year_heading(heading_text: str) -> str | None:
    """
    Map a heading string to the canonical sub-section key we store it under.
    Returns one of 'first_year', 'second_year', 'upper_years', or None.
    """
    t = heading_text.lower()
    if "first year" in t:
        return "first_year"
    if "second year" in t:
        return "second_year"
    if any(kw in t for kw in _UPPER_YEAR_KEYWORDS):
        return "upper_years"
    return None


# ── Requirement string normalization ───────────────────────────────────────────

# Matches a UofT course code like CSC108H1, MAT237Y1, BCB330Y1, ECE419H1 etc.
# Trailing [A-Z0-9]* tolerates campus suffixes / oddities (e.g. CSC396Y0).
# WHY a module-level constant: it is reused both for code extraction (group
# parsing) and as the building block of the slash-rewrite regex below.
_COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,4}\d{3}[HY]\d[A-Z0-9]*)\b", re.IGNORECASE)

# The bare course-code shape WITHOUT word-boundary anchoring, used inside the
# lookahead/lookbehind of the slash-rewrite regex below.  Kept separate from
# _COURSE_CODE_RE because lookarounds must describe a fixed shape and we do not
# want the trailing [A-Z0-9]* in this context.
_COURSE_CODE_CORE = r"[A-Z]{2,4}\d{3}[HY]\d"

# Zero-width characters the UofT calendar peppers around slashes inside
# hyperlinked course text: ZWSP (U+200B), ZWNJ (U+200C), ZWJ (U+200D),
# BOM (U+FEFF).  They are invisible but corrupt naive matching/display, so we
# strip them up front.  We reference them by codepoint (chr(...)) to keep this
# source file free of literal invisible characters.
_ZERO_WIDTH_CHARS = (chr(0x200B), chr(0x200C), chr(0x200D), chr(0xFEFF))


def _strip_zero_width(text: str) -> str:
    """Remove the invisible zero-width characters the calendar sprinkles around
    slashes and line-break hints.  Left in place they corrupt matching/display
    and crash naive console output on Windows (cp1252 can't encode U+200B)."""
    if not text:
        return text
    for zw in _ZERO_WIDTH_CHARS:
        text = text.replace(zw, "")
    return text

# Core slash-rewrite regex.  Converts '/' to ' OR ' ONLY when the slash sits
# between two course OPERANDS, never inside level notation like "300-/400-level"
# (there the left side ends in '-' and the right side is a bare digit run,
# neither of which matches an operand boundary here).
#
#   Left boundary  (?<=[A-Za-z0-9)]) : the char before the slash is alphanumeric
#       (end of a course code, e.g. "CSC165H1") OR a closing ")" (end of a
#       parenthesised group, e.g. "...CSC111H1)").  It is NOT a hyphen, so
#       "300-/400" is excluded.
#   Right boundary (?=CODE | "(" CODE) : the char(s) after the slash begin a
#       course code directly, OR an opening "(" that immediately introduces a
#       course code (whitespace already collapsed by then).  The digit run "400"
#       in "300-/400-level" does NOT match a code shape, so it is excluded.
_SLASH_TO_OR_RE = re.compile(
    r"(?<=[A-Za-z0-9)])\s*/\s*(?=(?:"
    + _COURSE_CODE_CORE
    + r")|\("
    + _COURSE_CODE_CORE
    + r")"
)


def clean_requirement(text: str) -> str:
    """
    Normalize a raw course-requirement string into a single, human-readable
    string that PRESERVES the calendar's original logical structure.

    WHY a string and not an AST: a previous version built a deeply nested
    {"type": "or", "options": [...]} tree.  That over-complicated downstream
    code, dropped grade percentages, and discarded the brackets/slashes that
    carry meaning.  A normalized string keeps every operator visible
    (commas = AND, " OR " = pick-one, "(...)" = grouping, ";" = sub-requirement
    boundary, "(70%)" = grade threshold) while being trivial to display.

    Three steps:

      1. Strip zero-width characters (U+200B/C/D, U+FEFF).  The calendar inserts
         these around slashes in hyperlinked course text; left in place they
         corrupt later matching and display.

      2. Normalize whitespace: collapse any run of whitespace to one space, then
         remove the space immediately after "(" and immediately before ")" so
         groups read as "(CSC110Y1, CSC111H1)" not "( CSC110Y1, CSC111H1 )".

      3. Convert course-to-course slashes to " OR ".  Only slashes between two
         course operands are rewritten; level notation such as "300-/400-level"
         is deliberately left untouched (see _SLASH_TO_OR_RE).

    Everything else — brackets, commas, semicolons, percentages — is kept
    verbatim.  Returns "" for empty/None input so callers can treat the result
    uniformly.
    """
    if not text:
        return ""

    # Step 1 — strip the invisible zero-width characters.
    text = _strip_zero_width(text)

    # Step 2 — whitespace normalization.
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\(\s+", "(", text)   # no space right after "("
    text = re.sub(r"\s+\)", ")", text)   # no space right before ")"
    text = re.sub(r"\s+([,;])", r"\1", text)  # no space right before "," / ";"

    # Step 3 — course-to-course slash becomes " OR ".  Applied AFTER whitespace
    # collapse so the lookarounds see a clean string.
    text = _SLASH_TO_OR_RE.sub(" OR ", text)

    return text


# Regex to detect a UofT course code — used by _split_requirements_text to
# filter out pure-prose sentences that contain no course code at all.
_HAS_COURSE_CODE_RE = re.compile(r"[A-Z]{2,4}\d{3}[HY]\d", re.IGNORECASE)

# A requirement written as a credit amount plus a pool, with no course code,
# e.g. "1.0 credit from 300+ level ECO courses". Without this exception the
# Economics Minor's only third-year requirement was filtered out as prose.
_CREDIT_POOL_RE = re.compile(
    r"(?:at\s+least\s+(?:a\s+)?)?\d+(?:\.\d+)?\s+credits?\s+(?:from|in|of|at|\d00-level)\b",
    re.IGNORECASE,
)


def _split_requirements_text(text: str) -> list[str]:
    """
    Split a raw multi-requirement string into a clean list of individual
    requirement strings, one per logical requirement line.

    WHY this function: the calendar stores requirements in two layouts:
      (a) Multiple <p>/<li> elements already handled by the caller, yielding
          a newline-joined text where each paragraph is a distinct requirement.
      (b) A single element whose text packs several requirements separated by
          semicolons — e.g. "1. (CSC108H1, CSC148H1); (MAT137Y1)" should
          become ["(CSC108H1, CSC148H1)", "(MAT137Y1)"].

    Steps:
      1. Split on newlines first (paragraph/element boundaries).
      2. Within each paragraph, split further on ";" (sub-requirement separator
         that is SEPARATE from the semicolons inside clean_requirement, which
         only appear as sub-pool separators we actually want to keep).
         WHY split on ";" here: after clean_requirement runs, commas = AND and
         " OR " = pick-one; the semicolons that survive into the final string
         are sub-pool separators ("ECO204Y1 OR ECO206Y1; ECO220Y1 OR ...").
         We deliberately DO split those here to produce one item per pool.
      3. Strip leading numbered markers ("1. ", "2. ", "10. ") from each piece.
      4. Run clean_requirement() on each piece.
      5. Drop empty strings and strings that contain NO course code — this
         filters out pure prose sentences that leaked in as course elements.

    Example:
        Input : "1. (CSC108H1, CSC148H1, CSC165H1 / CSC240H1);"
                "( CSC110Y1, CSC111H1); (MAT137Y1 / MAT157Y1)"
        Output: ["(CSC108H1, CSC148H1, CSC165H1 OR CSC240H1) OR (CSC110Y1, CSC111H1)",
                 "(MAT137Y1 OR MAT157Y1)"]
        (the semicolon splits the two sub-requirements into separate items)
    """
    if not text:
        return []

    results: list[str] = []

    # Step 1: split on paragraph boundaries (newlines from _els_to_text).
    paragraphs = text.split("\n")

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Step 2: split paragraph on ";" to separate sub-requirements.
        # WHY we split here rather than inside clean_requirement: each piece
        # is a standalone requirement that deserves its own list entry.
        pieces = para.split(";")

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            # Step 3: strip leading numbered marker ("1. ", "2. ", "10. ").
            # count=1 ensures we only strip the FIRST occurrence — we never
            # want to touch "3.0" inside a credit value.
            piece = re.sub(r"^\d+\.\s+", "", piece, count=1).strip()

            # Step 4: normalize slashes → " OR ", strip zero-width chars, etc.
            cleaned = clean_requirement(piece)

            # Step 5: drop empty results and pure-prose sentences (no course code).
            # A line opening with a credit amount ("1.0 credit from 300+ level
            # ECO courses") is a real requirement even with no code in it.
            if cleaned and (_HAS_COURSE_CODE_RE.search(cleaned) or _CREDIT_POOL_RE.match(cleaned)):
                results.append(cleaned)

    return results


# ── Group / criteria parsing (upper-year named course pools) ────────────────────

# Matches "Group A:", "Group B:", "Group C:" headings.  These appear inline in
# the joined upper-years text, each followed by that group's course list.
# WHY MULTILINE: _els_to_text joins paragraphs with newlines, so a group
# heading sits at the start of its line.
_GROUP_HEADING_RE = re.compile(r"Group\s+([A-Z])\s*:", re.IGNORECASE)

# Matches the credit-constraint bullets that follow the group definitions, such
# as "at least 2.0 credits from Groups A and/or B ..." or
# "no more than 1.5 credits from Group B ...".
# WHY the (?:\.(?!\d)|[^\n])+ tail: credit values like "2.0"/"1.5" contain dots,
# so we only stop at a sentence-ending period (a dot NOT followed by a digit) or
# a newline — not at the decimal point inside a credit value.
_CRITERIA_RE = re.compile(
    r"(at\s+least|no\s+more\s+than|must\s+include|including)(?:\.(?!\d)|[^\n])+",
    re.IGNORECASE,
)

# Matches the integrative / inquiry-based activity sentence that closes the
# upper-years section.  WHY keyword-based: there is no structural marker; the
# only reliable signal is the phrase itself.
_INTEGRATIVE_RE = re.compile(
    r"integrative[, ]+inquiry|inquiry-based activity",
    re.IGNORECASE,
)

# Matches the lead-in phrase that introduces the credit-constraint bullets,
# e.g. "These 3.0 credits must include:".  WHY: this phrase trails the LAST
# group's course list; we trim the group slice here so it does not leak into
# that group's "courses" string.
_GROUP_TAIL_LEADIN_RE = re.compile(r"These\s+\d+(?:\.\d+)?\s+credits", re.IGNORECASE)

# Matches the in-completion ASIP aside ("Students ... have the option to enrol
# in the Arts & Science Internship Program (ASIP) stream.").  WHY a narrow
# phrase and not a bare "ASIP" search: the integrative-activity sentence ALSO
# mentions ASIP ("Students who complete the ... ASIP ... stream will also meet
# this requirement"), and we must NOT discard that.  Matching "option to
# enrol ... Internship" targets only the standalone aside, which is already
# captured at the top-level `asip` field, so we drop it from year courses.
_ASIP_ASIDE_RE = re.compile(
    r"option to (?:request )?enrol(?:ment)? in (?:the )?"
    r"Arts\s*[&]?\s*Science\s+Internship",
    re.IGNORECASE,
)


def _is_bare_notes_label(text: str) -> bool:
    """True if text is just a "Notes:" / "Note:" label with no content of its
    own.  Such labels precede the actual note list and should not themselves be
    stored as a note."""
    return bool(re.fullmatch(r"notes?\s*:?", text.strip(), re.IGNORECASE))


def parse_groups_from_text(full_text: str) -> list[dict]:
    """
    Detect "Group A:", "Group B:", ... headings in a joined upper-years text
    block and return a structured list of group dicts:

        [{"name": "Group A", "courses": "<clean requirement string>"}, ...]

    WHY a string for "courses" (not a flat code list): the group's course list
    carries the same logical structure as any other requirement — slashes mean
    OR, commas mean AND, semicolons separate sub-pools, "300-/400-level CSC
    course" is meaningful prose.  Running the slice through clean_requirement
    preserves all of that, which a flat list of codes would throw away.

    WHY we parse from joined text rather than element-by-element: in the calendar
    the group heading ("Group A:") and its course list live in the SAME element,
    separated only by the colon.  There is no separate tag for the title, so
    slicing the joined text between consecutive headings is the simplest robust
    approach.
    """
    if not full_text:
        return []

    matches = list(_GROUP_HEADING_RE.finditer(full_text))
    if not matches:
        return []

    groups: list[dict] = []
    for idx, match in enumerate(matches):
        group_name = f"Group {match.group(1).upper()}"

        # The group's text runs from just after its ":" to the start of the next
        # group heading (or end of string for the last group).
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        group_slice = full_text[start:end]

        # The credit-constraint bullets ("at least ...", "no more than ...") come
        # AFTER the last group's course list.  For the final group we trim the
        # slice at the first such bullet so the constraint prose does not leak
        # into the group's "courses" string.
        if idx + 1 == len(matches):
            # Trim at whichever boundary appears first: the "These N credits"
            # lead-in OR the first credit-constraint bullet.  WHY both: the
            # lead-in ("These 3.0 credits must include:") sits BEFORE the first
            # bullet, so trimming only at _CRITERIA_RE would leave the lead-in
            # ("...ECE454H1 These 3.0 credits") dangling on the group's courses.
            cut = len(group_slice)
            leadin = _GROUP_TAIL_LEADIN_RE.search(group_slice)
            if leadin:
                cut = min(cut, leadin.start())
            crit = _CRITERIA_RE.search(group_slice)
            if crit:
                cut = min(cut, crit.start())
            group_slice = group_slice[:cut]

        groups.append({
            "name": group_name,
            "courses": clean_requirement(group_slice),
        })

    return groups


def parse_criteria_from_text(full_text: str) -> list[str]:
    """
    Extract the credit-constraint bullets that follow the group definitions,
    e.g. "at least 2.0 credits from Groups A and/or B at the 300-/400-level...".

    Returned as a list of cleaned sentence strings in document order.  WHY a
    list: these are independent constraints the planner must each satisfy, so a
    flat ordered list is the natural shape.
    """
    if not full_text:
        return []
    # The integrative-activity sentence also contains a trigger word ("including
    # one of the following courses ...") that _CRITERIA_RE would otherwise pick
    # up as a spurious criterion.  Since the integrative sentence is captured
    # separately (integrative_activity), we truncate the scan window at it so it
    # is not double-counted here.
    integrative = _INTEGRATIVE_RE.search(full_text)
    scan_text = full_text[: integrative.start()] if integrative else full_text
    criteria: list[str] = []
    for match in _CRITERIA_RE.finditer(scan_text):
        sentence = clean_requirement(match.group(0))
        # A real constraint always names a credit amount (e.g. "2.0 credits").
        # Requiring a digit drops the bare lead-in fragment "must include:" that
        # _CRITERIA_RE otherwise picks up from "These 3.0 credits must include:".
        if sentence and re.search(r"\d", sentence):
            criteria.append(sentence)
    return criteria


# ── Rich requirements parser ───────────────────────────────────────────────────

def parse_requirements(req_el: Tag) -> dict:
    """
    Parse structured program requirements from an accordion content element.

    The UofT calendar (as of 2025) renders program requirements as a Drupal
    views-row with pre-split field divs:
      - div.views-field-field-enrolment-requirements
      - div.views-field-field-completion-requirements

    When these field divs are present we parse each one directly — this is
    much more reliable than scanning for bold headings in a flat HTML stream,
    because the sections are already structurally separated.

    Fallback: if the field divs are absent (future layout change or
    <details>/<summary> strategy), we run a legacy state-machine walk over
    the flat children of req_el.  The state machine is retained so the
    scraper degrades gracefully instead of silently producing empty output.
    """

    # ── Output skeleton ───────────────────────────────────────────────────────
    # All fields start as None; we only populate them when the corresponding
    # section is detected in the HTML.
    result: dict = {
        "enrolment_requirements": None,
        "asip": None,
        "completion_requirements": None,
    }

    # ── Fast path: Drupal views-field divs ───────────────────────────────────
    # Try to locate the pre-split field containers.  These are present in the
    # Drupal 9/10 "views-row" layout that the A&S calendar uses.  When found,
    # we extract each section independently rather than running the flat
    # state-machine walk.
    enrol_field = req_el.find("div", class_=re.compile(r"views-field-field-enrolment-requirements", re.I))
    comp_field = req_el.find("div", class_=re.compile(r"views-field-field-completion-requirements", re.I))

    if enrol_field or comp_field:
        # At least one structured field div exists — use the field-based parser.
        if enrol_field:
            result["enrolment_requirements"], result["asip"] = _parse_enrolment_field(enrol_field)
        if comp_field:
            result["completion_requirements"] = _parse_completion_field(comp_field)
        return result

    # ── Fallback: flat state-machine walk ─────────────────────────────────────
    # Used when the field divs are absent (e.g. <details>/<summary> strategy
    # or an older layout).  This is the original parser from v1, kept intact
    # so existing non-CS programs that happen to use a different HTML structure
    # are still handled.
    return _parse_requirements_flat(req_el)


# ── Field-based parsers (Drupal views-row layout) ─────────────────────────────

def _split_description_and_courses(elements: list) -> tuple[str | None, list[str]]:
    """
    Given the elements that fall under one enrolment pathway heading, split them
    into a prose "description" and a list of clean requirement strings.

    Heuristic: an element is treated as the course requirement if it contains at
    least one course code (a /course/ link or a code-shaped token); everything
    else before it is descriptive prose.  WHY: the calendar puts an explanatory
    sentence ("Students who do not have the guarantee must complete a
    supplementary application...") before the actual course list, and we want
    them in separate fields.

    Returns (description_or_None, requirements_list).  requirements_list is []
    when the pathway has no course list (e.g. an application-only pathway).

    WHY list[str] instead of a single joined string: each <li> in the pathway
    represents one distinct requirement (e.g. "CSC110Y1 (70%)" is one item and
    "CSC111H1 (77%)" is a second item).  Joining them into a single string with
    ", " made them indistinguishable from commas-as-AND within a single
    requirement.  Returning separate strings lets the caller render them as a
    bullet list or numbered requirements, which is the format the calendar
    intends.
    """
    desc_parts: list[str] = []
    course_parts: list[str] = []
    for el in elements:
        if isinstance(el, Tag) and el.name in ("ul", "ol"):
            # WHY append each <li> as its own item: each bullet is a separate
            # requirement.  Previously they were joined with ", " into one string,
            # but that conflated the "one item per list entry" semantics with the
            # "comma = AND within a single expression" semantics.
            for li in el.find_all("li"):
                li_text = li.get_text(separator=" ", strip=True)
                if li_text:
                    course_parts.append(li_text)
        else:
            text = element_text(el)
            if not text:
                continue
            # extract_courses pulls /course/ hrefs; _COURSE_CODE_RE catches plain
            # code tokens that are not hyperlinked.  Either signals a course list.
            has_course = bool(extract_courses(el)) or bool(_COURSE_CODE_RE.search(text))
            if has_course:
                course_parts.append(text)
            else:
                desc_parts.append(text)

    description = " ".join(desc_parts).strip() or None
    # Run clean_requirement on each piece individually so slash → "OR" rewrites
    # apply correctly within each requirement, not across the joined blob.
    courses = [clean_requirement(p) for p in course_parts if p]
    return description, courses


def _parse_enrolment_field(enrol_field: Tag) -> tuple[dict | None, str | None]:
    """
    Parse the enrolment requirements field div.

    Returns (enrolment_requirements_dict, asip_text_or_None).

    WHY two return values: in the Drupal layout the ASIP paragraph is embedded at
    the END of the enrolment field (logically part of enrolment context even
    though we store it separately).  Splitting here avoids a second pass.

    New output shape:
        {
          "general": "<intro prose>",
          "pathways": [
            {"heading": "For students admitted to ... CMP1 ...:",
             "description": "<prose sentence>",
             "requirements": ["<req 1>", "<req 2>", ...]},
            ...
          ],
          "notes": ["<note>", ...]
        }

    A limited-enrolment program usually has two pathways; a simple program may
    have zero (just "general").  "pathways" and "notes" are omitted when empty so
    we never emit noisy empty containers.
    """
    fc = enrol_field.find("div", class_="field-content") or enrol_field

    enr: dict = {}
    asip_text: str | None = None

    children = [c for c in fc.children if isinstance(c, Tag) and c.name not in ("br",)]

    # Accumulators.  "general" is prose before the first pathway heading; each
    # pathway heading opens a new bucket; notes are collected wherever they
    # appear after the first pathway (or at field end).
    general_els: list = []
    pathways: list[dict] = []          # finished {heading, els:[...]} groups
    current_heading: str | None = None
    current_els: list = []
    notes: list[str] = []
    in_asip = False
    asip_els: list = []
    # Sticky notes flag — same rationale as in _parse_completion_field: a bare
    # "Notes:" label <p> is followed by a separate numbered <ol> of notes that
    # _is_notes_element cannot recognize on its own.
    in_notes = False

    def _flush_pathway() -> None:
        """Finalize the in-progress pathway bucket into the pathways list."""
        nonlocal current_heading, current_els
        if current_heading is not None:
            pathways.append({"heading": current_heading, "els": current_els})
        current_heading = None
        current_els = []

    for el in children:
        text = el.get_text(separator=" ", strip=True)
        if not text:
            continue

        bold = el.find(["strong", "b"])
        bold_txt = bold.get_text(separator=" ", strip=True) if bold else ""

        # ── ASIP detection (checked first so its heading is not mistaken for a
        # pathway heading) ─────────────────────────────────────────────────────
        if re.search(r"arts\s*[&and]+\s*science\s+internship|ASIP", bold_txt, re.IGNORECASE):
            _flush_pathway()
            in_asip = True
            continue
        if in_asip:
            asip_els.append(el)
            continue

        # ── Pathway heading: "For students admitted to ...:" ───────────────────
        if bold_txt and re.search(r"for students admitted to", bold_txt, re.IGNORECASE):
            _flush_pathway()
            current_heading = bold_txt
            in_notes = False  # a new pathway starts fresh, not in notes
            continue

        # ── Notes block (sticky) ────────────────────────────────────────────────
        if in_notes or _is_notes_element(el):
            in_notes = True
            if not _is_bare_notes_label(text):
                notes.extend(_parse_notes(el))
            continue

        # ── Accumulate into the active bucket ──────────────────────────────────
        if current_heading is None:
            general_els.append(el)
        else:
            current_els.append(el)

    _flush_pathway()

    # ── Build the output dict ───────────────────────────────────────────────────
    general_text = _flatten_text(_els_to_text(general_els))
    if general_text:
        enr["general"] = general_text

    built_pathways: list[dict] = []
    for pw in pathways:
        description, requirements = _split_description_and_courses(pw["els"])
        built_pathways.append({
            "heading": pw["heading"],
            "description": description,
            # WHY "requirements" not "courses": each item in this list is a
            # distinct logical requirement (one per calendar bullet/line), not a
            # flat code string.  The name "requirements" matches the target JSON
            # schema and makes the semantics clearer.
            "requirements": requirements,
        })
    if built_pathways:
        enr["pathways"] = built_pathways

    if notes:
        enr["notes"] = notes

    if asip_els:
        asip_text = _flatten_text(_els_to_text(asip_els))

    return (enr if enr else None), asip_text


def _build_year_section(
    year_key: str,
    els: list,
    heading: str | None,
    credits: str | None,
    notes: list[str],
) -> dict:
    """
    Build one year sub-section dict from its accumulated elements.

    Common fields (all years): credits, heading, requirements (list of strings), notes.
    For "upper_years" we additionally derive: description (the lead-in prose),
    groups (named course pools), criteria (credit-constraint bullets), and
    integrative_activity (the inquiry-based-activity sentence).

    WHY a shared helper: the field-based parser and the flat fallback parser must
    produce identical structures; centralizing the build avoids the two paths
    drifting apart.
    """
    full_text = _els_to_text(els)

    # The first element is the year-heading paragraph itself ("First year
    # (2.5 credits):"), whose text we kept so we could read trailing inline
    # content.  Strip that leading label so it does not pollute the `courses`
    # string — we anchor on the "(N credits):" suffix that always closes the
    # heading and slice everything after the colon.
    full_text = re.sub(
        r"^.*?\(\s*\d+(?:\.\d+)?\s+credits?\s*\)\s*:\s*",
        "",
        full_text,
        count=1,
    )

    # NOTE: we do NOT strip a leading "1. " here any more.  _split_requirements_text
    # handles numbered markers on every piece, so stripping only the first one
    # would leave "2.", "3.", … intact and is no longer necessary.

    section: dict = {
        "credits": credits,
        "heading": heading,
        # WHY list[str] not a single string: each requirement line (First year,
        # Second year) contains multiple distinct requirements (e.g. the CS calc
        # requirement and the CS intro requirement) that the calendar separates
        # with line breaks and/or semicolons.  _split_requirements_text splits
        # those into individual items so the frontend can render them as a list.
        "requirements": _split_requirements_text(full_text),
        "notes": notes,
    }

    if year_key != "upper_years":
        return section

    # ── Upper-years: split into description / groups / criteria / integrative ──
    groups = parse_groups_from_text(full_text)
    criteria = parse_criteria_from_text(full_text)

    integrative_match = _INTEGRATIVE_RE.search(full_text)

    # The lead-in prose ("3.0 credits ... selected from among the following
    # groups:") is whatever precedes the first "Group X:" heading.  It is the
    # natural place to put the section description.
    first_group = _GROUP_HEADING_RE.search(full_text)
    if first_group:
        description = clean_requirement(full_text[: first_group.start()])
        # Once groups exist, the structured representation lives in `groups`,
        # so the flat `requirements` list would just duplicate the whole block.
        # Drop it to avoid redundancy (mirrors the desired JSON shape).
        section.pop("requirements", None)
    else:
        description = None

    if description:
        section["description"] = description
    if groups:
        section["groups"] = groups
    if criteria:
        section["criteria"] = criteria
    if integrative_match:
        # Capture the integrative sentence.  _INTEGRATIVE_RE matches mid-sentence
        # (at the word "integrative"), but the real sentence begins earlier with
        # "The choices in 3 must satisfy the requirement for an ...".  Back up to
        # the previous sentence boundary so we keep the full sentence.
        # WHY clean_requirement: the sentence lists courses (CSC301H1, ...) whose
        # slashes should still normalize.
        tail_start = integrative_match.start()
        # The sentence start is the closest boundary before the match — either a
        # sentence-ending ". " OR an element boundary "\n" (_els_to_text joins
        # paragraphs with newlines, and the integrative sentence is its own <p>,
        # so the newline is usually the real boundary).
        dot = full_text.rfind(". ", 0, tail_start)
        newline = full_text.rfind("\n", 0, tail_start)
        cut = max(
            dot + 2 if dot != -1 else 0,
            newline + 1 if newline != -1 else 0,
        )
        tail = full_text[cut:]
        section["integrative_activity"] = clean_requirement(tail)

    return section


def _parse_completion_field(comp_field: Tag) -> dict | None:
    """
    Parse the completion requirements field div into a structured dict.

    Structure on the page:
      <p>(8.0 credits, ...)</p>                           ← summary
      <p><em>First year</em> (2.5 credits): ...</p>       ← italic year heading
      ... course paragraphs, lists, notes ...
      <p><em>Second year</em> (2.5 credits):</p>
      ...
      <p><em>Later years</em> (3.0 credits):</p>
      ... Group A/B/C lists, constraint bullets, integrative paragraph ...
      <p>Faculty of Applied Science... (engineering paragraph)</p>
      <p>Transfer credits... (transfer paragraph)</p>
      <p>Students cannot combine... (combining paragraph)</p>

    WHY iterate children not find_all: we need strict sequential order to assign
    elements to the correct year bucket; find_all() would lose positional
    context.
    """
    fc = comp_field.find("div", class_="field-content") or comp_field

    comp: dict = {}

    year_els: dict[str, list] = {"first_year": [], "second_year": [], "upper_years": []}
    year_headings: dict[str, str] = {}
    year_credits: dict[str, str | None] = {}
    year_notes: dict[str, list[str]] = {"first_year": [], "second_year": [], "upper_years": []}
    summary_els: list = []

    current_year: str | None = None
    # Sticky flag: once a "Notes:" marker appears within a year, every following
    # element (until the next year heading) is a note.  WHY sticky: the calendar
    # prints a bare "Notes:" label <p> followed by a SEPARATE numbered <ol> of
    # notes.  That <ol> is numbered (not lettered), so _is_notes_element does not
    # recognize it on its own; the flag carries the "we're in notes now" context.
    year_in_notes = False

    children = [c for c in fc.children if isinstance(c, Tag) and c.name not in ("br",)]

    for el in children:
        txt = el.get_text(separator=" ", strip=True)
        if not txt:
            continue

        # ── Italic year heading ("First year (2.5 credits):") ──────────────────
        if is_italic_heading(el):
            heading_str = italic_heading_text(el)
            year_key = classify_year_heading(heading_str)
            if year_key:
                current_year = year_key
                year_in_notes = False  # fresh year → leave notes mode
                year_headings[year_key] = heading_str
                # The "(2.5 credits):" suffix lives in the parent <p>, outside the
                # <em>, so we read the FULL element text to extract the credits.
                full_el_txt = el.get_text(separator=" ", strip=True)
                year_credits[year_key] = parse_credits_from_heading(full_el_txt)
                # Keep the whole element: extract logic downstream reads its text.
                year_els[year_key].append(el)
                continue

        # ── Special standalone closing paragraphs ──────────────────────────────
        # Matched by keyword regardless of current_year so we don't need to know
        # exactly where the year sections end.
        matched_special = False
        for field, pattern in _SPECIAL_PARA_PATTERNS:
            if pattern.search(txt) and field not in comp:
                comp[field] = txt
                matched_special = True
                break
        if matched_special:
            continue

        # ── Accumulate into the current bucket ──────────────────────────────────
        if current_year is None:
            # Before any year heading → the summary line.
            summary_els.append(el)
            continue

        # The standalone ASIP aside duplicates the top-level `asip` field; drop it
        # so it never pollutes the year's `courses` string.
        if _ASIP_ASIDE_RE.search(txt):
            continue

        if year_in_notes or _is_notes_element(el):
            year_in_notes = True
            if _is_bare_notes_label(txt):
                continue  # the "Notes:" label itself carries no content
            year_notes[current_year].extend(_parse_notes(el))
        else:
            year_els[current_year].append(el)

    # ── Build structured output ──────────────────────────────────────────────────
    summary_text = _flatten_text(_els_to_text(summary_els))
    if summary_text:
        comp["summary"] = summary_text

    for year_key in ("first_year", "second_year", "upper_years"):
        els = year_els[year_key]
        if not els:
            continue
        comp[year_key] = _build_year_section(
            year_key,
            els,
            year_headings.get(year_key),
            year_credits.get(year_key),
            year_notes[year_key],
        )

    return comp if comp else None


# ── Flat state-machine fallback (original parser, used when field divs absent) ─

def _parse_requirements_flat(req_el: Tag) -> dict:
    """
    Walk the accordion content element as a state machine and produce the
    structured requirements dict.

    FALLBACK path used when the Drupal views-field divs are absent (e.g. a
    <details>/<summary> layout or an older page format).  It produces the SAME
    output shape as the field-based parsers above so downstream consumers never
    have to care which path ran.

    State machine: iterate the (flattened) children of req_el.  Bold headings
    mark section boundaries (Enrolment Requirements / ASIP / Completion
    Requirements, plus "For students admitted to ..." pathway headings); italic
    headings mark year sub-sections.  Everything between boundaries accumulates
    into the active bucket.
    """

    result: dict = {
        "enrolment_requirements": None,
        "asip": None,
        "completion_requirements": None,
    }

    current_section: str | None = None
    completion_year: str | None = None
    # Sticky notes flag for the completion section — see _parse_completion_field
    # for the rationale (numbered notes list following a bare "Notes:" label).
    completion_in_notes = False

    # Enrolment accumulators (new pathway model).
    enrolment_general_els: list = []
    enrolment_pathways: list[dict] = []   # finished {heading, els:[...]}
    enrolment_cur_heading: str | None = None
    enrolment_cur_els: list = []
    enrolment_notes: list[str] = []

    asip_els: list = []
    completion_summary_els: list = []
    year_els: dict[str, list] = {"first_year": [], "second_year": [], "upper_years": []}
    year_headings: dict[str, str] = {}
    year_credits: dict[str, str | None] = {}
    year_notes: dict[str, list[str]] = {"first_year": [], "second_year": [], "upper_years": []}
    special_els: list = []

    def _flush_enrol_pathway() -> None:
        nonlocal enrolment_cur_heading, enrolment_cur_els
        if enrolment_cur_heading is not None:
            enrolment_pathways.append({
                "heading": enrolment_cur_heading,
                "els": enrolment_cur_els,
            })
        enrolment_cur_heading = None
        enrolment_cur_els = []

    def flatten_children(el: Tag):
        """
        Yield meaningful child elements.  Plain wrapper <div>s with no own text
        are transparently descended into — the calendar wraps blocks in
        anonymous divs that add no semantic meaning.
        """
        for child in el.children:
            if isinstance(child, NavigableString):
                if child.strip():
                    yield child
            elif isinstance(child, Tag):
                own = "".join(
                    str(c) for c in child.children if isinstance(c, NavigableString)
                ).strip()
                if child.name == "div" and not own:
                    yield from flatten_children(child)
                else:
                    yield child

    for el in flatten_children(req_el):
        txt = element_text(el)
        if not txt:
            continue

        if is_bold(el):
            heading = bold_text(el).strip()

            if re.search(r"enrolment\s+requirements?", heading, re.IGNORECASE):
                current_section = "enrolment"
                result["enrolment_requirements"] = {}
                continue

            if re.search(r"arts\s*[&and]+\s*science\s+internship|ASIP", heading, re.IGNORECASE):
                _flush_enrol_pathway()
                current_section = "asip"
                continue

            if re.search(r"completion\s+requirements?", heading, re.IGNORECASE):
                _flush_enrol_pathway()
                current_section = "completion"
                completion_year = None
                result["completion_requirements"] = {}
                continue

            if current_section == "enrolment":
                if re.search(r"for students admitted to", heading, re.IGNORECASE):
                    # A new pathway heading begins.
                    _flush_enrol_pathway()
                    enrolment_cur_heading = heading
                    continue

            # Any other bold heading ends the current named section.
            current_section = None
            continue

        if current_section == "completion" and is_italic_heading(el):
            heading_str = italic_heading_text(el)
            year_key = classify_year_heading(heading_str)
            if year_key:
                completion_year = year_key
                completion_in_notes = False  # fresh year → leave notes mode
                year_headings[year_key] = heading_str
                full_el_txt = el.get_text(separator=" ", strip=True)
                year_credits[year_key] = parse_credits_from_heading(full_el_txt)
                year_els[year_key].append(el)
                continue

        if current_section == "enrolment":
            if _is_notes_element(el):
                enrolment_notes.extend(_parse_notes(el))
            elif enrolment_cur_heading is None:
                enrolment_general_els.append(el)
            else:
                enrolment_cur_els.append(el)
        elif current_section == "asip":
            asip_els.append(el)
        elif current_section == "completion":
            if completion_year is None:
                completion_summary_els.append(el)
            elif _ASIP_ASIDE_RE.search(txt):
                # Standalone ASIP aside duplicates the top-level `asip` field.
                continue
            elif completion_in_notes or _is_notes_element(el):
                completion_in_notes = True
                if not _is_bare_notes_label(txt):
                    year_notes[completion_year].extend(_parse_notes(el))
            else:
                year_els[completion_year].append(el)
        else:
            special_els.append(el)

    _flush_enrol_pathway()

    # ── Build enrolment_requirements ─────────────────────────────────────────────
    if result["enrolment_requirements"] is not None:
        enr: dict = {}
        general_text = _flatten_text(_els_to_text(enrolment_general_els))
        if general_text:
            enr["general"] = general_text
        built_pathways: list[dict] = []
        for pw in enrolment_pathways:
            description, requirements = _split_description_and_courses(pw["els"])
            built_pathways.append({
                "heading": pw["heading"],
                "description": description,
                # WHY "requirements" not "courses": matches the field-based parser
                # output and the target JSON schema.  Each item is a distinct
                # requirement, not a flat course code.
                "requirements": requirements,
            })
        if built_pathways:
            enr["pathways"] = built_pathways
        if enrolment_notes:
            enr["notes"] = enrolment_notes
        result["enrolment_requirements"] = enr if enr else None

    if asip_els:
        result["asip"] = _flatten_text(_els_to_text(asip_els))

    # ── Build completion_requirements ────────────────────────────────────────────
    if result["completion_requirements"] is not None:
        comp: dict = {}
        summary_text = _flatten_text(_els_to_text(completion_summary_els))
        if summary_text:
            comp["summary"] = summary_text
        for year_key in ("first_year", "second_year", "upper_years"):
            els = year_els[year_key]
            if not els:
                continue
            comp[year_key] = _build_year_section(
                year_key,
                els,
                year_headings.get(year_key),
                year_credits.get(year_key),
                year_notes[year_key],
            )
        _attach_special_paragraphs(comp, special_els)
        result["completion_requirements"] = comp if comp else None

    return result


# ── Helpers called by both parsers ─────────────────────────────────────────────



def _flatten_text(text: str) -> str:
    """Replace newlines with spaces so stored JSON strings are single-line."""
    return re.sub(r"\s+", " ", text.replace("\n", " ")).strip()


def _els_to_text(elements: list) -> str:
    """
    Concatenate the text of a list of elements into a single string.
    Multiple consecutive whitespace/newlines are collapsed.
    WHY newline separator: callers that split requirements (e.g. _split_requirements_text)
    rely on \\n as a paragraph boundary. For fields stored directly in JSON use
    _flatten_text() on the result to collapse newlines to spaces.
    """
    parts = []
    for el in elements:
        # Each <li> of a list is its own requirement, so it gets its own line.
        # Joining them with spaces ran the Economics Minor's ECO and MAT items
        # together ("...ECO105Y1 MAT133Y1 OR ...") into one requirement.
        items = el.find_all("li", recursive=False) if isinstance(el, Tag) and el.name in ("ol", "ul") else []
        texts = [element_text(li) for li in items] if items else [element_text(el)]
        parts.extend(t for t in texts if t)
    raw = "\n".join(parts)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _is_notes_element(el) -> bool:
    """
    Heuristic: an element is a notes block if its text starts with 'Note' or
    'Notes:' (case-insensitive), or if it is an <ol>/<ul> that follows a
    notes paragraph.  WHY heuristic: the calendar does not mark notes
    structurally; we infer from content.
    """
    if not isinstance(el, Tag):
        return False
    txt = el.get_text(separator=" ", strip=True)
    if re.match(r"notes?\s*:", txt, re.IGNORECASE):
        return True
    # A lettered ordered list (a. b. c.) often signals notes
    if el.name in ("ol", "ul"):
        # Only treat as notes if first item starts with a letter followed by '.'
        first_li = el.find("li")
        if first_li:
            li_txt = first_li.get_text(strip=True)
            if re.match(r"^[a-zA-Z]\.", li_txt):
                return True
    return False


def _parse_notes(el) -> list[str]:
    """
    Extract individual note strings from a notes element.
    If it is a list (<ol>/<ul>), return one string per <li>.
    Otherwise return the whole text as a single-item list.
    """
    if isinstance(el, Tag) and el.name in ("ol", "ul"):
        notes = []
        for li in el.find_all("li"):
            t = _strip_zero_width(li.get_text(separator=" ", strip=True))
            if t:
                notes.append(t)
        return notes
    txt = element_text(el)
    return [txt] if txt else []


# Keywords that identify the special standalone paragraphs we want to capture
# separately inside completion_requirements.
_SPECIAL_PARA_PATTERNS = [
    ("engineering_courses", re.compile(
        r"faculty of applied science and engineering|faculty of engineering",
        re.IGNORECASE,
    )),
    ("transfer_credits", re.compile(
        r"transfer credits?",
        re.IGNORECASE,
    )),
    ("combining", re.compile(
        r"cannot combine|students cannot combine|may not be combined",
        re.IGNORECASE,
    )),
]


def _attach_special_paragraphs(comp: dict, elements: list) -> None:
    """
    Scan elements for paragraphs matching the special keyword patterns and
    attach them to the comp dict under the appropriate key.
    WHY: these paragraphs appear after the year sections and have no bold
    header — the only way to identify them is their content.
    """
    for el in elements:
        if not isinstance(el, Tag):
            continue
        txt = el.get_text(separator=" ", strip=True)
        for field, pattern in _SPECIAL_PARA_PATTERNS:
            if pattern.search(txt) and field not in comp:
                comp[field] = txt
                break  # one element → one field


# ── Accordion parsing ──────────────────────────────────────────────────────────

def try_details_strategy(soup) -> list:
    """
    Strategy A — HTML5 <details>/<summary> accordion.

    Drupal 10+ uses native <details> for collapsible content.  The <summary>
    holds the program title; the rest of <details> holds the requirements.
    requests receives the full <details> block regardless of open/closed state.
    """
    import copy
    results = []
    seen = set()
    for details in soup.find_all("details"):
        summary = details.find("summary")
        if not summary:
            continue
        text = summary.get_text(separator=" ", strip=True)
        m = TITLE_RE.match(text)
        if not m:
            continue
        code = m.group(2).upper()
        if code in seen:
            continue
        seen.add(code)
        name = m.group(1).strip()
        # Clone details, remove the summary so raw text is just requirements
        req_el = copy.copy(details)
        s = req_el.find("summary")
        if s:
            s.decompose()
        results.append((code, name, req_el))
    return results


def try_drupal_views_row_strategy(soup) -> list:
    """
    Strategy B — Drupal views-row accordion pattern (current A&S calendar layout).

    The UofT A&S calendar renders programs as stacked div.views-row blocks.
    Each outer views-row contains:
      <h3 class="js-views-accordion-group-header">TITLE</h3>
      <div class="views-row">              ← inner content row
        <div class="views-field views-field-title">...</div>
        <div class="views-field views-field-field-enrolment-requirements">...</div>
        <div class="views-field views-field-field-completion-requirements">...</div>
        <span class="views-field views-field-field-section-link">...</span>
      </div>

    WHY this strategy supersedes the old Bootstrap panel strategy: the current
    site uses Drupal's Views module (not Bootstrap panels).  The accordion h3
    header is identified by the "js-views-accordion-group-header" class; the
    content lives in the sibling inner views-row, NOT in a next-sibling of the
    outer views-row.

    The key insight that fixes the old bug: the outer views-row is the CONTAINER
    for both the h3 header and the inner content div.  The next SIBLING of the
    outer views-row is the NEXT PROGRAM, not this program's content.  We must
    find the content div INSIDE (as a child of) the outer views-row.
    """
    results = []
    seen = set()

    for outer_row in soup.find_all("div", class_="views-row"):
        # The accordion header h3 identifies this as a program row
        h3 = outer_row.find("h3", class_="js-views-accordion-group-header")
        if not h3:
            continue
        text = h3.get_text(separator=" ", strip=True)
        m = TITLE_RE.match(text)
        if not m:
            continue
        code = m.group(2).upper()
        if code in seen:
            continue
        seen.add(code)
        name = m.group(1).strip()

        # The inner views-row is the direct child div that holds the field divs.
        # We use find() not find_next_sibling() because the content is NESTED
        # inside the outer row, not adjacent to it.
        inner_row = outer_row.find("div", class_="views-row")
        if inner_row:
            results.append((code, name, inner_row))
        else:
            # Fallback: outer row itself if no inner row found
            results.append((code, name, outer_row))

    return results


def try_bootstrap_accordion_strategy(soup) -> list:
    """
    Strategy C — Bootstrap 3/4 accordion pattern.

    Structure:
      <div class="panel ...">
        <div class="panel-heading"> ... title with "Name - CODE" ... </div>
        <div class="panel-body"> ... requirements ... </div>
      </div>
    """
    results = []
    seen = set()
    panels = soup.find_all("div", class_=re.compile(r"\bpanel\b", re.I))
    for panel in panels:
        heading = panel.find(class_=re.compile(r"panel-heading|panel-title", re.I))
        body = panel.find(class_=re.compile(r"panel-body|panel-collapse", re.I))
        if not heading or not body:
            continue
        text = heading.get_text(separator=" ", strip=True)
        m = TITLE_RE.match(text)
        if not m:
            continue
        code = m.group(2).upper()
        if code in seen:
            continue
        seen.add(code)
        results.append((code, m.group(1).strip(), body))
    return results


def try_title_scan_strategy(soup) -> list:
    """
    Strategy D — layout-agnostic title scan.

    Scan every element for text matching "Name - CODE".  When found, treat
    that element's parent as the program container and look for the next
    sibling that isn't another title (the requirements block).

    WHY parent not the element itself: the clickable title is usually a child
    span/link inside a wrapper div/tr; the requirements are a sibling of that
    wrapper, not of the span.

    This is the last-resort fallback if all structural strategies fail.
    """
    results = []
    seen = set()

    # Tags that commonly serve as section wrappers
    for tag in soup.find_all(["h2", "h3", "h4", "summary", "span", "div", "td", "li"]):
        # Skip huge containers — we want leaf-ish nodes that hold just the title
        own_text = tag.get_text(separator=" ", strip=True)
        m = TITLE_RE.match(own_text)
        if not m:
            continue
        code = m.group(2).upper()
        if code in seen:
            continue

        # Make sure the element isn't too large (i.e. it IS the title, not a
        # whole section that happens to start with the title text)
        if len(own_text) > 300:
            continue

        seen.add(code)
        name = m.group(1).strip()

        # Walk up one level to get the row/container, then grab the next
        # sibling as the requirements block.
        parent = tag.parent
        req_el = parent.find_next_sibling() if parent else None

        # If the sibling itself starts with a title, there are no inline
        # requirements — fall back to the parent itself.
        if req_el is None or TITLE_RE.match(req_el.get_text(separator=" ", strip=True)[:200]):
            req_el = parent or tag

        results.append((code, name, req_el))

    return results


def parse_programs_from_soup(soup) -> list:
    """
    Try each parsing strategy in order and return results from the first
    one that finds anything.  Print diagnostic info at each step so it's
    clear which strategy succeeded (or all failed).
    """
    title = soup.find("title")
    print(f"  Page title: {title.get_text(strip=True) if title else '(none)'}")

    for label, strategy in [
        ("A: <details>/<summary>", try_details_strategy),
        ("B: Drupal views-row", try_drupal_views_row_strategy),
        ("C: Bootstrap accordion", try_bootstrap_accordion_strategy),
        ("D: title scan", try_title_scan_strategy),
    ]:
        results = strategy(soup)
        if results:
            print(f"  Strategy {label}: {len(results)} programs found OK")
            return results
        else:
            print(f"  Strategy {label}: 0 found, trying next...")

    # Nothing worked — print a structure dump so we can diagnose
    print("\n  ── No programs found. Page structure diagnosis ──")
    print(f"  Total tags: {len(soup.find_all(True))}")
    for tag in ["details", "summary", "article", "table", "tr", "li"]:
        count = len(soup.find_all(tag))
        if count:
            print(f"  <{tag}> count: {count}")
    # Show first 2000 chars of raw HTML for manual inspection
    print("\n  ── First 2000 chars of HTML ──")
    print(soup.prettify()[:2000])
    print("  ────────────────────────────────")
    return []


# ── Pagination ─────────────────────────────────────────────────────────────────

def get_extra_page_urls(soup) -> list:
    """Find Drupal ?page=N pagination links on the first page."""
    page_nums = set()
    for a in soup.find_all("a", href=True):
        m = re.search(r"[?&]page=(\d+)", a["href"])
        if m:
            page_nums.add(int(m.group(1)))
    urls = []
    for n in sorted(page_nums):
        urls.append(SEARCH_URL + f"&page={n}")
    return urls


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    print(f"Fetching: {SEARCH_URL}\n")
    first_soup = fetch_html(SEARCH_URL)
    if first_soup is None:
        print("ERROR: could not fetch the search page.")
        return

    all_entries = []  # list of (code, name, req_element)
    seen_codes = set()

    def add_entries(entries):
        for code, name, req_el in entries:
            if code not in seen_codes:
                seen_codes.add(code)
                all_entries.append((code, name, req_el))

    print("Page 1:")
    add_entries(parse_programs_from_soup(first_soup))

    for page_url in get_extra_page_urls(first_soup):
        print(f"\nPagination: {page_url}")
        time.sleep(PAGE_DELAY)
        page_soup = fetch_html(page_url)
        if page_soup:
            add_entries(parse_programs_from_soup(page_soup))

    if not all_entries:
        print(
            "\nNo programs found by any strategy.\n"
            "Check the HTML dump above.  The page may require cookies or a\n"
            "session — try opening the URL in a browser and viewing source."
        )
        return

    print(f"\nBuilding {len(all_entries)} program records...\n")
    all_programs = []
    for i, (code, name, req_el) in enumerate(all_entries, 1):
        # ── Rich structured parse ────────────────────────────────────────────
        # parse_requirements() is the state-machine parser that walks the
        # accordion HTML and produces enrolment_requirements, asip, and
        # completion_requirements sub-objects.
        structured = parse_requirements(req_el)

        program = {
            "program_code": code,
            "name": name,
            "type": infer_type(name, code),
            # Structured sections — all optional (None if absent)
            "enrolment_requirements": structured["enrolment_requirements"],
            "asip": structured["asip"],
            "completion_requirements": structured["completion_requirements"],
        }
        all_programs.append(program)
        # Show a compact progress line; count structured sections found so we
        # can quickly spot programs where the parser found nothing.
        has_enrol = "E" if structured["enrolment_requirements"] else "."
        has_asip  = "A" if structured["asip"] else "."
        has_comp  = "C" if structured["completion_requirements"] else "."
        print(
            f"  [{i:>3}/{len(all_entries)}] {code:<12} [{has_enrol}{has_asip}{has_comp}] "
            f"{name}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_programs, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Saved {len(all_programs)} programs -> {OUTPUT_PATH}")


def _run_validation() -> None:
    """
    Standalone smoke-test for _split_requirements_text.
    Run with:  python scripts/scrape_programs.py --validate

    WHY not a pytest test: this exercises the exact string shapes that appear
    in the live calendar HTML, including the invisible zero-width characters
    (U+200B) that the calendar inserts around slashes.  Having the examples
    inline here makes it easy to re-run when the parser changes.
    """
    print("=== _split_requirements_text validation ===\n")

    # Test 1: First-year CS Major requirements — two requirements separated by
    # ";" within a single paragraph, with a leading "1." numbered marker and
    # zero-width spaces (U+200B) around the slashes.
    t1 = (
        "1. ( CSC108H1 , CSC148H1 , CSC165H1 /​ CSC240H1 )"
        "/ ( CSC110Y1 , CSC111H1 )"
        "; ( MAT148H1 /​ MAT158H1 /​ MAT130H1 /​ MAT135H1"
        " , MAT149H1 /​ MAT159H1 /​ MAT136H1 )/ MAT137Y1 /​ MAT157Y1"
    )
    r1 = _split_requirements_text(t1)
    print(f"Test 1 input:\n  {t1!r}\n")
    print(f"Test 1 output ({len(r1)} items — expected 2):")
    for i, item in enumerate(r1, 1):
        print(f"  [{i}] {item}")
    print()

    # Test 2: Two separate paragraphs (newline separator), first paragraph has
    # two sub-requirements separated by ";".  Zero-width spaces present.
    t2 = (
        "ECO204Y1 /​ ECO206Y1"
        " ; ECO220Y1 /​ ECO227Y1"
        " /​ ( STA220H1 , STA255H1 )"
        "/ ( STA237H1 , STA238H1 )"
        "/ ( STA257H1 , STA261H1 )"
        "\nRSM219H1 , RSM220H1 , RSM221H1 , RSM222H1"
        " , RSM230H1 , RSM250H1 , RSM260H1 , RSM270H1"
    )
    r2 = _split_requirements_text(t2)
    print(f"Test 2 input:\n  {t2!r}\n")
    print(f"Test 2 output ({len(r2)} items — expected 3):")
    for i, item in enumerate(r2, 1):
        print(f"  [{i}] {item}")
    print()


import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--validate":
        _run_validation()
    else:
        main()
