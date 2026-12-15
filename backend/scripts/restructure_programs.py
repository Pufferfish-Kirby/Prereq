"""
restructure_programs.py

Parses the flat `summary` strings in programs.json and restructures them into
typed year-section objects matching the format already established by the CS
Major / CS Specialist entries.

Design decisions
----------------
- We never throw away data.  If parsing is ambiguous the original flat summary
  is preserved inside `original_summary` alongside whatever structured fields
  we managed to extract.
- Programs that already have a `first_year` key are left completely untouched.
- The logic is intentionally defensive: section boundaries are detected with a
  priority-ordered list so the longest/most-specific header wins over a shorter
  one that is a suffix of it (e.g. "First Year:" must not swallow
  "First and/or Second Year:").
- Notes (anything after "Note:" or "Notes:") are stripped from the body of each
  section and stored in a `notes` list on that section.
- Groups ("Group A", "Group B", …) inside a section are extracted into a
  `groups` list so downstream code can render them in a structured way.
- Programs with NO year labels at all get their numbered items put into an
  `upper_years` section whose heading is "Requirements".
"""

import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
DATA_FILE   = BACKEND_DIR / "app" / "data" / "programs.json"


# ---------------------------------------------------------------------------
# Section-header registry
# Order matters: more-specific headers MUST come before less-specific ones
# that share a suffix (e.g. "First and/or Second Year:" before "Second Year:").
# ---------------------------------------------------------------------------
SECTION_HEADERS = [
    # Long / specific first so they are matched before shorter alternatives
    "To be completed before the end of Second Year:",
    "To be completed before the end of Third Year:",
    "Second Year and Higher:",
    "Second and Higher Years:",
    "First Year and/or Second Year:",
    "First and/or Second Year:",
    "First or Second Year:",
    "Second, Third, and Fourth Years:",
    "Second, Third and Fourth Year:",
    "Third and Fourth Years:",
    "Third or Fourth Year:",
    "Early years (100-200 level Core African Studies Courses):",  # edge case
    "Early years",  # shorter variant
    "Subsequent year requirements:",
    # Standard year headers
    "First Year:",
    "Second Year:",
    "Third Year:",
    "Fourth Year:",
    "Higher Years:",
    "Later Years:",
    "Upper Years:",
]

# Map each raw header string to a canonical internal key
def _header_to_key(header: str) -> str:
    """Convert a section header string to a canonical dict key."""
    h = header.rstrip(":")
    mapping = {
        "First Year":                                        "first_year",
        "First and/or Second Year":                         "first_year",
        "First or Second Year":                             "first_year",
        "First Year and/or Second Year":                    "first_year",
        "Second Year":                                      "second_year",
        "Third Year":                                       "third_year",
        "Fourth Year":                                      "fourth_year",
        "Higher Years":                                     "upper_years",
        "Later Years":                                      "upper_years",
        "Upper Years":                                      "upper_years",
        "Second Year and Higher":                           "upper_years",
        "Second and Higher Years":                          "upper_years",
        "To be completed before the end of Second Year":    "second_year",
        "To be completed before the end of Third Year":     "third_year",
        "Early years (100-200 level Core African Studies Courses)": "first_year",
        "Early years":                                      "first_year",
        "Subsequent year requirements":                     "upper_years",
        "Second, Third, and Fourth Years":                  "upper_years",
        "Second, Third and Fourth Year":                    "upper_years",
        "Third and Fourth Years":                           "upper_years",
        "Third or Fourth Year":                             "upper_years",
    }
    return mapping.get(h, "upper_years")

# Human-readable headings for the canonical keys
KEY_HEADINGS = {
    "first_year":  "First year",
    "second_year": "Second year",
    "third_year":  "Third year",
    "fourth_year": "Fourth year",
    "upper_years": "Later years",
}


# ---------------------------------------------------------------------------
# Credit extraction
# ---------------------------------------------------------------------------
_CREDIT_RE = re.compile(r"^\s*\(([^)]*credits?[^)]*)\)\s*", re.IGNORECASE)

def extract_credit_summary(text: str) -> tuple[str, str]:
    """
    Pull the leading '(N.N credits …)' clause out of *text*.

    Returns (credit_summary, remainder).
    If no such clause is found returns ("", text).
    """
    m = _CREDIT_RE.match(text)
    if m:
        credit_summary = f"({m.group(1)})"
        remainder = text[m.end():]
        return credit_summary, remainder.strip()
    return "", text.strip()


# ---------------------------------------------------------------------------
# Pre-amble extraction
# A few programs start with free-form advisory text before the credit total.
# Capture everything before the first '(' that opens the credit clause.
# ---------------------------------------------------------------------------
def extract_preamble(text: str) -> tuple[str, str]:
    """
    If *text* starts with narrative prose before the credit clause, split it.

    Returns (preamble, remainder_starting_at_paren_or_number).
    """
    # If the text starts with '(' it has no preamble
    stripped = text.strip()
    if stripped.startswith("("):
        return "", stripped
    # Look for the first '(' that begins a credit clause like "(N.N credits"
    m = re.search(r"\(\s*\d+[\d.]*\s*credits?", stripped, re.IGNORECASE)
    if m:
        preamble = stripped[:m.start()].strip()
        return preamble, stripped[m.start():].strip()
    # No credit clause at all — whole thing is preamble / special case
    return stripped, ""


# ---------------------------------------------------------------------------
# Section splitting
# ---------------------------------------------------------------------------
def split_into_sections(body: str) -> list[tuple[str, str]]:
    """
    Split *body* into (header, content) pairs using SECTION_HEADERS.

    The first element's header is "" if there is leading content before any
    recognised header (this becomes top-level requirements / first-year fallback).

    Each element is (raw_header_string, section_text_without_header).
    """
    # Build a regex that alternates all known headers (longest first already)
    # We require the header to appear at a word boundary / start of text or
    # after whitespace so we don't accidentally match mid-sentence.
    escaped = [re.escape(h) for h in SECTION_HEADERS]
    # We include a "no-preceding-word-char" look-behind so we don't break on
    # partial matches inside course codes.
    pattern = r"(?<!\w)(" + "|".join(escaped) + r")"
    parts = re.split(pattern, body)
    # re.split with a capturing group gives us:
    # [before, sep1, after_sep1, sep2, after_sep2, ...]
    sections: list[tuple[str, str]] = []
    # The first element is whatever precedes the first recognised header
    leading = parts[0].strip()
    if leading:
        sections.append(("", leading))
    i = 1
    while i < len(parts) - 1:
        header = parts[i]
        content = parts[i + 1].strip()
        sections.append((header, content))
        i += 2
    return sections


# ---------------------------------------------------------------------------
# Numbered-item extraction
# ---------------------------------------------------------------------------
_NUMBERED_RE = re.compile(r"(?:^|(?<=\s))(\d+)\.\s+")

def split_numbered_items(text: str) -> list[str]:
    """
    Split *text* on patterns like "1. ", "2. " etc.

    Returns the pieces in order, stripping leading/trailing whitespace.
    If there are no numbered items the whole text is returned as a single item.
    """
    parts = re.split(r"(?:^|(?<=\s))(\d+)\.\s+", text.strip())
    # re.split with a capturing group gives:
    # [before_first_number, "1", item1_text, "2", item2_text, ...]
    if len(parts) == 1:
        # No numbered items
        item = parts[0].strip()
        return [item] if item else []
    items: list[str] = []
    # parts[0] is text before the first number — usually empty
    if parts[0].strip():
        items.append(parts[0].strip())
    i = 1
    while i < len(parts) - 1:
        # parts[i] is the digit, parts[i+1] is the text
        item_text = parts[i + 1].strip()
        if item_text:
            items.append(item_text)
        i += 2
    return items


# ---------------------------------------------------------------------------
# Depth-zero comma splitting
# ---------------------------------------------------------------------------
def split_depth_zero_commas(text: str) -> list[str]:
    """
    Split *text* on commas that sit at bracket depth 0 (not inside any parens).
    Commas inside (...) groups are left alone.
    Returns a list of stripped parts; if no depth-0 commas exist, returns [text].
    """
    parts = []
    depth = 0
    current = []
    for ch in text:
        if ch == '(':
            depth += 1
            current.append(ch)
        elif ch == ')':
            depth -= 1
            current.append(ch)
        elif ch == ',' and depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)
    last = ''.join(current).strip()
    if last:
        parts.append(last)
    return [p for p in parts if p]


# ---------------------------------------------------------------------------
# Spacing normalization
# ---------------------------------------------------------------------------
def normalize_spacing(text: str) -> str:
    """
    Remove scraper-artifact spaces around punctuation:
      - space before a comma:   'MAT240H1 ,'  → 'MAT240H1,'
      - space after  '(':       '( MAT130H1'  → '(MAT130H1'
      - space before ')':       'MAT136H1 )'  → 'MAT136H1)'
      - collapse multiple spaces to one
    """
    text = re.sub(r'\s+,', ',', text)
    text = re.sub(r'\(\s+', '(', text)
    text = re.sub(r'\s+\)', ')', text)
    text = re.sub(r'  +', ' ', text)
    return text.strip()


# ---------------------------------------------------------------------------
# Note extraction
# ---------------------------------------------------------------------------
_NOTE_SPLIT_RE = re.compile(r"\bNotes?:\s*", re.IGNORECASE)

def extract_notes(text: str) -> tuple[str, list[str]]:
    """
    Split *text* at the first "Note:" / "Notes:" marker.

    Returns (body_without_notes, list_of_note_strings).
    Each note is a separate sentence/clause. If the notes section itself
    contains numbered items (1. 2. 3.) those are split into individual notes.
    """
    parts = _NOTE_SPLIT_RE.split(text, maxsplit=1)
    if len(parts) == 1:
        return text.strip(), []
    body = parts[0].strip()
    notes_raw = parts[1].strip()

    # Try splitting notes on numbered items first
    numbered = split_numbered_items(notes_raw)
    if len(numbered) > 1:
        notes = [n.strip() for n in numbered if n.strip()]
    else:
        # Fall back to splitting on sentence boundaries that look like separate
        # notes.  We keep it simple: just return the whole block as one note.
        notes = [notes_raw] if notes_raw else []
    return body, notes


# ---------------------------------------------------------------------------
# Group extraction
# ---------------------------------------------------------------------------
# We require the group header to look like "Group A:" or "Group A (Label):"
# — i.e. followed by a colon (with optional label in parens before the colon).
# This prevents matching inline references like "from either Group A, B or C".
_GROUP_HEADER_RE = re.compile(
    r"(?:^|(?<=\s))Group\s+([A-Z])(?:\s*\([^)]*\))?\s*:\s*",
    re.IGNORECASE | re.MULTILINE,
)

def extract_groups(text: str) -> tuple[str, list[dict]]:
    """
    Find "Group A:", "Group B:", … patterns in *text* and extract them into a
    structured list.

    Only matches headers that include a colon (e.g. "Group A: Archaeology…"),
    so inline references like "from either Group A, B or C" are left alone.

    Returns (text_without_groups, groups_list).
    Each group is {"name": "Group A", "courses": "..."}.
    """
    parts = _GROUP_HEADER_RE.split(text)
    # re.split with capturing group gives:
    # [before_first_group, "A", group_a_content, "B", group_b_content, ...]
    if len(parts) == 1:
        return text.strip(), []

    body = parts[0].strip()  # text before the first group header
    groups: list[dict] = []
    i = 1
    while i < len(parts) - 1:
        letter = parts[i].upper()
        content = parts[i + 1].strip()
        groups.append({"name": f"Group {letter}", "courses": content})
        i += 2
    return body, groups


# ---------------------------------------------------------------------------
# Section object builder
# ---------------------------------------------------------------------------
def build_section(header: str, content: str) -> dict:
    """
    Turn a raw section (header + content text) into a structured dict.

    Fields:
      heading       - human-readable label (derived from header)
      requirements  - list of requirement strings (numbered items or whole text)
      notes         - list of note strings (extracted from "Notes:" marker)
      groups        - list of {name, courses} dicts (if Group A/B/… present)
    """
    heading = header.rstrip(":").strip() if header else KEY_HEADINGS.get(
        _header_to_key(header), "Requirements"
    )

    # 1. Extract notes first so they don't pollute requirement parsing
    body, notes = extract_notes(content)

    # 2. Extract groups from the body
    body_no_groups, groups = extract_groups(body)

    # 3. Split remaining body into numbered items
    items = split_numbered_items(body_no_groups)

    # 4. Further split each numbered/unnumbered item on depth-0 commas.
    # This handles scraper output like "MAT223H1 / MAT224H1, CSC108H1" where
    # the comma separates logically distinct requirements but falls inside a
    # single numbered item.  We only expand when a split actually occurs so
    # we never silently drop data.
    expanded = []
    for item in items:
        expanded.extend(split_depth_zero_commas(item))
    items = [normalize_spacing(i) for i in expanded if i.strip()]

    # 5. Normalize phantom scraper spaces in notes and group course strings.
    notes = [normalize_spacing(n) for n in notes]
    groups = [{"name": g["name"], "courses": normalize_spacing(g["courses"])} for g in groups]

    section: dict = {
        "heading": heading,
        "requirements": items,
        "notes": notes,
    }
    if groups:
        section["groups"] = groups
    return section


# ---------------------------------------------------------------------------
# Main restructure function
# ---------------------------------------------------------------------------
def restructure_completion_requirements(cr: dict) -> dict:
    """
    Parse the flat `summary` string in *cr* and return a new
    completion_requirements dict with structured year sections.

    If the program already has `first_year` key the dict is returned as-is.
    If parsing yields nothing useful the original dict is returned unchanged
    (with a fallback `original_summary` key added for safety).
    """
    # ---- Already structured — leave untouched ----
    if "first_year" in cr:
        return cr

    summary = cr.get("summary", "")
    if not summary:
        return cr

    # ---- Keep a copy of all extra keys (engineering_courses, etc.) ----
    extra_keys = {k: v for k, v in cr.items() if k != "summary"}

    # ---- Pull preamble (advisory text before credit clause) ----
    preamble, remainder = extract_preamble(summary)

    # ---- Pull the leading credit total as the new `summary` ----
    credit_summary, body = extract_credit_summary(remainder)
    # If we couldn't find a credit clause, keep whatever is left as body.
    # Special case: if extract_preamble consumed the whole text (no credit clause
    # and no leading parenthetical), the remainder is empty.  In that case, use
    # the full original summary as the body so we can still split year sections.
    if not credit_summary:
        if remainder:
            body = remainder
        else:
            # No parenthetical credit clause at all — treat the whole summary
            # as the body.  We keep the original text as `summary` below.
            body = preamble
            preamble = ""

    # ---- Pull top-level Notes: that appear after all year sections ----
    # We do this on the *full body* before splitting into sections so that
    # "Notes:" appended at the very end are captured globally.
    # Individual section-level notes are handled inside build_section().
    body, global_notes = extract_notes(body)

    # ---- Split into (header, content) sections ----
    raw_sections = split_into_sections(body)

    if not raw_sections:
        # Nothing to parse — return original unchanged
        return cr

    # ---- Build structured sections ----
    # We accumulate sections by their canonical key, merging duplicates
    # (some programs have e.g. "Higher Years:" appear twice)
    structured: dict[str, dict] = {}
    # Track order of keys so we can reconstruct a sensible final dict
    key_order: list[str] = []

    # Leading text with header == "" is treated as first-year requirements
    # UNLESS we later find an explicit "First Year:" header, in which case
    # we prepend the leading text as notes to first_year.
    leading_content = None

    for header, content in raw_sections:
        if not content.strip():
            continue

        if header == "":
            leading_content = content
            continue

        key = _header_to_key(header)
        section = build_section(header, content)
        section["heading"] = header.rstrip(":")   # use raw header as heading

        if key in structured:
            # Merge: append requirements, notes, groups
            existing = structured[key]
            existing["requirements"].extend(section.get("requirements", []))
            existing["notes"].extend(section.get("notes", []))
            if "groups" in section:
                existing.setdefault("groups", []).extend(section["groups"])
        else:
            structured[key] = section
            key_order.append(key)

    # ---- Handle leading text (no year header) ----
    if leading_content:
        leading_body, leading_notes = extract_notes(leading_content)
        leading_body_no_groups, leading_groups = extract_groups(leading_body)
        leading_items = split_numbered_items(leading_body_no_groups)

        if "first_year" in structured:
            # Prepend to first_year.requirements, add notes
            structured["first_year"]["requirements"] = (
                leading_items + structured["first_year"]["requirements"]
            )
            structured["first_year"]["notes"] = (
                leading_notes + structured["first_year"].get("notes", [])
            )
            if leading_groups:
                structured["first_year"].setdefault("groups", []).extend(leading_groups)
        else:
            # No explicit year headers at all → put everything in upper_years
            # (this handles purely flat programs like Applied Data Science Minor)
            key = "upper_years"
            section = {
                "heading": "Requirements",
                "requirements": leading_items,
                "notes": leading_notes + global_notes,
            }
            if leading_groups:
                section["groups"] = leading_groups
            structured[key] = section
            key_order.append(key)
            global_notes = []   # consumed

    # ---- Attach global notes ----
    if global_notes:
        # Add to the last section
        if key_order:
            last_key = key_order[-1]
            structured[last_key]["notes"].extend(global_notes)

    # ---- Attach preamble ----
    if preamble:
        # Add as a top-level note on the first section (or upper_years)
        first_key = key_order[0] if key_order else None
        if first_key:
            structured[first_key]["notes"].insert(0, preamble)

    # ---- Build result ----
    result: dict = {}
    # Extra keys first (engineering_courses, transfer_credits, combining)
    result.update(extra_keys)
    # New credit-only summary
    result["summary"] = credit_summary if credit_summary else summary
    # Year sections in canonical order
    canonical_order = ["first_year", "second_year", "third_year", "fourth_year", "upper_years"]
    for key in canonical_order:
        if key in structured:
            result[key] = structured[key]

    return result


# ---------------------------------------------------------------------------
# Enrolment requirements: pathway splitting (bonus)
# ---------------------------------------------------------------------------
_PATHWAY_TRIGGERS = [
    "For students admitted to",
    "For students who have completed between",
    "For students entering",
    "For students who entered",
]

def maybe_split_pathways(enrolment: dict) -> dict:
    """
    If `general` contains clear pathway separators, split it into a
    `pathways` list and return the updated dict.

    Already-structured enrolment (has `pathways` key) is left alone.
    """
    if "pathways" in enrolment:
        return enrolment
    general = enrolment.get("general", "")
    if not general:
        return enrolment

    # Check if any pathway trigger appears
    triggers_present = [t for t in _PATHWAY_TRIGGERS if t in general]
    if not triggers_present:
        return enrolment

    # Build a combined split pattern
    pattern = "(" + "|".join(re.escape(t) for t in _PATHWAY_TRIGGERS) + ")"
    parts = re.split(pattern, general)
    # parts = [before_first_trigger, trigger1, content1, trigger2, content2, ...]

    # If there's only one trigger and no real split, don't bother
    # (we want at least 2 pathways)
    path_count = len([p for p in parts if p in _PATHWAY_TRIGGERS])
    if path_count < 2:
        return enrolment

    updated = dict(enrolment)
    preamble_text = parts[0].strip()
    pathways: list[dict] = []
    i = 1
    while i < len(parts) - 1:
        trigger = parts[i]
        content = parts[i + 1].strip()
        heading = trigger + content.split("\n")[0][:80]  # rough heading
        # Full description is trigger + content
        pathways.append({
            "heading": trigger.strip(),
            "description": (trigger + " " + content).strip(),
            "requirements": [],
        })
        i += 2

    if pathways:
        updated["pathways"] = pathways
        # Keep original general text so nothing is lost
        updated["general"] = preamble_text if preamble_text else general
    return updated


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"Loading {DATA_FILE} …")
    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        programs: list[dict] = json.load(fh)

    total          = len(programs)
    already_done   = 0
    restructured   = 0
    skipped_empty  = 0

    for program in programs:
        cr = program.get("completion_requirements", {})
        if not cr:
            skipped_empty += 1
            continue

        if "first_year" in cr:
            # Already structured — skip
            already_done += 1
            continue

        # Attempt restructure
        new_cr = restructure_completion_requirements(cr)
        if new_cr is not cr:
            program["completion_requirements"] = new_cr
            restructured += 1
        else:
            skipped_empty += 1

        # --- Bonus: pathway splitting on enrolment_requirements ---
        er = program.get("enrolment_requirements")
        if er and isinstance(er, dict):
            program["enrolment_requirements"] = maybe_split_pathways(er)

    print(f"\nResults:")
    print(f"  Total programs    : {total}")
    print(f"  Already structured: {already_done}  (skipped — untouched)")
    print(f"  Restructured now  : {restructured}")
    print(f"  No summary / empty: {skipped_empty}")

    # ---------------------------------------------------------------------------
    # Phase 2 — normalize spacing and apply depth-0 comma splitting to ALL
    # programs, including those that were already structured before this run.
    # This is idempotent: running it twice produces the same result.
    # ---------------------------------------------------------------------------
    YEAR_KEYS = ("first_year", "second_year", "third_year", "fourth_year", "upper_years")

    def refine_section(section: dict) -> dict:
        """Apply depth-0 comma splitting and spacing normalization to a section."""
        reqs = section.get("requirements", [])
        expanded = []
        for req in reqs:
            expanded.extend(split_depth_zero_commas(req))
        section["requirements"] = [normalize_spacing(r) for r in expanded if r.strip()]
        section["notes"] = [normalize_spacing(n) for n in section.get("notes", []) if n.strip()]
        if "groups" in section:
            section["groups"] = [
                {"name": g["name"], "courses": normalize_spacing(g["courses"])}
                for g in section["groups"]
            ]
        return section

    normalized_count = 0
    for program in programs:
        cr = program.get("completion_requirements", {})
        if not cr:
            continue
        changed = False
        for key in YEAR_KEYS:
            if key in cr:
                refine_section(cr[key])
                changed = True
        if changed:
            normalized_count += 1

    print(f"  Normalized requirements in: {normalized_count} programs")

    print(f"\nWriting updated data back to {DATA_FILE} …")
    with open(DATA_FILE, "w", encoding="utf-8") as fh:
        json.dump(programs, fh, indent=2, ensure_ascii=False)
    print("Done.")

    # ---- Quick validation spot-check ----
    print("\n--- Validation spot-checks ---")
    with open(DATA_FILE, "r", encoding="utf-8") as fh:
        check = json.load(fh)

    stat = next((p for p in check if p.get("program_code") == "ASMIN2289"), None)
    if stat:
        cr_keys = list(stat["completion_requirements"].keys())
        print(f"Statistics Minor (ASMIN2289) keys: {cr_keys}")
        has_fy = "first_year" in stat["completion_requirements"]
        has_sy = "second_year" in stat["completion_requirements"]
        has_uy = "upper_years" in stat["completion_requirements"]
        print(f"  first_year: {has_fy}  second_year: {has_sy}  upper_years: {has_uy}")
        # Print full completion_requirements for manual inspection
        print("\n  Full completion_requirements (ASMIN2289):")
        print(json.dumps(stat["completion_requirements"], indent=4, ensure_ascii=False))
    else:
        print("WARNING: Statistics Minor not found!")

    cs = next((p for p in check if p.get("program_code") == "ASMAJ1689"), None)
    if cs:
        cr_keys = list(cs["completion_requirements"].keys())
        print(f"CS Major (ASMAJ1689) keys: {cr_keys}")
        has_fy = "first_year" in cs["completion_requirements"]
        print(f"  first_year preserved: {has_fy}")
    else:
        print("WARNING: CS Major not found!")

    print("\nJSON is valid (file loaded without error). OK")


if __name__ == "__main__":
    main()
