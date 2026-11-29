# ok this is where we will define our scoring system
import json
import re
from collections.abc import Collection
from pathlib import Path

import voyageai

from reviews_db import get_avg_rating

# Use __file__ so this works regardless of which directory the process is launched from.
# Without this, `open("courses_slim.json")` resolves against CWD, which breaks when
# build_embeddings.py or tests are run from the project root instead of backend/.
_DATA_FILE = Path(__file__).parent / "courses_all_enriched.json"  # enriched file adds AI-generated difficulty/workload per course
with open(_DATA_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

class Course:
    def __init__(self,
        code: str,
        name: str,
        description: str,
        tags: list[str] | None = None,
        prerequisites: str | None = None,
        corequisites: str | None = None,
        credits: float = 0.5,
        workload: int = 5,
        difficulty: int = 5,
        rating: float | None = None,
        reviews: list[str] | None = None,
        breadth: list[str] | None = None,
        sessions: list[str] | None = None,
        exclusions: str | None = None,
        recommended_preparation: str | None = None,
        section_code: str = "",
    ) -> None:
        self._code = code
        self._name = name
        self.tags = tags if tags is not None else []
        self.description = description
        self._prerequisites = prerequisites if prerequisites is not None else ""
        self._corequisites = corequisites if corequisites is not None else ""
        self._credits = credits
        self.workload = workload
        self.difficulty = difficulty
        self.rating = rating
        self.reviews = reviews if reviews is not None else []
        # Kept as their own fields (not folded into `tags`) so the chat context
        # builder can surface them verbatim to Claude. `tags` intentionally
        # flattens department+breadth for keyword scoring, which loses the
        # "this is a breadth requirement" vs "this is a department" distinction —
        # for RAG context we want the real breadth categories, unmangled.
        self._breadth = breadth if breadth is not None else []
        self._sessions = sessions if sessions is not None else []
        # Raw exclusion text. The query guard reads it to find which current
        # courses replaced a retired code, since the calendar lists the old
        # code as an exclusion of its successor (MAT148H1 excludes MAT137Y1).
        self._exclusions = exclusions if exclusions is not None else ""
        # Suggested background (e.g. "MCV4U"), NOT a prerequisite. Stored apart
        # from _prerequisites so the formatter can label it "not required"
        # instead of letting Claude mistake it for a gate.
        self._recommended_preparation = recommended_preparation if recommended_preparation is not None else ""
        # Timetable section code: "Y" means one section running Fall through
        # Winter. Sessions alone can't tell an H course spread over both terms
        # from one offered twice, so this is the only signal. Blank = unknown.
        self._section_code = section_code or ""

    def get_course_code(self) -> str:
        return self._code
    def get_name(self) -> str:
        return self._name
    def get_description(self) -> str:
        return self.description
    def get_prerequisites(self) -> str:
        return self._prerequisites
    def get_corequisites(self) -> str:
        return self._corequisites
    def get_recommended_preparation(self) -> str:
        return self._recommended_preparation
    def get_exclusions(self) -> str:
        return self._exclusions
    def get_credits(self) -> float:
        return self._credits
    def get_breadth(self) -> list[str]:
        # Raw breadth-requirement strings as scraped, e.g.
        # "The Physical and Mathematical Universes (5)". Returned as-is so the
        # trailing category number is preserved — callers can show it verbatim.
        return self._breadth
    def get_sessions(self) -> list[str]:
        # Raw UofT session codes (e.g. "20269", "20271"). Prefer
        # get_terms_offered() for anything user-facing.
        return self._sessions
    def get_terms_offered(self) -> list[str]:
        # Translate the opaque 5-digit session codes into human-readable terms.
        # WHY: the scraped data stores sessions as codes like "20269"/"20271"
        # whose last digit encodes the term (UofT convention: 9=Fall, 1=Winter,
        # 5=Summer). Claude can't reason about these codes, so we decode them to
        # "Fall"/"Winter"/"Summer" before injecting into the prompt context.
        # De-duplicated (a Y course can list the same term across two years)
        # while preserving first-seen order.
        term_by_last_digit = {"9": "Fall", "1": "Winter", "5": "Summer"}
        terms: list[str] = []
        for code in self._sessions:
            term = term_by_last_digit.get(code[-1:]) if code else None
            if term and term not in terms:
                terms.append(term)
        return terms
    def get_terms_label(self) -> str:
        # One phrase for the advisor that says how the course actually runs.
        # get_terms_offered() gives "Fall, Winter" for both a Y course (one
        # course spanning Sept–Apr) and an H course run twice; those mean very
        # different things to a student, so the H/Y letter in the code decides.
        terms = self.get_terms_offered()
        if not terms:
            return "not listed"
        is_full_course = _course_length(self._code) == "Y"
        if is_full_course and "Fall" in terms and "Winter" in terms:
            return "full year (Sept–Apr)"
        if len(terms) == 1:
            # 4 Y courses in the data run in a single term: a full course packed
            # into one term is unusual enough to say out loud.
            suffix = " (full course packed into one term)" if is_full_course else ""
            return f"{terms[0]} only{suffix}"
        if terms == ["Fall", "Winter"]:
            if self._section_code == "Y":
                # ETH401H1-style: a half credit that meets all year long.
                return "runs across Fall and Winter (one half-course spread over both terms)"
            return "offered in Fall and again in Winter"
        return " and ".join(terms)
    def is_eligible(self, completed: list[str]) -> bool:
        # A course is eligible only if EVERY top-level clause is satisfied
        # (AND), and a clause is satisfied if ANY ONE of its options is fully
        # completed (OR) -- see parse_prerequisites() for the grammar this
        # respects (including parenthesized AND-pairs like "(STA237H1,
        # STA238H1)", which need both codes completed together, not either).
        clauses = parse_prerequisites(self._prerequisites)
        return all(
            any(all(code in completed for code in option) for option in options)
            for options in clauses
        )

    def to_text(self) -> str:
        # Joins the most signal-rich fields into one string for embedding.
        # Code first so the model sees the department prefix (MAT, CSC, etc.)
        # before the name, giving code-prefix queries a strong anchor.
        tags_str = " | ".join(self.tags) if self.tags else ""
        return f"{self._code} {self._name}. {self.description} {tags_str}".strip()

class AcademicHistory:  # this is here once we can link the history to get courses they can take/can't take
    courses: list[Course]

    def __init__(self, courses: list[Course]) -> None:
        self._courses = courses

    def get_courses(self) -> list[Course]:
        return self._courses
    def add_course(self, course: Course) -> None:
        self._courses.append(course)

def _course_length(code: str) -> str:
    """
    Return "H" (half course) or "Y" (full course) from a code like "PHL100Y1",
    or "" when the code doesn't follow the usual shape. Read from the code
    rather than credit_value, since the letter is what the calendar defines.
    """
    match = re.match(r"^[A-Z]{3}\d{3}([HY])", code or "")
    return match.group(1) if match else ""


# Weightings
INTEREST_WEIGHT   = 0.35
WEIGHT_DIFFICULTY = 0.225
WEIGHT_WORKLOAD   = 0.225
WEIGHT_RATING     = 0.20

# Synonym map: when a student types a natural-language interest, expand it
# to the technical tags we use on courses. This bridges the gap between
# "coding" (what students say) and "programming" (what our tags say).
# Phase 2 will replace this with embedding-based similarity; for now a
# manually curated map is cheap, transparent, and easy to extend.
INTEREST_SYNONYMS: dict[str, list[str]] = {
    # General programming intents — these are the "hub" terms everything else maps to
    "coding":           ["programming", "python", "java", "software", "computing", "code", "computer",
                         "algorithms", "web", "javascript"],
    "programming":      ["coding", "python", "java", "software", "computing", "code", "computer",
                         "algorithms", "web", "javascript"],
    # Specific languages/technologies — map back to the hub so "python" == "coding" in matching power
    "python":           ["programming", "coding", "software", "computing", "code", "computer", "scripting"],
    "java":             ["programming", "coding", "software", "computing", "code", "computer", "object-oriented"],
    "javascript":       ["programming", "coding", "software", "web", "computing", "code", "computer"],
    "software":         ["programming", "coding", "python", "java", "computing", "code", "computer"],
    "computing":        ["programming", "coding", "python", "java", "software", "code", "computer"],
    "algorithms":       ["programming", "computing", "discrete", "complexity", "data structures", "problem"],
    "web":              ["programming", "software", "html", "css", "javascript", "frontend", "interface"],
    # Math family
    "math":             ["mathematics", "calculus", "algebra", "statistics", "analysis", "proofs", "proof",
                         "theorem", "discrete", "linear", "differential", "logic", "rigorous", "number theory"],
    "mathematics":      ["math", "calculus", "algebra", "statistics", "analysis", "proofs", "proof",
                         "theorem", "discrete", "linear", "differential", "logic", "rigorous"],
    "stats":            ["statistics", "probability", "analysis", "stochastic", "inference", "regression"],
    # Data / AI family
    "data":             ["statistics", "data science", "machine learning", "analysis", "python", "dataset"],
    "ai":               ["machine learning", "artificial intelligence", "neural", "deep learning",
                         "natural language", "computer vision", "reinforcement", "prediction"],
    "machine learning": ["ai", "artificial intelligence", "neural", "deep learning", "data",
                         "prediction", "statistics"],
    # Sciences
    "biology":          ["life sciences", "biochemistry", "molecular", "genetics", "cell"],
    "chemistry":        ["organic", "inorganic", "biochemistry", "molecular", "reactions"],
    "psychology":       ["behavior", "social-science", "mental", "cognition", "research"],
    # Humanities / Social
    "writing":          ["english", "literature", "composition", "rhetoric", "essay"],
    "history":          ["historical", "civilization", "political", "social"],
    "economics":        ["micro", "macro", "finance", "markets", "policy"],
    "business":         ["management", "finance", "marketing", "economics", "strategy"],
    # Other
    "design":           ["art", "visual", "creative", "ux", "interface"],
    "networks":         ["systems", "computer", "distributed", "internet", "protocol"],
    "security":         ["cryptography", "systems", "networks", "privacy", "cyber"],
}

# Scales for each field — used to normalize raw values to 0–10.
DIFFICULTY_MIN, DIFFICULTY_MAX = 1, 10   # course.difficulty range
WORKLOAD_MIN,   WORKLOAD_MAX   = 1, 10   # course.workload range
RATING_MIN,     RATING_MAX     = 1, 5    # course.rating range (e.g., UofT eval scale)

# When a course has no rating yet, we assume a neutral mid-point rather
# than penalizing it for lacking data.
RATING_NEUTRAL = (RATING_MIN + RATING_MAX) / 2

# JSON TO COURSE CONVERSION
courses = []  
for c in data:
    # tags: department + breadth requirements give cheap topic signals without a tagging pipeline
    pseudo_tags = [c.get('department', '')] + c.get('breadth_requirements', [])
    courses.append(Course(
        c['code'],
        c['name'],           # English title e.g. "Calculus and Analysis I" — richest keyword source
        c['description'],
        tags=pseudo_tags,
        prerequisites=c['prerequisites'],
        corequisites=c['corequisites'],
        credits=c['credit_value'],
        difficulty=c.get("difficulty") or 5,  # AI-scored 1–10; fallback to 5 if null/missing/0
        workload=c.get("workload") or 5,       # AI-scored 1–10; fallback to 5 if null/missing/0
        # Pre-computed once at startup into Course objects rather than queried per request,
        # keeping the hot recommendation path O(n) without DB calls on every /recommend hit.
        rating=get_avg_rating(c['code']),  # None when no reviews exist; Course uses RATING_NEUTRAL fallback
        # Kept separately (in addition to being folded into pseudo_tags above) so
        # the chat RAG context can present the real breadth categories + terms.
        breadth=c.get('breadth_requirements', []),
        sessions=c.get('sessions', []),
        exclusions=c.get('exclusions') or "",
        recommended_preparation=c.get('recommended_preparation') or "",
        # Only the 12 H courses that run across both terms carry this field
        # (recovered from the old section-code-based credit_value, see
        # data_pulling.py); everyone else defaults to "" (unknown).
        section_code=c.get('section_code') or "",
    ))

def _interest_score(course: "Course", interests: list[str]) -> float:
    """
    Score how well a course matches the student's interests (0–10).

    Matching works in two passes:
      1. Synonym expansion: "coding" expands to ["programming", "python", ...]
         so students don't need to know our internal tag vocabulary.
      2. Text search: each (expanded) interest term is checked against the
         course's tags AND its description words, case-insensitively.
         This catches cases where the tag doesn't exist but the description
         says "This course covers programming techniques…".

    WHY divide by interests length (not tags length):
        We want to reward courses that cover MANY of the student's interests,
        not just courses with few tags (which would make narrow courses look better).
        A course matching 2 out of 3 interests scores 6.67; one matching 1 out of 3
        scores 3.33 — proportional to how much of the student's agenda it covers.
    """
    if not interests:
        return 0.0

    # Search three fields separately so we can weight by signal strength.
    # WHY: a binary "anywhere in the text" match treats CSC108's title "Computer
    # Programming" the same as a chemistry course that incidentally mentions
    # "software" once in its description. Title hits are near-definitive;
    # description hits are weak evidence at best.
    title_blob = (course.get_name() + " " + course.get_course_code()).lower()
    tags_blob  = " ".join(course.tags).lower()        # department + breadth requirements
    desc_blob  = course.description.lower()

    # Per-field weights. Title=1.0 means a single title hit alone gives full
    # credit for that interest; description=0.4 means a description-only hit
    # is real but soft evidence. Tags (department) sit in between.
    TITLE_W, TAGS_W, DESC_W = 1.0, 0.7, 0.4

    total = 0.0
    for raw_interest in interests:
        interest = raw_interest.lower().strip()
        if not interest:
            continue

        expanded_terms = INTEREST_SYNONYMS.get(interest, []) + [interest]

        # Take the strongest field where any synonym hits — don't double-count
        # the same interest just because it appears in multiple fields.
        best = 0.0
        for term in expanded_terms:
            if term in title_blob:
                best = max(best, TITLE_W)
            elif term in tags_blob:
                best = max(best, TAGS_W)
            elif term in desc_blob:
                best = max(best, DESC_W)
        total += best

    return min(10.0, (total / len(interests)) * 10.0)

def _proximity_score(value: int | float, preferred: int | float, min_val: float, max_val: float) -> float:
    """
    Return a 0–10 score based on how close `value` is to `preferred`.

    A perfect match gives 10; the maximum possible distance gives 0.
    This lets students say "I want a workload of 2" and courses near 2
    score high while courses near 5 score low, regardless of direction.
    """
    max_distance = max_val - min_val          # e.g. 9 for difficulty, 4 for workload
    distance = abs(value - preferred)
    proximity = 1.0 - (distance / max_distance)   # 1.0 = perfect match, 0.0 = opposite end
    return proximity * 10.0


def _rating_score(rating: float | None) -> float:
    """
    Convert a raw rating (1–5 scale) to a 0–10 score.

    Unlike difficulty and workload, rating is not proximity-based —
    a higher rating is always better regardless of student preference.
    If no rating exists yet, fall back to the neutral mid-point so
    unrated courses aren't unfairly punished.
    """
    raw = rating if rating is not None else RATING_NEUTRAL
    # Normalize from [RATING_MIN, RATING_MAX] → [0, 10]
    return ((raw - RATING_MIN) / (RATING_MAX - RATING_MIN)) * 10.0


def score_course(course: "Course", preferences: dict, interest_score: float | None = None) -> float:
    """
    Score a course from 0.0 to 10.0 (1 decimal place) based on how well
    it matches the student's preferences.

    Expected keys in `preferences`:
        preferred_difficulty (int, 1–10): how hard the student wants courses to be
        preferred_workload   (int, 1–10): how much weekly effort they want

    Weights:
        difficulty  22.5%  — proximity to preferred difficulty
        workload    22.5%  — proximity to preferred workload
        rating      20%    — normalized course rating (higher is always better)
        interest    35%    — how well the course matches the student's interests

    The optional `interest_score` parameter lets callers inject a pre-computed
    value (e.g. a normalised semantic similarity score from recommend_courses).
    When omitted, the keyword-based _interest_score() is used as a fallback so
    this function remains usable without a pre-built embedding index.
    """
    preferred_difficulty = preferences.get("preferred_difficulty", 5)
    preferred_workload   = preferences.get("preferred_workload", 3)

    diff_score   = _proximity_score(course.difficulty, preferred_difficulty, DIFFICULTY_MIN, DIFFICULTY_MAX)
    work_score   = _proximity_score(course.workload,   preferred_workload,   WORKLOAD_MIN,   WORKLOAD_MAX)
    rating_score = _rating_score(course.rating)

    if interest_score is None:
        interest_score = _interest_score(course, preferences.get("interests", []))

    raw = (
        WEIGHT_DIFFICULTY * diff_score +
        WEIGHT_WORKLOAD   * work_score +
        WEIGHT_RATING     * rating_score +
        INTEREST_WEIGHT   * interest_score
    )

    # Clamp to [0, 10] as a safety net, then round to 1 decimal place.
    return round(max(0.0, min(10.0, raw)), 1)


def recommend_courses(course_list: list["Course"], preferences: dict, top_n: int = 5) -> list[tuple["Course", float]]:
    """
    Return the top courses sorted by score (highest first).

    Uses a two-phase approach:
      1. Semantic pre-filter — for each interest, call semantic_search() to
         get the top 50 embedding-nearest courses. Take the union across all
         interests, keeping the best similarity score per course. This limits
         scoring to the ~50-150 most conceptually relevant candidates instead
         of the entire 3000-course catalog, which prevents keyword false-positives
         (e.g. a history-of-computing course scoring the same as CSC108 because
         both mention the word "computing").
      2. Full scoring — run score_course() on each candidate, injecting the
         normalised semantic similarity as the interest score component. The
         similarity is normalised relative to the top match so the best
         candidate always receives 10/10 and others scale down proportionally.

    WHY normalise relative to the top match rather than using raw cosine similarity:
        Raw cosine values vary by query ("coding" might have a max sim of 0.65
        while "machine learning" peaks at 0.82). Normalising removes this
        query-to-query variance so the interest weight (35%) is consistent
        regardless of how well the embedding space separates a particular topic.

    Args:
        course_list:  the pool of courses to rank (all courses in the DB)
        preferences:  same dict passed to score_course
        top_n:        cap on returned results; None returns all passing min_score
    """
    from embeddings import semantic_search  # local import avoids circular dep at module load

    interests = preferences.get("interests", [])
    completed = preferences.get("completed_courses", [])

    if interests:
        # Query the embedding index once per interest and union the results.
        # top_n=50 per interest gives ample candidate coverage without scoring
        # the full catalog. Courses that match multiple interests keep the best sim.
        code_to_sim: dict[str, float] = {}
        for interest in interests:
            for code, sim in semantic_search(interest, top_n=50):
                code_to_sim[code] = max(code_to_sim.get(code, 0.0), sim)

        # Normalise to [0, 10] so the top semantic match always scores 10/10.
        max_sim = max(code_to_sim.values()) if code_to_sim else 1.0

        code_to_course = {c.get_course_code(): c for c in course_list}
        candidates: list[tuple["Course", float]] = [
            (code_to_course[code], min(10.0, (sim / max_sim) * 10.0))
            for code, sim in code_to_sim.items()
            if code in code_to_course
        ]

        eligible = [
            (course, interest_score)
            for course, interest_score in candidates
            if course.is_eligible(completed)
        ]
    else:
        # No interests provided — fall back to full catalog with interest score = 0.
        # Courses are ranked purely by difficulty/workload/rating proximity.
        eligible = [
            (course, 0.0)
            for course in course_list
            if course.is_eligible(completed)
        ]

    scored = [
        (course, score_course(course, preferences, interest_score))
        for course, interest_score in eligible
    ]

    # Filter out weak matches — a score below 5 implies marginal relevance,
    # which is misleading. If this removes everything, the frontend should show
    # a "no strong matches" message rather than showing low-scoring filler.
    min_score = preferences.get("min_score", 5.0)
    scored = [(c, s) for c, s in scored if s >= min_score]

    scored.sort(key=lambda pair: (-pair[1], pair[0].get_course_code()))
    return scored[:top_n] if top_n is not None else scored


# How far a course's difficulty/workload can be from the student's preference
# before we stop calling it a "match". Keeps explain() language honest —
# we won't say "matches your difficulty preference" if the gap is large.
_DIFFICULTY_MATCH_THRESHOLD = 2   # out of a 1–10 scale
_WORKLOAD_MATCH_THRESHOLD   = 2   # out of a 1–10 scale
_GOOD_RATING_THRESHOLD      = 4.0 # out of 5 — "well rated"


def explain_structured(course: "Course", preferences: dict) -> list[dict]:
    """
    Same logic as explain(), but returns a list of structured reason objects
    instead of a single joined string.

    WHY structured instead of a flat string:
        A plain string forces the frontend to parse meaning back out of English
        prose — fragile and unextendable. Structured reasons let the UI render
        each signal with its own icon, colour, or tooltip without any string splitting.

    Each reason dict has:
        type     (str)  — "difficulty" | "workload" | "rating" | "interest"
                          Lets the frontend pick an icon or colour per category.
        message  (str)  — the same human-readable phrase from explain()
        positive (bool) — True means "this is a green/positive signal",
                          False means "worth noting but cautionary".
                          The frontend uses this to decide chip colour.

    The list is ordered: difficulty → workload → rating → interest,
    matching the order in explain() so both outputs feel consistent.
    """
    reasons: list[dict] = []

    preferred_difficulty = preferences.get("preferred_difficulty", 5)
    preferred_workload   = preferences.get("preferred_workload", 3)

    # --- Difficulty ---
    diff_gap = abs(course.difficulty - preferred_difficulty)
    if diff_gap <= _DIFFICULTY_MATCH_THRESHOLD:
        reasons.append({
            "type": "difficulty",
            "message": "matches your preferred difficulty level",
            "positive": True,
        })
    elif course.difficulty < preferred_difficulty:
        reasons.append({
            "type": "difficulty",
            "message": "lighter than your usual preference (good for a busy semester)",
            "positive": True,
        })
    else:
        reasons.append({
            "type": "difficulty",
            "message": "more challenging than your preference (great if you want a stretch)",
            "positive": False,
        })

    # --- Workload ---
    work_gap = abs(course.workload - preferred_workload)
    if work_gap <= _WORKLOAD_MATCH_THRESHOLD:
        reasons.append({
            "type": "workload",
            "message": "fits your workload preference",
            "positive": True,
        })
    elif course.workload < preferred_workload:
        reasons.append({
            "type": "workload",
            "message": "lower workload than you requested, but can still work",
            "positive": True,
        })
    elif course.workload > preferred_workload and 1 < work_gap <= 2:
        reasons.append({
            "type": "workload",
            "message": "heavier workload than you requested, but still manageable",
            "positive": False,
        })
    else:
        reasons.append({
            "type": "workload",
            "message": "a lot heavier than you requested",
            "positive": False,
        })

    # --- Rating ---
    # Same silence rule as explain(): only surface rating when it's notable.
    if course.rating is not None:
        if course.rating >= _GOOD_RATING_THRESHOLD:
            reasons.append({
                "type": "rating",
                "message": f"well rated by students ({course.rating}/5)",
                "positive": True,
            })
        elif course.rating < 3.0:
            reasons.append({
                "type": "rating",
                "message": f"lower student rating ({course.rating}/5) — worth considering",
                "positive": False,
            })

    # --- Interest match ---
    interests = preferences.get("interests", [])
    if interests:
        searchable = " ".join(course.tags + [course.description, course.get_name()]).lower()
        matched_interests = [
            i for i in interests
            if any(t in searchable for t in INTEREST_SYNONYMS.get(i.lower().strip(), []) + [i.lower().strip()])
        ]
        if matched_interests:
            reasons.append({
                "type": "interest",
                "message": f"aligns with your interest in {', '.join(matched_interests)}",
                "positive": True,
            })
        else:
            reasons.append({
                "type": "interest",
                "message": "does not directly match your stated interests — consider as a breadth requirement",
                "positive": False,
            })

    return reasons


def explain(course: "Course", preferences: dict) -> str:
    """
    Generate a plain-English explanation of why a course was recommended.

    This is rule-based for now (fast, transparent, no AI cost). Each rule
    appends a short phrase; the phrases are joined into one readable sentence.
    When we add interest tags and major-fit signals later, new rules slot in
    here without touching the scoring logic.

    Returns an empty string if nothing notable matches — callers should handle
    that gracefully (e.g. "No specific reasons found.").
    """
    reasons = []

    preferred_difficulty = preferences.get("preferred_difficulty", 5)
    preferred_workload   = preferences.get("preferred_workload", 3)

    # --- Difficulty ---
    diff_gap = abs(course.difficulty - preferred_difficulty)
    if diff_gap <= _DIFFICULTY_MATCH_THRESHOLD:
        reasons.append("matches your preferred difficulty level")
    elif course.difficulty < preferred_difficulty:
        # Student wants harder courses; this one is lighter — still useful to flag.
        reasons.append("lighter than your usual preference (good for a busy semester)")
    else:
        reasons.append("more challenging than your preference (great if you want a stretch)")

    # --- Workload ---
    work_gap = abs(course.workload - preferred_workload)
    if work_gap <= _WORKLOAD_MATCH_THRESHOLD:
        reasons.append("fits your workload preference")
    elif course.workload < preferred_workload:
        reasons.append("lower workload than you requested")
    else:
        reasons.append("heavier workload than you requested")

    # --- Rating ---
    # Only mention rating when it exists and is actually notable; silence is
    # better than "no rating yet" cluttering every explanation.
    if course.rating is not None:
        if course.rating >= _GOOD_RATING_THRESHOLD:
            reasons.append(f"well rated by students ({course.rating}/5)")
        elif course.rating < 3.0:
            reasons.append(f"lower student rating ({course.rating}/5) — worth considering")

    # --- Interest match ---
    # Tell the student *why* this course appeared — or warn them if it's a
    # weak interest match so they know to look closer before enrolling.
    interests = preferences.get("interests", [])
    if interests:
        # Reuse the same expanded-term logic from _interest_score so the
        # explanation is always consistent with the actual score.
        searchable = " ".join(course.tags + [course.description, course.get_name()]).lower()
        matched_interests = [
            i for i in interests
            if any(t in searchable for t in INTEREST_SYNONYMS.get(i.lower().strip(), []) + [i.lower().strip()])
        ]
        if matched_interests:
            reasons.append(f"aligns with your interest in {', '.join(matched_interests)}")
        else:
            reasons.append("does not directly match your stated interests — consider as a breadth requirement")

    return ", ".join(reasons) if reasons else "No specific reasons found."

def _extract_interests_from_text(text: str) -> list[str]:
    """
    Pull interest keywords out of free text by matching against INTEREST_SYNONYMS.

    Two passes so multi-word phrases like "machine learning" are caught before
    their component words ("machine", "learning") are checked individually.
    Once a phrase is matched it's blanked out so the single-word pass doesn't
    double-count the same concept.

    Returns deduplicated list in first-seen order.
    """
    text_lower = text.lower()
    found: list[str] = []
    seen: set[str] = set()

    # Full vocabulary: keys of the map plus every synonym value
    # WHY include values: a student might type "programming" directly, which is a
    # synonym value but not a key — we still want to treat it as a known interest.
    all_known: set[str] = set(INTEREST_SYNONYMS.keys())
    for synonyms in INTEREST_SYNONYMS.values():
        all_known.update(synonyms)

    # Pass 1: longest multi-word phrases first so "machine learning" wins over "machine"
    multi_word = sorted((t for t in all_known if " " in t), key=len, reverse=True)
    for phrase in multi_word:
        if phrase in text_lower and phrase not in seen:
            found.append(phrase)
            seen.add(phrase)
            text_lower = text_lower.replace(phrase, " ")

    # Pass 2: remaining single words — use regex to strip punctuation before matching
    for word in re.findall(r"[a-z]+", text_lower):
        if word in all_known and word not in seen:
            found.append(word)
            seen.add(word)

    return found


# Matches UofT course codes with or without the suffix: MAT148, MAT148H1, CSC108H5S, ECO101Y1
_COURSE_CODE_RE = re.compile(r'\b([A-Z]{2,4}\d{3}[HY]?\d?)\b', re.IGNORECASE)

# Words that carry no semantic signal for course retrieval. Stripping these before
# embedding prevents conversational phrasing ("Do you have any coding courses to
# recommend to a first year") from pulling the query vector toward generic filler
# and away from the meaningful terms ("coding", "first year").
# WHY a frozenset: O(1) membership test; we check every token so speed matters.
_STOP_WORDS: frozenset[str] = frozenset({
    # question/conversational openers
    "do", "does", "did", "can", "could", "would", "should", "will", "shall",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had",
    # pronouns
    "i", "me", "my", "we", "you", "your", "it", "its",
    # articles / determiners
    "a", "an", "the", "any", "some", "no", "all",
    # prepositions / conjunctions
    "to", "for", "of", "in", "on", "at", "by", "from", "with", "about",
    "and", "or", "but", "so", "if", "as",
    # filler verbs & adverbs in course queries
    "want", "need", "like", "know", "think", "tell", "show", "give",
    "recommend", "suggest", "find", "get", "take",
    "please", "just", "really", "very", "more", "also",
    # question words (after stripping these the nouns/topics remain)
    "what", "which", "who", "where", "when", "how", "why",
    # other high-frequency noise
    "there", "here", "this", "that", "these", "those",
    "up", "out", "into", "than", "then", "now",
})


def _strip_filler(text: str) -> str:
    """
    Remove stop words from a free-text query before embedding.

    Keeps only tokens that carry subject-matter signal so the embedding
    vector reflects the student's actual topic intent rather than conversational
    framing. Preserves the relative order of meaningful tokens.

    Example:
        "Do you have any coding courses to recommend to a first year"
        → "coding courses first year"
    """
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    meaningful = [t for t in tokens if t not in _STOP_WORDS]
    # Fall back to the original text if stripping removes everything
    # (e.g. a one-word stop word query — rare but safe to handle).
    return " ".join(meaningful) if meaningful else text


# ── Query expansion ──────────────────────────────────────────────────────────
# Maps a single student-vocabulary token to a replacement string that includes
# the original token plus its canonical equivalent. Applied AFTER stop-word
# stripping so only content tokens are expanded.
#
# WHY keep this dict small and explicit rather than reusing INTEREST_SYNONYMS:
#     INTEREST_SYNONYMS drives the /recommend scoring path and contains many
#     synonyms per key. Here we only want to fix known embedding blind spots
#     (e.g. "coding" ≈ "programming" in student speech but the model doesn't
#     always bridge them). Adding entries speculatively risks over-broadening
#     the query and hurting precision. Only add when a real query is observed
#     missing courses it should find.
_QUERY_EXPANSIONS: dict[str, str] = {
    "coding": "coding programming",
    "ml":     "ml machine learning",
    "ai":     "ai artificial intelligence",
    "cs":     "cs computer science",
    "stats":  "stats statistics",
}


def _expand_query(text: str) -> str:
    """
    Replace known shorthand tokens with an expanded form that includes both
    the original token and its canonical synonym.

    WHY token-by-token replacement rather than substring:
        Substring replacement on "coding" inside "decoding" would corrupt the
        word. Splitting on whitespace first ensures only whole-word tokens match,
        which is correct because stop-word stripping already normalises to a
        space-separated token stream.

    WHY the expansion keeps the original token ("coding programming" not just
    "programming"):
        The expanded string contributes to the embedding vector. Dropping the
        original token would lose any unique signal it carries; including both
        lets the model see both vocabularies simultaneously.
    """
    tokens = text.split()
    return " ".join(_QUERY_EXPANSIONS.get(t, t) for t in tokens)


# ── Year-level detection and filtering ───────────────────────────────────────
# UofT course codes encode the year level in the first digit of the 3-digit
# number: CSC108H1 → year 1, MAT207H1 → year 2, CSC309H1 → year 3, etc.
# These helpers extract that signal from both the user's query and course codes
# so we can restrict semantic search to the relevant year pool before embedding.

# Each tuple is (regex_pattern, year_integer). Patterns use word boundaries and
# optional hyphen/space between the ordinal and "year"/"yr" to catch "first-year",
# "first yr", "1st year" and "200-level" variants. re.IGNORECASE is applied at call time.
_YEAR_ORDINALS = {1: ("first", "1st"), 2: ("second", "2nd"), 3: ("third", "3rd"), 4: ("fourth", "4th")}
_YEAR_PATTERNS: list[tuple[str, int]] = []
for _year, (_word, _short) in _YEAR_ORDINALS.items():
    _YEAR_PATTERNS += [
        (rf"\b(?:{_word}|{_short})[\s\-]?(?:year|yr)s?\b", _year),
        (rf"\b(?:year|yr)[\s\-]?{_year}\b", _year),
        # "200 level", "200-level", "300s level", "CSC300-level" — course-number
        # talk maps straight onto the year digit, so it's the clearest signal.
        (rf"(?<![\d.]){_year}00s?[\s\-]?(?:level|lvl)s?\b", _year),
    ]
# "introductory" is treated as year-1 because all intro-level courses at UofT
# are coded 1xx. This is a soft heuristic — if it causes false positives for
# upper-year intro topics, add a subject-qualifier guard here.
_YEAR_PATTERNS.append((r"\bintroductory\b", 1))

# Phrases that describe the student rather than the courses they want:
# "I'm in second year", "done with first year", "as a third-year student".
# A year right after one of these is skipped, so "I'm done with first year,
# need breadth 3" doesn't narrow the search to 100-level courses.
_OWN_YEAR_PREFIX_RE = re.compile(
    r"(?:\b(?:i['\u2019]?m|i\s+am)\s+(?:currently\s+|now\s+|still\s+|just\s+)?(?:in\s+|a\s+|an\s+)"
    r"|\b(?:done\s+with|finished(?:\s+with)?|completed|after|since|through|as\s+a|currently\s+in|was\s+in)\s+)"
    r"(?:my\s+|the\s+)?$",
    re.IGNORECASE,
)


def _detect_year_level(text: str) -> int | None:
    """
    Scan text for year-level phrases and return the corresponding year (1–4),
    or None if no year phrase is found.

    WHY run on the raw (un-stripped) message:
        _strip_filler does not remove "first", "second", or "introductory" (none
        are in _STOP_WORDS), so detection would work either way. Running on the
        raw message is still the safer policy: if _STOP_WORDS ever grows to
        include those words, detection would silently break if we ran it post-strip.

    WHY the earliest course-level phrase wins, skipping the student's own year:
        "I'm in first year, any 200-level courses?" must filter to year 2. Phrases
        about the student are skipped rather than trusted, because a wrong filter
        hides valid courses while a missing one only widens the search.
    """
    matches: list[tuple[int, int]] = []
    for pattern, year in _YEAR_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if not _OWN_YEAR_PREFIX_RE.search(text[:match.start()]):
                matches.append((match.start(), year))
    return min(matches)[1] if matches else None


def _get_course_year(code: str) -> int | None:
    """
    Extract the year level (1–4) from a UofT course code.

    UofT convention: the first digit of the 3-digit number encodes the year.
        CSC108H1  → year 1  (the '1' in '108')
        MAT207H1  → year 2  (the '2' in '207')
        CSC309H1  → year 3
        CSC404H1  → year 4
        CSC099Y1  → year 0  (special/pre-credit; returns None)

    WHY return None for year-0 codes rather than 0:
        None cleanly signals "unknown or ineligible". Callers can use
        `_get_course_year(code) == year` as a filter predicate without needing
        to special-case 0 separately. Year-0 specials like CSC099Y1 are
        precisely the false-positives we want to exclude from year filters.
    """
    m = re.search(r"[A-Za-z]{2,4}(\d)\d{2}", code)
    if m:
        yr = int(m.group(1))
        return yr if yr in (1, 2, 3, 4) else None
    return None


def _filter_by_year(course_list: list["Course"], year: int) -> list["Course"]:
    """
    Return only the courses whose code encodes the requested year level.

    WHY return a new list instead of mutating:
        course_list is the global catalog passed in by the caller. Mutating it
        would corrupt all subsequent calls for the lifetime of the process.
    """
    return [c for c in course_list if _get_course_year(c.get_course_code()) == year]


def _strip_year_phrases(text: str) -> str:
    """
    Remove year-level phrases from an already-stop-word-stripped query.

    Called AFTER _detect_year_level has already captured the year as an integer,
    so the year signal is not lost — only its textual form is erased from the
    query that gets embedded.

    WHY this is separate from _strip_filler:
        _strip_filler is a token-level stop-word remover. "first year" is a
        two-word phrase that token stripping can't remove atomically — stripping
        "first" alone would leave "year" behind, and "year" alone in the query
        would still pull the embedding toward courses with "year" in their text.
        Regex-based phrase removal handles multi-word patterns cleanly.

    WHY strip after detection, not before:
        We need the matched year integer before we remove the phrase. If we
        stripped first, _detect_year_level would have nothing to match against.

    Example:
        "coding courses first year"   → "coding courses"
        "introductory programming"    → "programming"
        "second year machine learning"→ "machine learning"
    """
    result = text
    for pattern, _ in _YEAR_PATTERNS:
        result = re.sub(pattern, "", result, flags=re.IGNORECASE)
    # Collapse any double spaces left by removed phrases
    return re.sub(r"\s+", " ", result).strip()


# ── Breadth-category detection and filtering ──────────────────────────────
# Every course is tagged with one of UofT's 5 breadth categories, stored as
# text like "Thought, Belief and Behaviour (2)". Detection below returns a
# set of numbers, not just one, since students can ask about several at once.
BREADTH_CATEGORIES: dict[int, str] = {
    1: "Creative and Cultural Representations",
    2: "Thought, Belief and Behaviour",
    3: "Society and its Institutions",
    4: "Living Things and Their Environment",
    5: "The Physical and Mathematical Universes",
}

# "B3" shorthand: a capital B right before a lone digit 1-5. Only the "B" is
# consumed, so the digit is still read by the number list below. The capital
# letter and the (?!\w) rule skip "b3", "B2B" and course codes like BIO130H1.
# Language words on either side are rejected because "French B2" is a CEFR
# language level, not breadth. Python only allows fixed-width lookbehinds,
# hence one small lookbehind per word instead of a single alternation.
_LANGUAGE_LEVEL_WORDS = (
    "french", "spanish", "german", "italian", "english", "portuguese", "russian",
    "arabic", "chinese", "mandarin", "japanese", "korean", "cefr", "delf", "dele", "level",
)
_B_DIGIT_LABEL = (
    "".join(rf"(?<!{word} )" for word in _LANGUAGE_LEVEL_WORDS)
    + r"(?-i:\bB)(?=[\s\-]?[1-5](?!\w))"
    + rf"(?![\s\-]?[1-5][\s\-]*(?:{'|'.join(_LANGUAGE_LEVEL_WORDS)})\b)"
)

# Match explicit breadth labels: "breadth", the common BR shorthand, and B3.
# Requiring a label keeps unrelated numbers out of the category filter.
_BREADTH_KEYWORD_RE = re.compile(
    r"(?:\bbreadth(?:[\s\-]?(?:categories|category|requirements|requirement))?\b"
    r"|\bbr(?=[\s=:#1-5])"
    rf"|{_B_DIGIT_LABEL})",
    re.IGNORECASE,
)


def mentions_breadth_label(text: str) -> bool:
    """
    True when the text uses a breadth label ("breadth", "BR3", "B3").

    Shared with query_rewriter's gate so scoring, the guard and the rewriter
    all agree on what counts as breadth talk; separate regexes drifted before.
    """
    return _BREADTH_KEYWORD_RE.search(text) is not None
_BREADTH_VALUES = {word: number for number, word in enumerate(
    ("one", "two", "three", "four", "five"), start=1
)}
_BREADTH_VALUES.update({str(number): number for number in BREADTH_CATEGORIES})
_BREADTH_NUMBER_PATTERN = (
    r"(?:[1-5]|one|two|three|four|five)"
    r"(?!\w|\.\d|[\s-]*(?:years?|levels?|credits?|fces?|semesters?)\b)"
)
# Separators inside one breadth mention: lists ("1, 3 and 5", "2 or 3", "BR1 &
# BR3") and ranges ("1-3", "BR1-BR3", "1 to 3"). A repeated "BR"/"breadth"
# label is allowed after each one, so "BR1 and BR3" stays a single mention.
_BREADTH_SEPARATOR_PATTERN = (
    r"\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+|[&/+]\s*|(?:-|–|to\s+|through\s+|thru\s+)\s*)"
    rf"(?:(?:\bbr|\bbreadth|{_B_DIGIT_LABEL})\s*[:=#-]?\s*)?"
)
_BREADTH_LIST_PATTERN = (
    rf"{_BREADTH_NUMBER_PATTERN}"
    rf"(?:{_BREADTH_SEPARATOR_PATTERN}{_BREADTH_NUMBER_PATTERN})*"
)
_BREADTH_REQUEST_PATTERNS = (
    re.compile(
        rf"{_BREADTH_KEYWORD_RE.pattern}\s*[:=#-]?\s*(?P<numbers>{_BREADTH_LIST_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bcategor(?:y|ies)\s+(?P<numbers>{_BREADTH_LIST_PATTERN})\s+breadth\b",
        re.IGNORECASE,
    ),
)
# Tokens inside a matched number list: the numbers themselves plus range markers.
_BREADTH_LIST_TOKEN_RE = re.compile(
    r"\b(?:one|two|three|four|five)\b|[1-5]|(?P<range>-|–|\bto\b|\bthrough\b|\bthru\b)",
    re.IGNORECASE,
)

# Keep just the distinctive opening words of the canonical category names.
# Full-name matching would miss natural requests such as "Living Things".
# BR3 is the exception: its one distinctive word, "society", is everyday
# English, so it gets its own context-gated pattern below instead.
_BREADTH_NAME_WORD_COUNTS = {1: 3, 2: 2, 4: 2, 5: 3}
_BREADTH_NAME_PATTERNS = {
    number: re.compile(
        r"\b" + r"[\s,]+".join(
            re.findall(r"\w+", BREADTH_CATEGORIES[number].lower().removeprefix("the "))[:word_count]
        ) + r"\b", re.IGNORECASE
    )
    for number, word_count in _BREADTH_NAME_WORD_COUNTS.items()
}
_BREADTH_NAME_PATTERNS[3] = re.compile(r"\bsociety\s+and\s+(?:its\s+)?institutions\b", re.IGNORECASE)
# A bare "society" only means BR3 next to breadth wording ("a society breadth
# course"); otherwise "I want to help society" would force a BR3-only filter.
_BARE_SOCIETY_RE = re.compile(r"\bsociety\b", re.IGNORECASE)
_BREADTH_CONTEXT_RE = re.compile(
    rf"\bbreadth|\bbr\s*[1-5]?\b|\bcategor(?:y|ies)\b|{_B_DIGIT_LABEL}", re.IGNORECASE
)
_BREADTH_CONTEXT_WINDOW = 30  # chars either side of "society"

# The latest intent word before a mention decides what the student means by it.
# "completed" = already have it; "excluded" = explicitly not wanted; the rest
# are request words. "did" skips question forms ("did you say BR2 ...").
_BREADTH_INTENT_RE = re.compile(
    r"(?P<completed>\b(?:done|did(?!\s+(?:you|u|it|that|this|they|he|she|we|i)\b)|took|taken"
    r"|completed|finished|satisfied|fulfilled|met|covered|cleared"
    r"|already\s+(?:have|got|did|took))\b)"
    r"|(?P<excluded>\b(?:except|excluding|besides|other\s+than|apart\s+from|aside\s+from"
    r"|but\s+not|not\s+including|without)\b)"
    r"|\b(?:need|needs|want|wants|recommend|suggest|looking\s+for|searching\s+for|interested\s+in"
    r"|missing|left|remaining|any|show|find|list|give)\b",
    re.IGNORECASE,
)
# "haven't done", "don't need", "no longer need" flip whatever intent follows.
_BREADTH_NEGATION_RE = re.compile(
    r"(?:\bnot|\bnever|\bno\s+longer|\b\w+n['\u2019]t|\b(?:dont|didnt|havent|hasnt|doesnt))"
    r"\s+(?:yet\s+|really\s+|even\s+|actually\s+|still\s+)?$",
    re.IGNORECASE,
)
# Completion stated after the mention: "BR1-BR3 done", "I have BR1 already".
_BREADTH_POST_COMPLETED_RE = re.compile(
    r"^\s*(?:(?:courses?|requirements?|credits?|categor(?:y|ies))\s+)?"
    r"(?:(?:is|are|was|were|have\s+been|has\s+been|been|all|both)\s+)*"
    r"(?:already|done|completed|finished|satisfied|fulfilled|met|covered|taken|out\s+of\s+the\s+way)\b",
    re.IGNORECASE,
)
# "what's left?" / "which do I still need?" with no request word on a mention
# means the mentioned categories are the finished ones ("I have BR1 and BR3, what's left?").
_BREADTH_REMAINING_CUE_RE = re.compile(
    r"\bwhat(?:['\u2019]s|\s+is|\s+are)?\s+(?:else\s+)?(?:left|remaining|missing)\b"
    r"|\b(?:what|which)\b[^.?!;]{0,40}\b(?:do|should|would)\s+i\s+still\s+need\b"
    r"|\bwhat\s+else\b|\bremaining\s+(?:ones|categories|breadths?|requirements?)\b"
    r"|\bthe\s+(?:rest|others|other\s+(?:ones|categories))\b|\bstill\s+(?:missing|left)\b",
    re.IGNORECASE,
)
# Text between two mentions that just continues the same list.
_BREADTH_GROUP_JOINER_RE = re.compile(
    r"^[\s,&/+]*(?:(?:and|or|plus|as\s+well\s+as)\b(?:\s+also\b)?[\s,]*)?$", re.IGNORECASE
)
# Sentence ends, plus a comma that opens a new question (", what ...", ", any
# ..."). Without the comma rule, "I have no prereqs done, what breadth 3 is
# good?" let "done" (about prereqs) mark breadth 3 as already completed.
_BREADTH_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;\n]|,(?=\s*(?:what|which|how|any|can|could|should|would|is|are)\b)", re.IGNORECASE
)
_BREADTH_TRAILING_NUM_RE = re.compile(r"\((\d)\)\s*$")


def _parse_breadth_numbers(numbers_text: str) -> set[int]:
    """Turn a matched list like "1-3 and 5" or "two or three" into {1, 2, 3, 5}."""
    numbers: set[int] = set()
    previous: int | None = None
    pending_range = False
    for token in _BREADTH_LIST_TOKEN_RE.finditer(numbers_text):
        if token.group("range"):
            pending_range = previous is not None
            continue
        value = _BREADTH_VALUES[token.group(0).lower()]
        if pending_range and previous is not None:
            # Accept a reversed range ("3-1") too; students don't always order them.
            low, high = sorted((previous, value))
            numbers.update(range(low, high + 1))
        numbers.add(value)
        previous, pending_range = value, False
    return numbers


def _find_breadth_mentions(text: str) -> list[tuple[int, int, set[int]]]:
    """Every (start, end, categories) breadth mention in the text, sorted by position."""
    mentions: list[tuple[int, int, set[int]]] = []
    for pattern in _BREADTH_REQUEST_PATTERNS:
        for match in pattern.finditer(text):
            numbers = _parse_breadth_numbers(match.group("numbers"))
            if numbers:
                mentions.append((match.start(), match.end(), numbers))
    for number, pattern in _BREADTH_NAME_PATTERNS.items():
        mentions.extend((match.start(), match.end(), {number}) for match in pattern.finditer(text))
    named_br3 = [(start, end) for start, end, numbers in mentions if numbers == {3}]
    for match in _BARE_SOCIETY_RE.finditer(text):
        if any(start <= match.start() < end for start, end in named_br3):
            continue  # already counted as part of "Society and its Institutions"
        window = text[max(0, match.start() - _BREADTH_CONTEXT_WINDOW):match.end() + _BREADTH_CONTEXT_WINDOW]
        if _BREADTH_CONTEXT_RE.search(window):
            mentions.append((match.start(), match.end(), {3}))
    return sorted(mentions, key=lambda mention: mention[0])


def _group_breadth_mentions(
    text: str, mentions: list[tuple[int, int, set[int]]]
) -> list[tuple[int, int, set[int]]]:
    """
    Merge mentions joined only by "and"/"or"/commas into one group, so a single
    intent covers the whole list: in "I took BR1 and Living Things" both are done.
    """
    groups: list[tuple[int, int, set[int]]] = []
    for start, end, numbers in mentions:
        if groups and _BREADTH_GROUP_JOINER_RE.match(text[groups[-1][1]:start]):
            group_start, _, group_numbers = groups[-1]
            groups[-1] = (group_start, end, group_numbers | numbers)
        else:
            groups.append((start, end, set(numbers)))
    return groups


def _classify_breadth_group(scope: str, after: str) -> str:
    """
    Decide whether one group of categories is "requested", "completed" or "neutral".

    scope is the text since the previous group (or clause start), so an intent
    word only governs the mentions that follow it, not ones earlier in the
    sentence. after is the text up to the next group, for completion stated
    afterwards ("BR1-BR3 done"), which wins because it's attached directly.
    """
    if _BREADTH_POST_COMPLETED_RE.match(after):
        return "completed"
    intents = list(_BREADTH_INTENT_RE.finditer(scope))
    if not intents:
        return "neutral"
    intent = intents[-1]
    status = "completed" if (intent.group("completed") or intent.group("excluded")) else "requested"
    if _BREADTH_NEGATION_RE.search(scope[:intent.start()]):
        # "haven't done BR2" is a request; "don't need BR4" is an exclusion.
        status = "requested" if status == "completed" else "completed"
    return status


def _detect_breadth_categories(text: str) -> set[int] | None:
    """
    Return requested or remaining breadth categories, or None without a category signal.

    Categories the student has finished or excluded are subtracted; with no
    explicit request, the answer is everything else ("I took BR1 and BR3, what's
    left?" -> {2, 4, 5}). An empty set means every category is done.
    """
    groups = _group_breadth_mentions(text, _find_breadth_mentions(text))
    if not groups:
        return None
    has_remaining_cue = _BREADTH_REMAINING_CUE_RE.search(text) is not None

    requested: set[int] = set()
    completed: set[int] = set()
    for index, (start, end, numbers) in enumerate(groups):
        # Scope intent to the current clause, so "done breadth 1; I need
        # breadth 2" doesn't let "done" leak into the second request.
        clause_start = max((m.end() for m in _BREADTH_CLAUSE_SPLIT_RE.finditer(text, 0, start)), default=0)
        previous_end = groups[index - 1][1] if index else 0
        scope = text[max(clause_start, previous_end):start]
        next_start = groups[index + 1][0] if index + 1 < len(groups) else len(text)
        after = _BREADTH_CLAUSE_SPLIT_RE.split(text[end:next_start], maxsplit=1)[0]

        status = _classify_breadth_group(scope, after)
        if status == "neutral":
            # No intent word at all: a plain request, unless the message asks
            # what's left, in which case the named categories are the done ones.
            status = "completed" if has_remaining_cue else "requested"
        (completed if status == "completed" else requested).update(numbers)

    if requested:
        return requested - completed
    return set(BREADTH_CATEGORIES) - completed


def _get_breadth_numbers(course: "Course") -> set[int]:
    """
    Pulls the category number off the end of each raw breadth string, e.g.
    "(2)" from "Thought, Belief and Behaviour (2)". Placeholder values like
    "None" have no number and just come back as an empty set, which
    naturally excludes them from any breadth filter — no extra handling needed.
    """
    numbers: set[int] = set()
    for raw in course.get_breadth():
        m = _BREADTH_TRAILING_NUM_RE.search(raw)
        if m:
            numbers.add(int(m.group(1)))
    return numbers


def _filter_by_breadth(course_list: list["Course"], categories: set[int]) -> list["Course"]:
    """
    Keeps only courses tagged with at least one of the requested categories.

    Uses OR instead of AND since each course here only carries one breadth
    tag — requiring a match on every requested category would return nothing.
    """
    return [c for c in course_list if _get_breadth_numbers(c) & categories]


def _strip_breadth_phrases(text: str) -> str:
    """
    Removes the word "breadth" from the query before it reaches the embedding
    model, since the filter above already handles that intent and leaving it
    in would just pull the search toward courses that happen to mention it.

    Unlike year phrases, the trailing digit is left in place — stripping a
    bare number safely (without also eating nearby words) isn't worth the risk.
    """
    return re.sub(r"\s+", " ", _BREADTH_KEYWORD_RE.sub("", text)).strip()


# ── "No prerequisites" detection and filtering ────────────────────────────
# The calendar leaves the prerequisite line out entirely when a course has
# none, so a blank field means "none", not "unknown". 846 courses qualify.
_PREREQ_WORD = r"pre[\s\-]?req(?:uisite)?s?"
_NO_PREREQ_RE = re.compile(
    rf"\b(?:no|zero|without(?:\s+any)?)\s+{_PREREQ_WORD}\b"
    rf"|\b{_PREREQ_WORD}[\s\-]free\b"
    rf"|\b(?:do(?:es)?n['’]?t|do(?:es)?\s+not)\s+(?:have|need|require)\s+(?:any\s+)?{_PREREQ_WORD}\b",
    re.IGNORECASE,
)
# Three checks decide whose prerequisites the phrase is about. They look only
# at the words touching the phrase, so an "I" elsewhere ("what can I take
# with no prereqs?") no longer blocks a real request.
# 1. Completion wording right after it is the student's record: "no prereqs done".
_STUDENT_STATE_AFTER_RE = re.compile(
    r"^\s*(?:done|completed|finished|taken|yet|so\s+far)\b", re.IGNORECASE
)
# 2. A preposition or relative clause right before it makes it a course
#    attribute: "with no prereqs", "that have no prereqs", "requiring no".
#    ("without" is part of the phrase itself, so it never needs this check.)
_COURSE_ATTRIBUTE_BEFORE_RE = re.compile(
    r"\b(?:with|(?:that|which)\s+(?:has|have|had|need|needs|require|requires)"
    r"|requiring|needing|having)\s*$",
    re.IGNORECASE,
)
# 3. Possession wording right before it is the student's state: "I have no",
#    "I've got no", "I don't have any" (the phrase then starts at "don't", so
#    only "I" is left before it), or "my <a few words> no prereqs".
_STUDENT_STATE_BEFORE_RE = re.compile(
    r"(?:\b(?:i|we)\s+(?:(?:still|currently|really|literally|basically)\s+)?(?:have|had|got)"
    r"|\b(?:i|we)['’]?ve(?:\s+got)?|\b(?:i|we)['’]?m\s+(?:at|with)"
    r"|\bmy\b[^.?!,;]{0,25}|\b(?:i|we))\s*$",
    re.IGNORECASE,
)


def _detect_no_prereqs(text: str, named_codes: Collection[str] = ()) -> bool:
    """
    True when the student asks for courses that have no prerequisites.

    A message that names a course ("can I take CSC263 without prereqs?") is
    a waiver question about that course, so callers pass the codes they found
    and any code turns detection off. Otherwise each phrase is checked in the
    order above; the after-check wins because "with no prereqs done" still
    describes a transcript, and a wrong filter hides courses the student can take.
    """
    if named_codes:
        return False
    for match in _NO_PREREQ_RE.finditer(text):
        before, after = text[:match.start()], text[match.end():]
        if _STUDENT_STATE_AFTER_RE.match(after):
            continue
        if _COURSE_ATTRIBUTE_BEFORE_RE.search(before) or not _STUDENT_STATE_BEFORE_RE.search(before):
            return True
    return False


def _strip_no_prereq_phrases(text: str) -> str:
    """
    Remove "no prerequisites" wording before embedding, like the breadth and
    year strips: the filter already captured it, and the word "prerequisites"
    left in the query pulls toward courses whose text talks about prereqs.
    """
    return re.sub(r"\s+", " ", _NO_PREREQ_RE.sub("", text)).strip()


def _filter_no_prereqs(course_list: list["Course"]) -> list["Course"]:
    """Keep courses whose prerequisite field is blank (= none, see above)."""
    return [c for c in course_list if not c.get_prerequisites().strip()]


# Term names a caller may pass, mapped to get_terms_offered()'s labels. UofT
# writes the Winter term as "S" in course sections, so both letters are accepted.
_TERM_ALIASES = {
    "fall": "Fall", "f": "Fall",
    "winter": "Winter", "w": "Winter", "s": "Winter", "spring": "Winter",
    "summer": "Summer",
}


def _filter_by_term(course_list: list["Course"], term: str) -> list["Course"]:
    """
    Keep courses offered in the given term. Raises ValueError on an unknown
    term, so a tool call with a bad argument fails loudly instead of quietly
    returning nothing.
    """
    label = _TERM_ALIASES.get(term.strip().lower())
    if label is None:
        raise ValueError(f"Unknown term {term!r}; use Fall, Winter or Summer.")
    return [c for c in course_list if label in c.get_terms_offered()]


# ── Difficulty ("easy"/"hard") signal detection ───────────────────────────
# course.difficulty already exists as an AI-scored 1-10 rating but was only
# ever used by the /recommend endpoint, never by chat search. Wiring it in
# here lets a query like "easy breadth 2 courses" actually act on "easy".
_EASY_RE = re.compile(
    r"\b(easy|easier|easiest|simple|beginner[\s\-]?friendly|low[\s\-]?difficulty|not[\s\-]?too[\s\-]?hard)\b",
    re.IGNORECASE,
)
_HARD_RE = re.compile(
    r"\b(hard|harder|hardest|difficult|challenging|advanced|rigorous|high[\s\-]?difficulty)\b",
    re.IGNORECASE,
)


def _detect_difficulty_bias(text: str) -> str | None:
    """
    Checks the message for words like "easy" or "hard" and returns whichever
    matched, or None if neither did. "Easy" is checked first, so on the rare
    message containing both, it wins toward the simpler suggestion.
    """
    if _EASY_RE.search(text):
        return "easy"
    if _HARD_RE.search(text):
        return "hard"
    return None


# Matches shorthand code lists students actually type, e.g. "MAT235/236" or
# "MAT235/236/237", where only the first code carries the subject letters and
# later "/nnn" segments implicitly reuse them. _COURSE_CODE_RE alone misses the
# bare "236" (no letters attached once the "/" breaks the token), so this
# captures the full first code plus any trailing bare-digit continuations to
# expand below. Kept separate from _COURSE_CODE_RE since that regex is shared
# with prerequisite-text parsing, where the calendar always spells codes out in full.
_COURSE_CODE_SHORTHAND_RE = re.compile(
    r'\b([A-Z]{2,4}\d{3}[HY]?\d?)((?:\s*/\s*\d{3}[HY]?\d?)+)?\b', re.IGNORECASE
)


def _find_courses_by_code(message: str, course_list: list["Course"]) -> list[tuple["Course", float]]:
    """
    Direct course-code lookup before any interest scoring runs.

    WHY this exists: interest extraction strips digits (re.findall(r"[a-z]+"...))
    so "MAT148" becomes just "mat", which substring-matches hundreds of unrelated
    courses ("cli-mat-e", "mat-hematics"). This step catches course-code patterns
    first and pins matched courses at max score so they always appear in the top N.
    """
    found: list[tuple["Course", float]] = []
    seen_codes: set[str] = set()

    queries: list[str] = []
    for m in _COURSE_CODE_SHORTHAND_RE.finditer(message):
        full_code, shorthand = m.group(1).upper(), m.group(2)
        queries.append(full_code)
        if shorthand:
            prefix = re.match(r'[A-Z]{2,4}', full_code).group()
            for bare in shorthand.split('/'):
                bare = bare.strip().upper()
                if bare:
                    queries.append(prefix + bare)

    for query in queries:
        for course in course_list:
            code = course.get_course_code().upper()
            # startswith so "MAT148" matches "MAT148H1", "MAT148H5", etc.
            if code.startswith(query) and code not in seen_codes:
                found.append((course, 10.0))
                seen_codes.add(code)
    return found

def _split_top_level(text: str, sep: str) -> list[str]:
    """
    Split `text` on `sep` characters that sit outside any parentheses.

    WHY not str.split(sep): a raw prerequisite string like
    "(STA237H1, STA238H1)/CSC108H1" has a comma INSIDE the parens meaning
    "both of these together", which is a different thing from a comma at the
    top level meaning "this clause, and separately, that clause". Plain
    str.split can't tell those apart. Tracking paren depth while scanning
    left-to-right lets us only split where `sep` is acting at the CURRENT
    nesting level -- a `sep` seen while depth > 0 belongs to whatever group
    is currently open, so it's left alone.
    """
    parts = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def parse_prerequisites(text: str) -> list[list[list[str]]]:
    """
    Parse a raw UofT prerequisite string into a nested AND/OR structure.

    UofT prerequisite text follows this grammar:
        prereqs := clause ("," clause)*      -- ALL clauses required (AND)
        clause  := option ("/" option)*      -- ANY ONE option satisfies (OR)
        option  := "(" code ("," code)* ")"  -- ALL codes in the pair required (AND)
                 | code                      -- a single course code

    Returns a list of clauses; each clause is a list of options (any one of
    which satisfies that clause); each option is a list of course codes that
    must ALL be completed together (length 1 for a plain code, length 2+ for
    a parenthesized AND-pair like "(STA237H1, STA238H1)").

    Example:
        "ECO220Y1/(STA237H1, STA238H1), CSC108H1/CSC148H1"
        -> [
             [["ECO220Y1"], ["STA237H1", "STA238H1"]],  # clause 1 (OR of 2 options)
             [["CSC108H1"], ["CSC148H1"]],               # clause 2 (OR of 2 options)
           ]
        meaning: (ECO220Y1 OR (STA237H1 AND STA238H1)) AND (CSC108H1 OR CSC148H1)
    """
    if not text or not text.strip():
        return []
    return [clause for clause in (_parse_clause(c) for c in _split_top_level(text, ",")) if clause]


def _parse_clause(text: str) -> list[list[str]]:
    """
    Parse one AND-clause into its OR-options: split on "/" and parse each
    piece with _parse_option, which recurses back into _parse_clause if that
    piece turns out to be a parenthesized group. This mutual recursion is
    what lets the grammar handle nesting in general, even though real UofT
    prerequisite text never goes more than one paren deep in practice.
    """
    options = [_parse_option(opt.strip()) for opt in _split_top_level(text, "/")]
    return [opt for opt in options if opt]


def _parse_option(text: str) -> list[str]:
    """
    Parse a single OR-option into the course code(s) it requires.

    Recursive case: "(...)" -- e.g. "(STA237H1, STA238H1)" -- is a
    parenthesized AND-group. Strip the brackets and recurse through
    _parse_clause on the inside (the same comma/slash grammar applies inside
    parens as at the top level), then flatten every code that comes back:
    everything inside an AND-group must hold at once, so how it was grouped
    internally no longer matters once we're returning to the caller.

    Base case: no parens left, so pull out whatever course code(s) are here
    with the shared _COURSE_CODE_RE.
    """
    if text.startswith("(") and text.endswith(")"):
        nested = _parse_clause(text[1:-1])
        return [code for option in nested for code in option]
    return _COURSE_CODE_RE.findall(text)

# Course kinds the keyword fallback hides unless the student asks for them.
# Without embeddings, ties are broken by "no prereqs, low level", which is
# exactly where restricted bridging courses, first-year seminars and
# independent-study shells sit, so they crowded out normal recommendations.
_SPECIAL_COURSE_KINDS: tuple[tuple[re.Pattern, re.Pattern], ...] = (
    # (how to recognise the course, what in the message means "I want these")
    (re.compile(r"^ABP"), re.compile(r"\babp|\bbridging\b", re.IGNORECASE)),
    (re.compile(r"^[A-Z]{3}19\d"), re.compile(r"\bseminars?\b|\b19\d\b|\b19x\b", re.IGNORECASE)),
)
_INDEPENDENT_STUDY_NAME_RE = re.compile(
    r"research\s+opportunit|rsch\s+opportunity|\bindependent\s+(?:stud|research|reading|project)"
    r"|\bindividual\s+(?:stud|research|reading|project)|\bsupervised\s+(?:stud|research|reading)"
    r"|\bdirected\s+(?:stud|research|reading)|\bresearch\s+projects?\b|\bspecial\s+project"
    r"|\bsenior\s+essay|\bthesis\b|^project\s+in\b|\bsummer\s+research|\bresearch\s+experience",
    re.IGNORECASE,
)
_INDEPENDENT_STUDY_REQUEST_RE = re.compile(
    r"\bresearch|\bindependent|\bthesis|\bproject|\brop\b|\bsupervis|\breading\s+course",
    re.IGNORECASE,
)

# Words that appear in most course questions but say nothing about topic, so
# they're dropped before keyword matching ("courses", "easy", "level"...).
_KEYWORD_NOISE = frozenset({
    "course", "courses", "class", "classes", "level", "levels", "year", "years", "yr",
    "breadth", "category", "categories", "requirement", "requirements", "easy", "easier",
    "hard", "harder", "good", "best", "fun", "interesting", "program", "programs",
    "credit", "credits", "semester", "term", "fall", "winter", "summer", "prereq", "prereqs",
    "prerequisite", "prerequisites", "major", "minor", "specialist", "student", "students",
    "first", "second", "third", "fourth", "options", "option", "something", "stuff", "things",
    "done", "took", "taken", "left", "remaining", "still", "already", "should", "next",
})


def _is_hidden_by_default(course: "Course", message: str) -> bool:
    """True for course kinds the fallback skips unless the message asks for them."""
    code = course.get_course_code()
    for course_pattern, request_pattern in _SPECIAL_COURSE_KINDS:
        if course_pattern.match(code) and not request_pattern.search(message):
            return True
    return bool(
        _INDEPENDENT_STUDY_NAME_RE.search(course.get_name())
        and not _INDEPENDENT_STUDY_REQUEST_RE.search(message)
    )


def _keyword_terms(message: str) -> list[str]:
    """Known interest vocabulary plus the message's own content words (4+ letters)."""
    terms = _extract_interests_from_text(message)
    for token in _strip_filler(message).split():
        if len(token) >= 4 and token.isalpha() and token not in _KEYWORD_NOISE and token not in terms:
            terms.append(token)
    return terms


def _keyword_rank(
    message: str, pool: list["Course"], top_n: int, *, require_match: bool = False
) -> list[tuple["Course", float]]:
    """
    Rank a pool without embeddings, for when Voyage is unavailable.

    Topic keyword overlap comes first; ties go to courses without prerequisites,
    then lower year levels, then lower difficulty, so "breadth 2 courses"
    surfaces accessible options. require_match drops zero-overlap courses:
    for an unfiltered query a zero score says nothing, so returning the
    catalog's "easiest" courses would just be noise.
    """
    terms = _keyword_terms(message)
    scored = [
        (course, _interest_score(course, terms))
        for course in pool
        if not _is_hidden_by_default(course, message)
    ]
    if require_match:
        scored = [(course, score) for course, score in scored if score > 0]

    def _sort_key(entry: tuple["Course", float]) -> tuple:
        course, score = entry
        has_prereqs = bool(course.get_prerequisites())
        level = _get_course_year(course.get_course_code()) or 9
        return (-score, has_prereqs, level, course.difficulty, course.get_course_code())

    ranked = sorted(scored, key=_sort_key)[:top_n]
    # Scale the 0–10 interest score into the 0–1 range cosine scores live in,
    # so callers that log or compare scores see a consistent shape.
    return [(course, score / 10.0) for course, score in ranked]


# Chat words that look like content to the stop-word list but say nothing
# about a subject ("any good courses please?", "ideas?").
_TOPIC_NOISE = _KEYWORD_NOISE | frozenset({
    "im", "ive", "id", "ok", "okay", "hi", "hey", "thanks", "thank", "pls", "plz",
    "anything", "ideas", "idea", "suggestions", "recommendations", "great", "nice",
    "cool", "worth", "offered", "available", "elective", "electives", "university",
})


def _query_has_topic(query: str) -> bool:
    """
    True when the search text still names a subject after filter words are stripped.

    Checked per word (any length of 2+, so "law" or "art" counts), unlike
    _keyword_terms, which skips words under 4 letters because short ones
    make poor substring matches. Digits never count: "3 course" is what
    "a B3 course" leaves behind, and it is not a topic.
    """
    words = re.findall(r"[a-z]+", query.lower())
    return any(
        len(word) >= 2 and word not in _STOP_WORDS and word not in _TOPIC_NOISE
        for word in words
    )


def _prereq_citation_counts(course_list: list["Course"]) -> dict[str, int]:
    """
    How many courses list each code in their prerequisites.

    A rough "how foundational is this?" signal: ECO101H1 and SOC100H1 open
    up dozens of later courses, while a niche college seminar opens none.
    """
    counts: dict[str, int] = {}
    for course in course_list:
        for code in {raw.upper() for raw in _COURSE_CODE_RE.findall(course.get_prerequisites())}:
            counts[code] = counts.get(code, 0) + 1
    return counts


def _rank_without_topic(
    pool: list["Course"],
    course_list: list["Course"],
    top_n: int,
    difficulty_bias: str | None,
) -> list[tuple["Course", float]]:
    """
    Order a filtered pool when the query names no subject, e.g. "a B3 course
    with no prerequisites". An embedding of "3 course" ranks almost at random,
    so a fixed order that favours accessible, foundational courses is better.

    Sort keys, in order: lower year level; no prerequisites before some;
    half-year (H) before full-year (Y); more courses citing it as a prerequisite
    (the standard intro courses); lower difficulty + workload (higher if
    the student asked for "hard"); then code, so the order is stable.
    Scores are 0.0 since there is no similarity to report.
    """
    citations = _prereq_citation_counts(course_list)
    effort_sign = -1 if difficulty_bias == "hard" else 1

    def _sort_key(course: "Course") -> tuple:
        code = course.get_course_code()
        return (
            _get_course_year(code) or 9,
            bool(course.get_prerequisites().strip()),
            code[6:7] == "Y",
            -citations.get(code, 0),
            effort_sign * (course.difficulty + course.workload),
            code,
        )

    return [(course, 0.0) for course in sorted(pool, key=_sort_key)[:top_n]]


def _hidden_codes(course_list: list["Course"], request_text: str) -> set[str]:
    """
    Codes of course kinds hidden unless asked for (see _is_hidden_by_default).

    Kept as its own set, apart from the filter pool, because the fallback
    treats "no filter" (None) differently from "filtered pool"; folding the
    hidden courses into the pool would make every search look filtered.
    """
    return {c.get_course_code() for c in course_list if _is_hidden_by_default(c, request_text)}


def search_courses(
    query: str,
    course_list: list["Course"],
    top_n: int = 10,
    *,
    year: int | None = None,
    breadth_categories: set[int] | None = None,
    no_prereqs: bool = False,
    term: str | None = None,
    difficulty_bias: str | None = None,
    exclude_codes: Collection[str] = (),
    request_text: str | None = None,
) -> list[tuple["Course", float]]:
    """
    Filter the catalog, then rank what's left by relevance to the query.

    This is the reusable core: search_by_message calls it after reading
    filters out of a chat message, and the advisor's search tool can call it
    directly with filters it already has. query should be the cleaned search
    text; request_text is the student's own wording, used to decide whether
    they asked for normally hidden kinds (research shells, seminars).

    Filters combine with AND (a course must pass every active one), but
    several breadth numbers combine with OR. Filtering happens before the
    embedding search, so a narrow correct match is never crowded out by an
    off-topic course with a higher similarity score.
    """
    from embeddings import semantic_search  # local import avoids circular dependency at module load

    request_text = request_text if request_text is not None else query
    # An empty breadth set means "every category is done", which is no filter
    # at all, not a filter that matches nothing.
    if not breadth_categories:
        breadth_categories = None

    # None = no filter active. Only build a pool when some filter narrows it.
    pool: list["Course"] | None = None
    if year is not None:
        pool = _filter_by_year(course_list, year)
    if breadth_categories is not None:
        pool = _filter_by_breadth(pool if pool is not None else course_list, breadth_categories)
    if no_prereqs:
        pool = _filter_no_prereqs(pool if pool is not None else course_list)
    if term is not None:
        pool = _filter_by_term(pool if pool is not None else course_list, term)
    allowed_codes = {c.get_course_code() for c in pool} if pool is not None else None

    # Courses the caller already shows (e.g. exact code hits) plus hidden kinds.
    excluded_codes = set(exclude_codes) | _hidden_codes(course_list, request_text)

    # A filtered pool with no topic to match: rank it in a fixed order and
    # skip Voyage, which would only embed leftovers like "3 course". Without
    # any filter we keep the embedding path, since a fixed order would return
    # the same intro courses for every vague message ("any courses?").
    if pool is not None and not _query_has_topic(query):
        visible = [c for c in pool if c.get_course_code() not in excluded_codes]
        return _rank_without_topic(visible, course_list, top_n, difficulty_bias)

    # Fetch extra candidates when re-ranking by difficulty, so there's room to
    # reorder; otherwise the re-rank could only shuffle the same few results.
    fetch_n = top_n * 3 if difficulty_bias else top_n

    code_to_course = {c.get_course_code(): c for c in course_list}
    candidates: list[tuple["Course", float]] = []
    try:
        for code, score in semantic_search(
            query,
            top_n=fetch_n,
            allowed_codes=allowed_codes,
            excluded_codes=excluded_codes,
        ):
            if code in code_to_course:
                candidates.append((code_to_course[code], score))
    except (voyageai.error.VoyageError, FileNotFoundError):
        # A Voyage outage/timeout, or the embedding index isn't built. Rank
        # locally by keywords instead of dropping all context. A filtered
        # pool is trustworthy even with zero keyword overlap; across the
        # whole catalog only real keyword matches are kept (require_match).
        source = pool if pool is not None else course_list
        fallback_pool = [c for c in source if c.get_course_code() not in excluded_codes]
        candidates = _keyword_rank(request_text, fallback_pool, fetch_n, require_match=pool is None)

    if difficulty_bias is not None:
        # Blend similarity and difficulty (70/30) instead of sorting by
        # difficulty alone, so topic relevance still dominates the order.
        # A pure difficulty sort could return the catalog's single easiest
        # course even if it's a weak topical fit compared to the rest.
        def _blended(entry: tuple["Course", float]) -> float:
            course, sim = entry
            norm_difficulty = (course.difficulty - DIFFICULTY_MIN) / (DIFFICULTY_MAX - DIFFICULTY_MIN)  # 0=easiest, 1=hardest
            difficulty_component = (1 - norm_difficulty) if difficulty_bias == "easy" else norm_difficulty
            return 0.7 * sim + 0.3 * difficulty_component

        candidates.sort(key=_blended, reverse=True)

    # Keep the original similarity score in the result — the blend above
    # only decides ORDER, callers never see the blended value itself.
    return candidates[:top_n]


def search_by_message(
    message: str,
    course_list: list["Course"],
    top_n: int = 5,
    *,
    detect_filters: bool = True,
    year: int | None = None,
    breadth_categories: set[int] | None = None,
    no_prereqs: bool = False,
) -> list[tuple["Course", float]]:
    """
    Finds the most relevant courses for a free-text chat message.

    Pipeline: exact course-code matches win immediately; year, breadth and
    "no prerequisites" are read from the raw message; their wording is
    stripped along with filler words and the query is expanded with
    synonyms; then search_courses filters and ranks the rest, re-ordered if
    the student asked for "easy" or "hard" courses.

    This function only turns a message into search_courses arguments, so the
    chat path and the advisor's search tool share one filter/rank pipeline.
    """
    # Step 1: exact course-code lookup — highest priority, no semantic needed
    code_hits = _find_courses_by_code(message, course_list)
    code_hit_codes = {c.get_course_code() for c, _ in code_hits}

    remaining = top_n - len(code_hits)
    if remaining <= 0:
        return code_hits

    # Detect filters on the raw message before any stripping runs, since
    # stripping would remove the exact phrases these look for.
    # detect_filters=False lets query_guard pass filters it already checked,
    # so the guard and the search can never disagree about what was asked.
    if detect_filters:
        year = _detect_year_level(message)
        breadth_categories = _detect_breadth_categories(message)
        no_prereqs = _detect_no_prereqs(message, code_hit_codes)
    if not breadth_categories:
        breadth_categories = None

    # Strip filter wording first, on the raw text: _strip_filler lowercases,
    # and the "B3" label only matches a capital B.
    semantic_query = message
    if breadth_categories is not None:
        semantic_query = _strip_breadth_phrases(semantic_query)
    if no_prereqs:
        semantic_query = _strip_no_prereq_phrases(semantic_query)
    semantic_query = _strip_filler(semantic_query)
    # Remove the year phrase now that it's captured as a filter — leaving
    # it in would attract courses that just mention "first year" in text.
    if year is not None:
        semantic_query = _strip_year_phrases(semantic_query)
    semantic_query = _expand_query(semantic_query)

    semantic_hits = search_courses(
        semantic_query,
        course_list,
        remaining,
        year=year,
        breadth_categories=breadth_categories,
        no_prereqs=no_prereqs,
        difficulty_bias=_detect_difficulty_bias(message),
        exclude_codes=code_hit_codes,
        request_text=message,
    )
    return code_hits + semantic_hits
