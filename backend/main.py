# Remember to call venv/Scripts/activate to get here
# Also run uvicorn main:app --reload --port 8000
import logging
import os
from dotenv import load_dotenv
import anthropic
import voyageai
from fastapi import FastAPI, Header, HTTPException, Request
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from scoring import recommend_courses, explain, explain_structured, search_by_message, courses as course_catalog, BREADTH_CATEGORIES, _COURSE_CODE_RE
from chat_db import init_db, create_session, list_sessions, get_messages, save_exchange, session_belongs_to
from reviews_db import init_reviews_db, save_review, get_reviews
from program_data import search_programs_by_message, load_programs, Program
from query_guard import CheckedQuery, QueryGuard

# Load ANTHROPIC_API_KEY from .env so we never hardcode secrets in source.
load_dotenv()
claude_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Module-level logger — WHY not print(): logging lets us control verbosity via
# the LOG_LEVEL env var (already in .env.example) and routes messages through
# stderr with timestamps/levels, without pulling in a whole logging framework.
# This is stdlib-only, so it doesn't count as a new dependency.
logger = logging.getLogger(__name__)

# Limiter uses the client's IP address as the rate-limit key so each unique
# visitor gets their own independent counter.  get_remote_address reads from
# the X-Forwarded-For header (if present) then falls back to request.client.host,
# which is the right behaviour both locally and behind a reverse proxy.
limiter = Limiter(key_func=get_remote_address)

# FastAPI() — note the parentheses. Without them `app` would be the class itself,
# not an instance, so every method call below would crash at startup.
app = FastAPI()

# Attach the limiter to app.state so slowapi's decorator can find it at request time.
# WHY app.state and not a global: Starlette's state bag is the idiomatic place to
# store per-application singletons that middleware and decorators need to reach.
app.state.limiter = limiter

# Register slowapi's built-in 429 handler.  Without this, exceeding the limit would
# raise an unhandled RateLimitExceeded exception and return a 500 instead of a 429.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# WHY call init_db() here instead of in a startup event:
#     FastAPI startup events run after the app object is constructed but
#     before the first request — same timing as calling it right here, but
#     this placement is simpler and immediately obvious.  The function uses
#     CREATE TABLE IF NOT EXISTS so it is safe to call on every restart
#     without wiping data or raising errors.
init_db()
init_reviews_db()  # idempotent — creates course_reviews table if missing

# Load program catalog once at startup — 169 programs, negligible memory.
# try/except so the server starts even if programs.json is somehow missing;
# _build_program_context() degrades gracefully when program_catalog is empty.
try:
    program_catalog = load_programs()
except FileNotFoundError:
    program_catalog = []

# Warm the embedding indices (both .npy files) at startup instead of leaving
# them lazy, so a broken Voyage API key or missing index file surfaces at
# deploy time — before Railway's health check passes and routes real traffic —
# instead of on some unlucky user's first chat message.
# WHY catch VoyageError here too (not just FileNotFoundError): a Voyage outage
# or misconfigured VOYAGE_API_KEY would otherwise raise past this and crash
# the whole app at import time. /chat already degrades gracefully when course/
# program context can't be built (see _build_course_context/_build_program_context),
# so a warmup failure should behave the same way: start without it, not crash.
try:
    from embeddings import semantic_search, program_semantic_search
    semantic_search("warmup", top_n=1)
    program_semantic_search("warmup", top_n=1)
except (FileNotFoundError, voyageai.error.VoyageError):
    pass  # embeddings not built yet, or Voyage unreachable — degrade gracefully

# CORSMiddleware lets the browser make requests from the frontend's origin to
# this API. Without it, browsers block all cross-origin requests before they
# even reach our route handlers.
# WHY read from CORS_ORIGINS instead of hardcoding: .env.example has always
# documented this variable, but nothing actually read it — the origin was
# hardcoded to the Vite dev server, which would silently break every request
# once the frontend moves to a real domain (e.g. Vercel) and the backend
# moves to a real domain (e.g. Railway). Comma-separated so both a Vercel
# production domain and preview-deploy domains can be listed at once.
# WHY a specific origin (or list) instead of "*":
#   The CORS spec forbids combining allow_origins=["*"] with
#   allow_credentials=True — browsers reject the response entirely.
#   Listing exact origins fixes that, and is also safer because it won't
#   accidentally expose the API to every website on the internet.
cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Builds the breadth category list Claude sees from the same dict scoring.py
# filters against, so the two can never drift apart — one source of truth
# instead of hardcoding the category names twice.
_BREADTH_REFERENCE = "\n".join(f"  {n}. {name}" for n, name in sorted(BREADTH_CATEGORIES.items()))

# The advisor system prompt is injected on every request rather than stored
# per-session because we're stateless for now. It gives Claude the context it
# needs to answer as a UofT academic advisor instead of a generic assistant.
ADVISOR_SYSTEM_PROMPT = """You are a friendly, knowledgeable academic advisor for the University of Toronto. \
Help students with course selection, program requirements, career direction, and academic planning. \
Be concise and encouraging, and actually answer the question the student asked.

You draw on two different kinds of knowledge, and the rules differ for each:

1. GROUNDED FACTS (strict) — Any specific UofT claim must come only from this
   prompt (the BREADTH RULES section below) or the course/program context
   provided below the conversation: course codes, what a specific course
   covers, prerequisites, corequisites, exclusions, breadth categories, terms a
   course runs in, and program/degree requirements. Never invent or guess a
   course code or a prerequisite, and never state one from memory. If the context
   doesn't contain a course that fits, describe the *kind* of course the student
   should look for (e.g. "an intro linear algebra course") instead of inventing a
   code, and point them to the Academic Calendar to confirm the exact offering.
   When two courses in the context are genuinely similar, never describe one's
   prerequisites, corequisites, exclusions, or requirements as "similar to" or
   "the same as" the other — each course's own data must be quoted or
   paraphrased from its own entry in the context, even if that means repeating
   near-identical text.

2. GENERAL ADVISING KNOWLEDGE (free) — Use your own knowledge freely for
   everything that isn't a specific UofT fact: how a field or career works, what
   skills it needs, and the sensible order to learn them. This is what makes you a
   good advisor, so lean into it.

For career or topic questions like "what should I take to get into machine
learning?", combine the two: use your general knowledge to lay out the learning
path (foundations first, then the concepts that build on them), and use the
provided course context to fill that path with real UofT course codes. Recommend
concrete courses from the context whenever they fit, and mention prerequisites so
the student knows what a course depends on.

The Academic Calendar (https://artsci.calendar.utoronto.ca/) is a supplement for
verifying specifics like enrolment rules or the latest offering — suggest it to
confirm details, never as a reason to avoid answering.

BREADTH CATEGORIES — the 5 official Arts & Science breadth requirements are:
{breadth_reference}
A course's own breadth string in the context below may be worded slightly
differently (capitalization, minor phrasing) — use this table to name the
category correctly regardless.

BREADTH RULES (HBA/HBSc, from the Arts & Science Calendar — state these freely):
- The requirement is met in one of two ways: (a) at least 1.0 credit in each of
  any 4 of the 5 categories, or (b) at least 1.0 credit in each of any 3
  categories plus at least 0.5 credit in each of the other 2.
- A half-credit course (H, 0.5) counts 0.5 toward ONE category only, even if it
  lists two categories — the student picks which.
- A full-credit course (Y, 1.0) counts either 1.0 toward one category, or 0.5
  toward each of two different categories.
- Courses with no breadth listed ("none listed") don't count toward breadth.
- Courses taken for a Specialist/Major/Minor also count toward breadth.
When a student asks you to sort courses into breadth categories, assign each
course using its Breadth line in the context, show the credit total per
category, and say which option (a or b) they've met or what's still missing.
If a course the student names isn't in the context, say you don't have its
breadth data rather than guessing.

FORMATTING — when listing multiple courses, always put real content on the
same line as the bullet marker; never emit a bullet with nothing after it.
Each bullet should name the course code and give at least one concrete reason
it fits. If no course in the context actually matches what was asked, say so
in a sentence instead of producing an empty or placeholder bullet.""".format(breadth_reference=_BREADTH_REFERENCE)


class ChatMessage(BaseModel):
    # "user" or "assistant" — mirrors the Anthropic messages API roles exactly
    role: str
    content: str


class ChatRequest(BaseModel):
    # Capped so one pasted essay can't run up Claude/Voyage cost; FastAPI turns
    # an overlong message into a 422 whose detail the frontend shows verbatim.
    message: str = Field(..., max_length=4000)
    # history lets the frontend send the previous turns so Claude has context
    # for multi-turn conversations without us needing a server-side session store.
    history: list[ChatMessage] = []
    # session_id is optional — when provided, the server persists the exchange
    # to SQLite so conversations survive page reloads and browser closes.
    session_id: int | None = None
    # Set when the user edited a previously-sent message rather than typing a
    # new one. When present (and session_id is too), we delete this message
    # and everything after it before saving the edited version + new reply,
    # so the conversation doesn't fork into two branches in the DB.
    edit_message_id: int | None = None


class ChatResponse(BaseModel):
    response: str
    # IDs of the newly-saved rows, so the frontend can attach them to its
    # local message objects — needed so a message can be edited again later
    # (save_exchange's delete_from_id requires a real DB id, not an array index).
    user_message_id: int | None = None
    assistant_message_id: int | None = None


# How many semantic-search courses to inject as context per message.
# WHY 12 (raised from 5): career/topic questions like "what should I take to
# get into ML?" need a *sequence* of courses (intro programming → data
# structures → linear algebra → stats → ML), which 5 hits can't cover. Twelve
# courses at ~350 chars of description+fields each is still a small fraction of
# the context window, so the token cost is negligible next to the qualizzty gain.
_COURSE_CONTEXT_TOP_N = 10

# Cap on how much of each course description we inject. Full descriptions run
# 500–1500+ chars; at 12 courses that would bloat the prompt for little gain.
# ~280 chars is enough for Claude to understand what a course is about.
_DESCRIPTION_CHAR_BUDGET = 280


def _truncate_description(text: str, limit: int = _DESCRIPTION_CHAR_BUDGET) -> str:
    """
    Shorten a course description to roughly `limit` chars, cutting at a word
    boundary and appending an ellipsis.

    WHY cut at a word boundary rather than a hard slice:
        A hard text[:280] can end mid-word ("...introduc") which reads as broken
        data. Backing up to the last space keeps the fragment clean. We only back
        up if a space exists reasonably far in, so a single very long token
        doesn't collapse the whole string to empty.
    """
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    last_space = cut.rfind(" ")
    # Only trim to the last space if it's not too close to the start, otherwise
    # keep the hard cut (avoids returning almost nothing for space-poor text).
    if last_space > limit * 0.5:
        cut = cut[:last_space]
    return cut.rstrip() + "…"


# How far back (in messages, not exchanges) to look for course codes, and the
# max codes to re-inject. Bounded so a long chat can't flood the prompt with
# every course ever mentioned — recent turns are what follow-ups refer to.
_HISTORY_LOOKBACK_MESSAGES = 6
_HISTORY_MAX_CODES = 15

# Sorted once at startup so prefix lookups ("CSC108" -> "CSC108H1") don't
# rebuild the code list on every request.
_CATALOG_CODES: list[str] = sorted(c.get_course_code() for c in course_catalog)

# Checks each message (code spelling, unknown codes, breadth/year filters)
# before retrieval runs. Built once so its catalog indexes aren't rebuilt per request.
query_guard = QueryGuard(course_catalog)


def _codes_from_history(history: list[ChatMessage]) -> set[str]:
    """
    Collect catalog course codes mentioned in the last few chat turns.

    Students and Claude often write short codes ("CSC108"), but the catalog is
    keyed by full codes ("CSC108H1"), so short codes are expanded by prefix
    instead of requiring an exact match. Newest turns are scanned first so the
    cap keeps the courses a follow-up most likely refers to.
    """
    found: list[str] = []
    for msg in reversed(history[-_HISTORY_LOOKBACK_MESSAGES:]):
        for raw in _COURSE_CODE_RE.findall(msg.content):
            code = raw.upper()
            matches = [c for c in _CATALOG_CODES if c.startswith(code)]
            for match in matches:
                if match not in found:
                    found.append(match)
            if len(found) >= _HISTORY_MAX_CODES:
                return set(found[:_HISTORY_MAX_CODES])
    return set(found)


def _build_course_context(
    message: str,
    extra_codes: set[str] | None = None,
    checked: CheckedQuery | None = None,
) -> str:
    """
    Searches the course catalog for courses relevant to the user's message
    and formats them into a context block appended to the system prompt.

    Injected per-message instead of at startup, since sending the full
    3000+ course catalog on every request would waste most of the context
    window — filtering to just the top few keeps the prompt small but grounded.

    Each course includes its description, breadth, and terms (not just code
    and name), since the advisor can only make claims from this context — a
    bare code+name wouldn't give Claude enough to explain why a course fits.

    Difficulty and workload are included too, since without them a query
    like "what are easy courses" gave Claude no real data to answer from and
    it had to guess.

    extra_codes exists because semantic search alone can miss half of an
    OR-pair prerequisite (like "CSC236H1 OR CSC240H1") that a matched program
    mentions — it lets the caller force specific codes into context regardless of score.

    Returns an empty string when nothing's relevant, so the system prompt
    stays clean for messages that aren't about courses.
    """
    # Degrade to no course context on a Voyage failure (outage, rate limit,
    # bad key) rather than letting it crash the request — same rule as a
    # missing embedding index (see _build_program_context below).
    #
    # When the query guard already checked the message, search on its
    # normalized text and its verified filters — otherwise search would
    # re-detect from the raw text and could disagree with what the guard told Claude.
    try:
        if checked is not None:
            relevant = search_by_message(
                checked.search_text,
                course_catalog,
                top_n=_COURSE_CONTEXT_TOP_N,
                detect_filters=False,
                year=checked.year,
                breadth_categories=checked.breadth_categories,
            )
        else:
            relevant = search_by_message(message, course_catalog, top_n=_COURSE_CONTEXT_TOP_N)
    except (voyageai.error.VoyageError, FileNotFoundError):
        return ""
    seen_codes = {course.get_course_code() for course, _ in relevant}

    # Exact lookup for any extra codes not already covered by semantic search.
    # O(1) code -> Course map, same pattern already used in scoring.py.
    if extra_codes:
        code_to_course = {c.get_course_code(): c for c in course_catalog}
        for code in extra_codes:
            if code not in seen_codes and code in code_to_course:
                relevant.append((code_to_course[code], 0.0))
                seen_codes.add(code)

    if not relevant:
        return ""

    lines = [
        "Relevant UofT courses for this query, including courses mentioned earlier "
        "in this conversation. Use these to ground any specific course claim — do "
        "not cite course codes that are not listed here:",
    ]
    for course, score in relevant:
        # Prerequisite text is injected verbatim. It often encodes OR-choices
        # ("CSC236H1/CSC240H1") and grouped requirements — collapsing or
        # "simplifying" that would misrepresent what the student actually needs,
        # so we never reformat it.
        prereqs = course.get_prerequisites() or "none"
        breadth = "; ".join(course.get_breadth()) or "none listed"
        terms = ", ".join(course.get_terms_offered()) or "not listed"
        description = _truncate_description(course.get_description()) or "(no description available)"
        # One labelled block per course. Explicit field labels (rather than a
        # dense one-liner) make it unambiguous to Claude which text is the
        # prereq vs. the breadth category vs. the description.
        lines.append(
            f"\n- {course.get_course_code()} — {course.get_name()} "
            f"({course.get_credits()} credit)\n"
            f"  Description: {description}\n"
            f"  Prerequisites: {prereqs}\n"
            f"  Breadth: {breadth}\n"
            f"  Terms offered: {terms}\n"
            f"  Difficulty: {course.difficulty}/10, Workload: {course.workload}/10 "
            f"(AI-estimated; 1 = easiest/lightest, 10 = hardest/heaviest)"
        )
    return "\n".join(lines)


def _build_program_context(message: str) -> tuple[str, list[Program]]:
    """
    Search the program catalog for programs relevant to the user's message and
    format them as a context block to append to the system prompt.

    WHY top_n=2 instead of 5 (as for courses):
        Each program entry includes formatted_requirements — year sections, groups,
        and administrative notes — which is several times larger than a single
        course line. Two programs already provides substantial context without
        crowding out the course context block.

    WHY this now also returns the matched Program objects (not just the
    string): the caller needs them to look up year-scoped course codes (see
    Program.get_course_codes_for_year in program_data.py) so it can widen the
    course context with the exact courses these programs reference for the
    year the student asked about. Checked with grep that _build_program_context
    has no other callers, so widening the return type here is safe.

    Returns ("", []) when no programs are relevant, the catalog is empty,
    the program embedding index hasn't been built yet (FileNotFoundError), or
    Voyage itself fails (VoyageError) — so the server degrades gracefully in
    all cases instead of a broken embedding call crashing the whole request.
    """
    if not program_catalog:
        return "", []
    try:
        relevant = search_programs_by_message(message, program_catalog, top_n=2)
    except (FileNotFoundError, voyageai.error.VoyageError):
        # program_embeddings.npy not built yet, or Voyage unreachable — degrade silently
        return "", []
    if not relevant:
        return "", []

    lines = ["Relevant UofT programs for this query (use these to inform your answer):"]
    matched_programs = []
    for prog, score in relevant:
        is_limited = "limited enrolment" in prog.enrolment_general.lower()
        enrol_label = "limited enrolment" if is_limited else "open enrolment"
        lines.append(
            f"- {prog.name} [{prog.type}] ({prog.program_code}): "
            f"{prog.completion_summary}, {enrol_label}"
        )
        lines.append(prog.formatted_requirements)
        matched_programs.append(prog)
    return "\n".join(lines), matched_programs


@app.post("/chat", response_model=ChatResponse)
@limiter.limit("20/minute")
# WHY request: Request is the first parameter:
#     slowapi inspects the route handler's signature to find the Request object so
#     it can read the client IP and track the rate-limit counter.  It MUST be the
#     first parameter and typed as fastapi.Request — slowapi won't find it otherwise.
# WHY plain `def`, not `async def`: every call in here (Claude, Voyage, sqlite)
#     is blocking. Inside `async def` those calls freeze the event loop, so one
#     slow Claude reply stalled every other request. FastAPI runs a plain `def`
#     handler in its thread pool instead, so other requests keep flowing.
def chat(request: Request, data: ChatRequest, x_device_id: str = Header(...)) -> ChatResponse:
    # WHY check ownership before anything else touches session_id: session_id
    # is a guessable/incrementable integer, so without this check any visitor
    # could read or overwrite another visitor's chat history just by sending
    # its id here. 404 rather than 403 so a non-owner can't even confirm the
    # session exists.
    if data.session_id is not None and not session_belongs_to(data.session_id, x_device_id):
        raise HTTPException(status_code=404, detail="Chat session not found")

    # Whitespace-only messages pass Pydantic but would waste a Claude call on nothing.
    if not data.message.strip():
        raise HTTPException(status_code=400, detail="Message is empty")

    # Double-check the query before anything uses it: fix code spelling, flag
    # codes we have no data for, and sanity-check breadth/year filters. Every
    # retrieval step below reads from `checked`, never re-parses the raw message.
    checked = query_guard.check(data.message)

    # Rebuild the full message list: prior turns (from the frontend) + the new user message.
    # Anthropic expects a flat list of {"role": ..., "content": ...} dicts.
    messages = [{'role': msg.role, 'content': msg.content} for msg in data.history]
    messages.append({"role": "user", "content": data.message})

    # Inject relevant courses and programs into the system prompt so Claude can
    # reference real UofT data rather than hallucinating codes or requirements.
    program_context, matched_programs = _build_program_context(checked.search_text)

    # Bridge the program context and course context (bug fix): if the message
    # names a specific year ("second year"), pull the exact course codes that
    # year's section of each matched program references and force-include them
    # in the course context, instead of relying purely on generic semantic
    # search which can pick one half of an "X OR Y" pair and drop the other.
    #
    # WHY local-import _detect_year_level here rather than at module level:
    #     mirrors the existing deferred-import pattern in program_data.py
    #     (search_programs_by_message importing program_semantic_search from
    #     embeddings locally) — it's a private helper (leading underscore) that
    #     belongs to scoring.py's module, so we borrow it rather than
    #     duplicating the year-phrase regex here.
    #
    # WHY only expand when a year IS detected:
    #     Program.get_course_codes_for_year returns [] for unmatched years, so
    #     this would be a no-op anyway — but being explicit keeps the "no year
    #     mentioned -> behave exactly as before" guarantee obvious and testable,
    #     rather than depending on an empty-list side effect.
    from scoring import _detect_year_level

    extra_codes: set[str] = set()
    # Re-detected here rather than read from checked.year: the guard may drop
    # the year from the *course* filter when it clashes with breadth, but the
    # program's year-N requirements are still exactly what the student asked about.
    year = _detect_year_level(checked.search_text)
    if year is not None:
        for prog in matched_programs:
            extra_codes.update(prog.get_course_codes_for_year(year))

    # Follow-ups like "put those into my breadth categories" contain no course
    # codes, so searching on the latest message alone loses the courses being
    # discussed. Re-inject codes from recent turns so Claude still has their data.
    extra_codes.update(_codes_from_history(data.history))

    course_context = _build_course_context(data.message, extra_codes=extra_codes, checked=checked)
    system_prompt   = ADVISOR_SYSTEM_PROMPT
    # Guard notes go first, so Claude reads "MAT137 isn't in our data" before
    # it reads the course list and can't mistake absence for an oversight.
    query_notes = checked.advisor_notes()
    if query_notes:
        system_prompt += f"\n\n{query_notes}"
    if course_context:
        system_prompt += f"\n\n{course_context}"
    if program_context:
        system_prompt += f"\n\n{program_context}"

    try:
        # Haiku 5.5 always runs adaptive thinking, and that thinking counts toward
        # max_tokens — so the cap is much higher than the old 1024 or a long answer
        # gets cut off mid-thought. Effort is set explicitly (not left to the
        # default) so a future default change can't silently alter cost/quality.
        result = claude_client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=8000,
            output_config={"effort": "medium"},
            system=system_prompt,
            messages=messages,
        )
    except anthropic.APIError as e:
        # WHY log the real exception server-side but return a generic message
        # to the client: interpolating `e` directly into the HTTP response body
        # (the old behaviour) risks leaking internal details from the Anthropic
        # SDK — request IDs, upstream error bodies, sometimes header/auth info —
        # to whoever is calling this endpoint. Logging it here keeps that detail
        # available for debugging without exposing it over the wire.
        logger.error("Claude API error while handling /chat request: %s", e)
        raise HTTPException(
            status_code=502,
            detail="The AI advisor is temporarily unavailable. Please try again shortly.",
        )

    # A refusal comes back as a normal 200 with no usable answer, so check for it
    # before reading content. Haiku 5.5 has no server-side fallback model, so we
    # handle it here with a friendly message instead of surfacing an empty reply.
    if result.stop_reason == "refusal":
        logger.warning("Claude declined /chat request: %s", result.stop_details)
        raise HTTPException(
            status_code=422,
            detail="The advisor couldn't answer that one. Try rephrasing your question.",
        )

    # Pick out text blocks by type rather than taking content[0]: with thinking
    # on, the response usually starts with a (hidden, empty) thinking block, so
    # content[0] is no longer the answer.
    assistant_text = "".join(
        block.text for block in result.content if block.type == "text"
    ).strip()
    if not assistant_text:
        logger.error("Claude returned no text (stop_reason=%s)", result.stop_reason)
        raise HTTPException(
            status_code=502,
            detail="The AI advisor is temporarily unavailable. Please try again shortly.",
        )

    # Hitting the token cap mid-answer still returns text, just incomplete. Flag
    # it visibly rather than saving a cut-off reply as if it were finished, since
    # later turns reload it as history.
    if result.stop_reason == "max_tokens":
        logger.warning("Claude reply truncated at max_tokens for /chat request")
        assistant_text += "\n\n_(This answer was cut off — ask me to continue.)_"

    # Persist only now that a usable answer exists. For an edit, the old tail is
    # deleted in the same transaction as the new save — doing it earlier meant a
    # failed Claude call permanently wiped the student's history.
    user_message_id: int | None = None
    assistant_message_id: int | None = None
    if data.session_id is not None:
        user_message_id, assistant_message_id = save_exchange(
            data.session_id,
            data.message,
            assistant_text,
            delete_from_id=data.edit_message_id,
        )

    return ChatResponse(
        response=assistant_text,
        user_message_id=user_message_id,
        assistant_message_id=assistant_message_id,
    )


@app.post("/chats")
@limiter.limit("20/minute")
# WHY 20/minute, same as /chat: creating a session is cheap (one INSERT), but
# unlimited creation would let a single client bloat chat_sessions with junk
# rows indefinitely, so it gets the same conservative budget as /chat.
def new_chat_session(request: Request, x_device_id: str = Header(...)) -> dict:
    """Create a new chat session and return its id, title, and created_at."""
    return create_session(owner_id=x_device_id)


@app.get("/chats")
@limiter.limit("60/minute")
# WHY more generous than the write endpoints: this is a read-only query
# (SELECT + one LEFT JOIN) with no side effects, and the frontend calls it
# after every message send to refresh the sidebar — a tight limit here would
# make normal chatting trip the limiter.
def get_chat_sessions(request: Request, x_device_id: str = Header(...)) -> list:
    """Return this device's chat sessions newest-first, each with a message_count."""
    return list_sessions(owner_id=x_device_id)


@app.get("/chats/{session_id}/messages")
@limiter.limit("60/minute")
def get_chat_messages(request: Request, session_id: int, x_device_id: str = Header(...)) -> list:
    """Return all messages for a session in chronological order."""
    if not session_belongs_to(session_id, x_device_id):
        raise HTTPException(status_code=404, detail="Chat session not found")
    return get_messages(session_id)


class ReviewRequest(BaseModel):
    course_code: str
    rating: int       # 1–5
    review_text: str = ""


class RequestData(BaseModel):
    interests: list[str]
    preferred_difficulty: int
    preferred_workload: int
    completed_courses: list[str] = []

@app.post("/recommend")
@limiter.limit("30/minute")
# WHY 30/minute, more than /chat but not unlimited: this never calls Claude
# (no per-request API cost), but it does score the full ~3200-course catalog
# on every call, so it's not free either — a middle-ground budget between the
# expensive /chat endpoint and the cheap read-only /chats endpoints.
def recommend(request: Request, data: RequestData) -> list:
    preferences = {
        "interests": data.interests,
        "preferred_difficulty": data.preferred_difficulty,
        "preferred_workload": data.preferred_workload,
        "completed_courses": data.completed_courses,
    }
    # Pass the full course catalog, not completed_courses — completed_courses
    # is used inside recommend_courses to filter out ineligible courses via is_eligible().
    courses = recommend_courses(course_catalog, preferences)
    result = []
    for course, score in courses:
        result.append({
            # Use get_name() because __init__ stores the name as self._name
            "name": course.get_course_code(),
            "score": score,
            # Plain string kept for backwards-compatibility / debugging in the future.
            "explanation": explain(course, preferences),
            # Structured list of { type, message, positive } objects — the frontend
            # uses this to render colour-coded reason chips instead of raw text.
            "reasons": explain_structured(course, preferences),
        })
    return result


@app.post("/reviews")
@limiter.limit("10/minute")
# WHY the tightest limit of any endpoint: this is the one place a client can
# write arbitrary free-text (review_text) into the database. A low limit
# blunts basic review-spam/flooding attempts without needing a captcha or
# auth system, which would be over-engineering for a Phase 1 MVP.
def post_review(request: Request, data: ReviewRequest) -> dict:
    if not 1 <= data.rating <= 5:
        raise HTTPException(status_code=400, detail="rating must be between 1 and 5")
    return save_review(data.course_code, data.rating, data.review_text)

@app.get("/reviews/{course_code}")
@limiter.limit("60/minute")
def get_course_reviews(request: Request, course_code: str) -> list:
    return get_reviews(course_code)