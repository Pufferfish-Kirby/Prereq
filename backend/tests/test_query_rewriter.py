"""
Tests for query_rewriter.py — the always-on (except pure code lookups) planner
step before retrieval.

Mocking boundary: only the Anthropic client is faked (a MagicMock whose
with_options() returns itself, so messages.create is the one network seam).
The query guard runs for real against the real course catalog, so "verified
code" here means the code genuinely exists in courses.json — e.g. CSC148H1 is
real, CSC999H1 and MAT137Y1 are not.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import pytest

import query_rewriter
from query_guard import QueryGuard
from scoring import courses

GUARD = QueryGuard(courses)


def _turn(role: str, content: str) -> SimpleNamespace:
    return SimpleNamespace(role=role, content=content)


HISTORY = [
    _turn("user", "what's CSC148 like?"),
    _turn("assistant", "CSC148H1 is the second intro programming course..."),
]


def _reply(payload: dict | str, stop_reason: str = "end_turn") -> SimpleNamespace:
    # Sonnet 5.5 leads with an (empty) thinking block, so the fake does too —
    # reading content[0] would get the thinking block, not the JSON.
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=None,
        usage=SimpleNamespace(input_tokens=900, output_tokens=400),
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


def _payload(**overrides) -> dict:
    base = {
        "search_query": "computer science major program enrolment requirements",
        "course_codes": [],
        "breadth_categories": [],
        "year": None,
        "interpretation": "The student asks how to get into the Computer Science major.",
        "confidence": "high",
    }
    base.update(overrides)
    return base


def _fake_client(create_result=None, side_effect=None) -> MagicMock:
    client = MagicMock()
    client.with_options.return_value = client
    client.messages.create.return_value = create_result
    if side_effect is not None:
        client.messages.create.side_effect = side_effect
    return client


# ── Gate ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "message",
    [
        "is CSC108 hard?",
        "what are good intro programming courses?",
        "is csc 108 a BR5 course?",          # guard already turns BR5 into a breadth filter
        "any second year CSC courses with low workload?",  # year detected; CSC is a department
        "MAT 1st yr calc options",           # the guard's year regex already reads "1st yr"
        "what's an easy AI or ML elective?",  # common acronyms retrieval already handles
        "WHAT IS THE BEST COURSE",           # shouting, not acronyms
        # The screenshot queries: the guard now reads "B3" and "no prereqs"
        # itself, so neither should pay for a Sonnet rewrite.
        "give me a B3 course with no prerequisites",
        "Can you give me a B3 course with no prereqs?",
        "I'm at French B2, any easy courses?",  # a language level, not breadth talk
    ],
)
def test_clear_messages_are_not_hard_parses(message):
    # is_hard_parse is the old "regex can't read this" detector; the planner
    # still runs on most of these, but they get no interpretation note.
    assert not query_rewriter.is_hard_parse(GUARD.check(message), message, HISTORY)


@pytest.mark.parametrize(
    "message",
    [
        "intro philosophy",                 # casual level wording no regex maps to a year
        "beginner econ course",
        "what are good intro programming courses?",
        "any second year CSC courses with low workload?",  # even filter-complete text runs: cheap and harmless
    ],
)
def test_planner_runs_on_messages_that_name_no_course_code(message):
    assert query_rewriter.should_rewrite(GUARD.check(message), message, [])


@pytest.mark.parametrize(
    "message",
    [
        "is CSC108 hard?",                   # a resolved code already drives retrieval
        "should I take MAT137?",             # retired code: the guard maps it to replacements
        "is it worth taking CSC148 in the summer?",
        "?!",                                # nothing to interpret
    ],
)
def test_planner_skips_resolved_code_lookups_and_wordless_messages(message):
    assert not query_rewriter.should_rewrite(GUARD.check(message), message, HISTORY)


def test_planner_still_runs_for_hard_parse_that_also_names_a_code():
    # Edge case: a known code must not hide an acronym the guard can't read.
    message = "is PEY worth it after CSC148?"
    checked = GUARD.check(message)
    assert checked.known_codes
    assert query_rewriter.should_rewrite(checked, message, [])


@pytest.mark.parametrize(
    "message",
    [
        "how do I get into the CS POSt?",    # mixed-case calendar acronym
        "is PEY worth it for stats?",
        "frosh calc options",                # slang the year regex doesn't cover
        "1xx psych courses",                 # level shorthand the year regex doesn't cover
        "which breadth do I still need?",    # breadth talk with no category number
        "should I take CSC999?",             # unknown, not retired
    ],
)
def test_gate_triggers_on_messages_the_guard_cant_parse(message):
    assert query_rewriter.should_rewrite(GUARD.check(message), message, [])


def test_gate_triggers_on_follow_up_reference_only_when_there_is_history():
    message = "what about its prereqs?"
    checked = GUARD.check(message)
    assert query_rewriter.is_hard_parse(checked, message, HISTORY)
    # With no earlier turns, "its" can't refer to anything the rewriter could resolve.
    assert not query_rewriter.is_hard_parse(checked, message, [])


def test_gate_ignores_follow_up_words_when_message_names_a_course():
    message = "is it worth taking CSC148 in the summer?"
    assert not query_rewriter.is_hard_parse(GUARD.check(message), message, HISTORY)


def test_gate_does_not_fire_for_codes_the_guard_explains_as_retired():
    # The guard maps MAT137 to its replacements and notes it deterministically,
    # so a retired code on its own is not a reason to pay for a rewrite.
    checked = GUARD.check("should I take MAT137?")
    assert checked.unknown_codes == []
    assert "MAT137Y1" in checked.retired
    assert not query_rewriter.is_hard_parse(checked, "should I take MAT137?", [])


# ── Kill switch ──────────────────────────────────────────────────────────────

def test_kill_switch_env_disables_rewriter(monkeypatch):
    client = _fake_client()
    monkeypatch.setenv("QUERY_REWRITER_ENABLED", "0")
    assert not query_rewriter.is_enabled(client)
    monkeypatch.setenv("QUERY_REWRITER_ENABLED", "true")
    assert query_rewriter.is_enabled(client)


def test_rewriter_disabled_without_api_key(monkeypatch):
    monkeypatch.delenv("QUERY_REWRITER_ENABLED", raising=False)
    assert not query_rewriter.is_enabled(SimpleNamespace(api_key=None))
    assert not query_rewriter.is_enabled(None)


# ── API call ─────────────────────────────────────────────────────────────────

def test_model_and_effort_can_be_overridden_by_env(monkeypatch):
    # The retrieval eval compares models by env var, so the override must reach the API call.
    monkeypatch.setenv("QUERY_REWRITER_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("QUERY_REWRITER_EFFORT", "low")
    client = _fake_client(_reply(_payload()))
    message = "intro philosophy"
    query_rewriter.rewrite(message, GUARD.check(message), [], client)
    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["output_config"]["effort"] == "low"


def test_prompt_maps_casual_level_words_to_a_year():
    # The year rules live in the prompt, so pin the phrases that motivated them.
    prompt = query_rewriter._SYSTEM_PROMPT
    # "winter"/"specialist": the planner once dropped these, hurting R12 and R9.
    for phrase in ("intro", "beginner", "first course in", "never taken", "upper year", "winter", "specialist"):
        assert phrase in prompt


def test_plain_planner_result_only_improves_search_text_and_adds_no_note():
    # Edge case: for an ordinary message with nothing added, the advisor should
    # not be told about an unverified "interpretation".
    message = "intro philosophy"
    checked = GUARD.check(message)
    interpretation = query_rewriter.Interpretation(**_payload(
        search_query="introduction to philosophy", year=1,
        interpretation="The student wants an introductory philosophy course.",
    ))
    quiet = query_rewriter.apply_interpretation(interpretation, checked, GUARD, always_note=False)
    assert quiet.checked.search_text == "introduction to philosophy"
    assert quiet.checked.year == 1  # the year filter is still adopted
    assert quiet.advisor_note == ""
    loud = query_rewriter.apply_interpretation(interpretation, checked, GUARD)
    assert loud.advisor_note.startswith("INTERPRETATION")


def test_request_uses_haiku_low_effort_structured_output_and_small_context():
    client = _fake_client(_reply(_payload()))
    message = "how do I get into the CS POSt?"
    query_rewriter.rewrite(message, GUARD.check(message), HISTORY, client)

    client.with_options.assert_called_once_with(timeout=15.0, max_retries=1)
    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["output_config"]["effort"] == "low"
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    # Params Sonnet 5.5 rejects (or that would change thinking) must never be sent.
    for forbidden in ("temperature", "top_p", "top_k", "thinking", "tool_choice", "tools"):
        assert forbidden not in kwargs
    # No assistant prefill: the only message is the user turn.
    assert [m["role"] for m in kwargs["messages"]] == ["user"]
    user_content = kwargs["messages"][0]["content"]
    assert message in user_content
    assert "CSC148" in user_content  # history slice is included for follow-ups
    # The catalog must never be sent — a few KB of prompt, not 3000+ courses.
    assert len(kwargs["system"]) + len(user_content) < 8000


def test_good_rewrite_expands_acronym_and_adds_verified_code():
    message = "what about its prereqs?"
    checked = GUARD.check(message)
    client = _fake_client(_reply(_payload(
        search_query="prerequisites for CSC148 Introduction to Computer Science",
        course_codes=["CSC148"],
        interpretation="The student asks for the prerequisites of CSC148H1, discussed earlier.",
        confidence="medium",
    )))

    interpretation = query_rewriter.rewrite(message, checked, HISTORY, client)
    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    # Short code resolves through the guard to the full catalog code.
    assert result.added_codes == ["CSC148H1"]
    assert "CSC148H1" in result.checked.known_codes
    assert result.checked.search_text.startswith("prerequisites for CSC148")
    assert result.checked.original == message  # original text is preserved
    assert result.advisor_note.startswith("INTERPRETATION (AI-parsed")
    assert "not verified" in result.advisor_note
    assert "CSC148H1" in result.advisor_note


def test_hallucinated_codes_are_dropped_and_never_stated():
    message = "how do I get into the CS POSt?"
    checked = GUARD.check(message)
    interpretation = query_rewriter.Interpretation(**_payload(
        search_query="CS major admission CSC999H1 requirements",
        course_codes=["CSC999H1", "MAT137Y1", "CSC148H1"],
        interpretation="The student asks about CS POSt admission and CSC999H1.",
    ))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    assert result.added_codes == ["CSC148H1"]
    assert "CSC999" not in " ".join(result.checked.known_codes)
    # The fake code is scrubbed from both the search text and the advisor note.
    assert "CSC999" not in result.checked.search_text
    assert "CSC999" not in result.advisor_note
    # Hallucinated codes don't get "not in our data" guard notes either — the
    # student never typed them, so the advisor shouldn't hear about them at all.
    assert not any("CSC999" in note for note in result.checked.notes)


def test_retired_code_from_the_rewrite_reaches_retrieval_via_its_replacements():
    # "1st yr calc" -> the model names MAT137, which is retired. It must not be
    # dropped as unknown: its replacements belong in retrieval_codes().
    message = "frosh calc options"
    checked = GUARD.check(message)
    interpretation = query_rewriter.Interpretation(**_payload(
        search_query="first-year calculus courses", course_codes=["MAT137"],
    ))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    replacements = result.checked.retired["MAT137Y1"]
    assert replacements  # e.g. MAT148H1 + MAT149H1
    assert set(replacements) <= set(result.checked.retrieval_codes())
    assert "MAT137Y1 was retired" in result.advisor_note
    assert result.added_codes == []  # retired isn't "known"; it travels via retired


def test_original_guard_notes_and_retired_map_survive_the_merge():
    # The student typed a retired code plus an acronym. The guard's retired note
    # is a verified fact and must still reach the advisor after the rewrite.
    message = "is MAT137 needed for the CS POSt?"
    checked = GUARD.check(message)
    interpretation = query_rewriter.Interpretation(**_payload(course_codes=["CSC148H1"]))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    assert result.checked.notes[: len(checked.notes)] == checked.notes
    assert result.checked.retired == checked.retired
    assert "CSC148H1" in result.checked.retrieval_codes()


def test_out_of_range_breadth_and_year_are_dropped():
    message = "which breadth do I still need?"
    checked = GUARD.check(message)
    interpretation = query_rewriter.Interpretation(**_payload(
        breadth_categories=[0, 2, 9],
        year=7,  # schema enum should stop this, but the server re-checks anyway
    ))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    assert result.checked.breadth_categories == {2}
    assert result.checked.year is None  # "year 7" is dropped, not coerced to 4
    assert result.year is None
    # The guard's own pool check ran on the adopted filter.
    assert result.checked.breadth_pool_size and result.checked.breadth_pool_size > 0
    assert any(note.startswith("Breadth filter applied: 2") for note in result.checked.notes)


def test_valid_year_from_rewrite_is_adopted_when_guard_found_none():
    message = "frosh calc options"
    checked = GUARD.check(message)
    assert checked.year is None
    interpretation = query_rewriter.Interpretation(**_payload(
        search_query="first-year calculus courses in mathematics", year=1,
    ))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    assert result.checked.year == 1
    assert result.year == 1


def test_adopted_year_is_rechecked_together_with_the_no_prereq_filter():
    # The guard found "no prerequisites" but no year; the rewrite supplies the
    # year. The re-check must combine both, or the pool count Claude is told
    # would be for all no-prereq courses instead of first-year ones.
    message = "frosh courses with no prerequisites"
    checked = GUARD.check(message)
    assert checked.no_prereqs is True and checked.year is None
    interpretation = query_rewriter.Interpretation(**_payload(
        search_query="first-year courses with no prerequisites", year=1,
    ))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    expected = sum(
        1 for c in courses
        if c.get_course_code()[3] == "1" and not c.get_prerequisites().strip()
    )
    assert result.checked.year == 1
    assert result.checked.no_prereqs is True
    assert result.checked.no_prereq_pool_size == expected
    # Exactly one no-prereq note: the stale all-years count must be replaced.
    no_prereq_notes = [n for n in result.checked.notes if n.startswith("No-prerequisite filter")]
    assert len(no_prereq_notes) == 1 and str(expected) in no_prereq_notes[0]


def test_guard_filters_win_over_the_rewrites():
    # Edge case: the guard already found BR5; a disagreeing rewrite must not
    # replace it or add a year that would contradict the guard's pool-size note.
    message = "is csc 108 a BR5 course?"
    checked = GUARD.check(message)
    interpretation = query_rewriter.Interpretation(**_payload(breadth_categories=[1], year=3))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    assert result.checked.breadth_categories == {5}
    assert result.checked.year is None
    assert result.checked.notes == checked.notes


def test_low_confidence_rewrite_changes_nothing():
    message = "how do I get into the CS POSt?"
    checked = GUARD.check(message)
    interpretation = query_rewriter.Interpretation(**_payload(
        course_codes=["CSC148"], confidence="low",
    ))

    result = query_rewriter.apply_interpretation(interpretation, checked, GUARD)

    assert result.checked is checked
    assert result.advisor_note == ""
    assert result.added_codes == []


@pytest.mark.parametrize(
    "reply",
    [
        _reply(_payload(), stop_reason="refusal"),
        _reply('{"search_query": "cut off', stop_reason="max_tokens"),
        _reply("not json at all"),
        _reply({"search_query": "missing every other field"}),
        SimpleNamespace(stop_reason="end_turn", stop_details=None, usage=None,
                        content=[SimpleNamespace(type="thinking", thinking="")]),
    ],
    ids=["refusal", "max_tokens", "bad_json", "schema_mismatch", "no_text_block"],
)
def test_unusable_replies_return_none(reply):
    message = "how do I get into the CS POSt?"
    client = _fake_client(reply)
    assert query_rewriter.rewrite(message, GUARD.check(message), [], client) is None


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APITimeoutError(request=httpx.Request("POST", "https://api.anthropic.com")),
        anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com")),
    ],
    ids=["timeout", "connection"],
)
def test_api_errors_return_none(error):
    message = "how do I get into the CS POSt?"
    client = _fake_client(side_effect=error)
    assert query_rewriter.rewrite(message, GUARD.check(message), [], client) is None
