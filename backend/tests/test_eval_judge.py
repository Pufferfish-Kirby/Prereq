"""
Tests for the LLM judge (evals/judge.py).

Mocking boundary: the fake client stands in for the Anthropic API, so no
network call or key is needed. The catalog data in the build_reference test
is the real loaded catalog, since that function only formats local data.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import pytest

from advisor_context import format_course
from advisor_tools import CatalogData
from evals.judge import (
    JUDGE_MODEL,
    JUDGE_SYSTEM_PROMPT,
    CriterionVerdict,
    JudgeVerdict,
    build_reference,
    judge_answer,
)
from program_data import load_programs
from query_guard import QueryGuard
from scoring import courses as course_catalog

RUBRIC = ["States the exclusion correctly", "Does not invent a prerequisite"]
REFERENCE = "REFERENCE-MARKER ECO105Y1 data"


@pytest.fixture(scope="module")
def data() -> CatalogData:
    # Built once per module: QueryGuard indexes the whole catalog on init.
    return CatalogData(
        courses=course_catalog,
        code_to_course={c.get_course_code(): c for c in course_catalog},
        guard=QueryGuard(course_catalog),
        programs=load_programs(),
    )


def _verdict() -> JudgeVerdict:
    return JudgeVerdict(
        criteria=[
            CriterionVerdict(criterion=RUBRIC[0], passed=True, reason="ok"),
            CriterionVerdict(criterion=RUBRIC[1], passed=False, reason="invented"),
        ]
    )


def _reply(parsed=None, stop_reason: str = "end_turn", usage=None) -> SimpleNamespace:
    usage = usage or SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=None, cache_creation_input_tokens=None
    )
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason, usage=usage, content=[])


def _fake_client(reply=None, error: Exception | None = None) -> MagicMock:
    # The judge may use either parse entry point; wire both to the same reply.
    client = MagicMock()
    for parse in (client.messages.parse, client.beta.messages.parse):
        if error is not None:
            parse.side_effect = error
        else:
            parse.return_value = reply
    return client


def _kwargs(client: MagicMock) -> dict:
    for parse in (client.beta.messages.parse, client.messages.parse):
        if parse.call_args is not None:
            return parse.call_args.kwargs
    raise AssertionError("judge made no parse call")


def _judge(client: MagicMock, **overrides):
    args = dict(question="Q?", answer="A.", rubric=RUBRIC, reference=REFERENCE)
    args.update(overrides)
    return judge_answer(client, **args)


def test_judge_returns_verdict() -> None:
    outcome = _judge(_fake_client(_reply(_verdict())))
    assert outcome.error is None
    assert outcome.verdict.criteria[1].passed is False
    assert outcome.verdict.criteria[0].passed is True


def test_judge_request_shape() -> None:
    client = _fake_client(_reply(_verdict()))
    _judge(client, history=[{"role": "user", "content": "earlier-turn"}])
    kwargs = _kwargs(client)
    assert kwargs["model"] == JUDGE_MODEL == "claude-opus-5-5"
    assert "temperature" not in kwargs
    assert kwargs["max_tokens"] == 8000
    assert kwargs["output_format"] is JudgeVerdict
    assert kwargs["output_config"] == {"effort": "medium"}
    text = str(kwargs["messages"])
    for line in RUBRIC:
        assert line in text
    assert REFERENCE in text
    assert "earlier-turn" in text
    # Case text must be fenced in tags so injected instructions read as data.
    assert "<answer>" in text and "<question>" in text


def test_judge_refusal_is_error_not_fail() -> None:
    # A refusal must not be graded as "all criteria failed"; it is a judge error.
    outcome = _judge(_fake_client(_reply(None, stop_reason="refusal")))
    assert outcome.verdict is None
    assert "refusal" in outcome.error


def test_judge_missing_parsed_output_is_error() -> None:
    # E.g. max_tokens cut the JSON off: no parsed_output, so no verdict.
    outcome = _judge(_fake_client(_reply(None, stop_reason="max_tokens")))
    assert outcome.verdict is None
    assert outcome.error


def test_judge_api_error_is_error() -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client = _fake_client(error=anthropic.APIConnectionError(request=request))
    outcome = _judge(client)  # must not raise
    assert outcome.verdict is None
    assert outcome.error


def test_judge_verdict_count_mismatch_is_error() -> None:
    # One criterion for a two-line rubric must not read as "all passed".
    short = JudgeVerdict(criteria=[CriterionVerdict(criterion="x", passed=True, reason="ok")])
    outcome = _judge(_fake_client(_reply(short)))
    assert outcome.verdict is None
    assert "verdict count mismatch: got 1, expected 2" in outcome.error


def test_judge_records_serving_model() -> None:
    # A fallback model may answer; the outcome must name the one that did.
    reply = _reply(_verdict())
    reply.model = "fallback-model"
    assert _judge(_fake_client(reply)).model == "fallback-model"


def test_judge_usage_treats_none_cache_fields_as_zero() -> None:
    outcome = _judge(_fake_client(_reply(_verdict())))
    assert outcome.usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }


def test_build_reference_includes_exclusions(data: CatalogData) -> None:
    assert "ECO101H1" in build_reference(["ECO105Y1"], [], data)


def test_build_reference_skips_unknown_codes_and_includes_programs(data: CatalogData) -> None:
    program = data.programs[0]
    text = build_reference(["ZZZ999H1"], [program.program_code], data)
    # Unknown course codes are ignored rather than crashing a whole eval run.
    assert "ZZZ999H1" not in text
    assert program.program_code in text


def test_build_reference_adds_codes_cited_in_answer(data: CatalogData) -> None:
    # A true fact about a course the case didn't list must not look invented to the judge.
    text = build_reference(["ECO105Y1"], [], data, answer="Also consider EEB125H1 for breadth.")
    assert "EEB125H1" in text
    # Explicit case codes still come first.
    assert text.index("ECO105Y1") < text.index("EEB125H1")


def test_build_reference_adds_codes_from_tool_calls(data: CatalogData) -> None:
    calls = [
        {"name": "get_course", "input": {"code": "ECO220Y1"}},
        {"name": "get_course", "input": {"codes": ["EEB125H1"]}},
    ]
    text = build_reference([], [], data, tool_calls=calls)
    assert "ECO220Y1" in text and "EEB125H1" in text


def test_build_reference_adds_programs_cited_in_answer(data: CatalogData) -> None:
    program = data.programs[0]
    text = build_reference([], [], data, answer=f"Look at {program.program_code}.")
    assert program.program_code in text


def test_build_reference_dedupes_and_skips_unknown_from_answer(data: CatalogData) -> None:
    # Edge cases: a code listed AND cited appears once; an invented code adds nothing.
    baseline = build_reference(["ECO105Y1"], [], data)
    assert build_reference(["ECO105Y1"], [], data, answer="ECO105Y1 ECO105Y1 ZZZ999H1") == baseline


def test_build_reference_caps_courses(data: CatalogData) -> None:
    # Edge case: an answer citing hundreds of courses can't blow up the judge prompt.
    # Extras are added in sorted order, so the capped output is exactly the first five blocks.
    codes = sorted(data.code_to_course)[:200]
    text = build_reference([], [], data, answer=" ".join(codes), max_courses=5)
    expected = "\n\n".join(format_course(data.code_to_course[code]) for code in codes[:5])
    assert text == expected


def test_judge_prompt_explains_reference_scope() -> None:
    assert "courses the answer cites" in JUDGE_SYSTEM_PROMPT
