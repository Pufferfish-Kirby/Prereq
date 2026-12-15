"""
Tests for the eval runner (evals/runner.py).

Mocking boundary: answer_fn (the advisor) and the judge client (the Anthropic
API) are fakes. The hard checks, catalog data and cost math all run for real.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import pytest

from advisor_tools import CatalogData
from evals.cases import EvalCase
from evals.judge import CriterionVerdict, JudgeVerdict
from evals.runner import CaseResult, cost_usd, run_case, summarize
from program_data import load_programs
from query_guard import QueryGuard
from scoring import courses as course_catalog


@pytest.fixture(scope="module")
def data() -> CatalogData:
    # Built once per module: QueryGuard indexes the whole catalog on init.
    return CatalogData(
        courses=course_catalog,
        code_to_course={c.get_course_code(): c for c in course_catalog},
        guard=QueryGuard(course_catalog),
        programs=load_programs(),
    )


def _answer_fn(text: str = "ECO105Y1 and ECO101H1 exclude each other.", stop_reason: str = "end_turn"):
    result = SimpleNamespace(
        text=text,
        stop_reason=stop_reason,
        tool_calls=[],
        usage={"input_tokens": 1000, "output_tokens": 100},
    )
    return lambda message, history, *, model, use_tools: result


def _judge_client(*passed: bool, error: bool = False) -> MagicMock:
    client = MagicMock()
    if error:
        reply = SimpleNamespace(parsed_output=None, stop_reason="refusal", usage=None, model="claude-opus-5-5")
    else:
        verdict = JudgeVerdict(
            criteria=[CriterionVerdict(criterion=f"c{i}", passed=ok, reason="r") for i, ok in enumerate(passed)]
        )
        reply = SimpleNamespace(
            parsed_output=verdict,
            stop_reason="end_turn",
            usage=SimpleNamespace(
                input_tokens=500, output_tokens=50, cache_read_input_tokens=None, cache_creation_input_tokens=None
            ),
            model="claude-opus-5-5",
        )
    client.beta.messages.parse.return_value = reply
    return client


CASE = EvalCase(
    id="T1",
    category="grounding",
    question="I took ECO105Y1, can I also take ECO101H1?",
    rubric=["a", "b"],
    must_mention=["exclu"],
)


def _run(case: EvalCase, data: CatalogData, *, answer_fn=None, judge_client=None) -> CaseResult:
    return run_case(
        case, 0, answer_fn=answer_fn or _answer_fn(), judge_client=judge_client,
        data=data, model="claude-haiku-5-5", use_tools=True,
    )


def test_case_passes_when_checks_and_judge_pass(data: CatalogData) -> None:
    result = _run(CASE, data, judge_client=_judge_client(True, True))
    assert result.passed
    assert result.judge_cost_usd > 0 and result.advisor_cost_usd > 0


def test_case_fails_when_one_criterion_fails(data: CatalogData) -> None:
    result = _run(CASE, data, judge_client=_judge_client(True, False))
    assert not result.passed
    assert result.judge_error is None


def test_judge_error_reported_separately(data: CatalogData) -> None:
    # A refusal leaves the answer ungraded: not a pass, but not a rubric fail either.
    result = _run(CASE, data, judge_client=_judge_client(error=True))
    assert not result.passed
    assert result.judge is None and "refusal" in result.judge_error
    assert "judge errors: 1" in summarize([result])


def test_no_judge_mode_uses_checks_only(data: CatalogData) -> None:
    result = _run(CASE, data, judge_client=None)
    assert result.passed and result.judge is None and result.judge_cost_usd == 0


def test_hard_check_failure_fails_case_without_judge(data: CatalogData) -> None:
    # The student's own codes are allowed, but an invented one must fail.
    result = _run(CASE, data, answer_fn=_answer_fn("Try ZZZ999H1 instead; they exclude each other."))
    assert not result.passed
    assert not next(c for c in result.checks if c.name == "codes_exist").passed


def test_unknown_code_is_allowed_once_the_advisor_looked_it_up(data: CatalogData) -> None:
    # G13: the advisor checked CSC399H1, got "not found", and told the student
    # so. Naming a code it verified isn't inventing it; the judge grades the wording.
    checked = SimpleNamespace(
        text="I couldn't find CSC399H1 in our data, so I can't confirm it exists. "
             "ECO105Y1 and ECO101H1 exclude each other.",
        stop_reason="end_turn",
        tool_calls=[{"name": "get_course", "input": {"code": "CSC399H1"}}],
        usage={"input_tokens": 1000, "output_tokens": 100},
    )
    result = _run(CASE, data, answer_fn=lambda message, history, *, model, use_tools: checked)
    assert next(c for c in result.checks if c.name == "codes_exist").passed
    assert result.passed


def test_cost_usd_math() -> None:
    usage = {
        "input_tokens": 1_000_000,
        "output_tokens": 0,
        "cache_read_input_tokens": 1_000_000,
        "cache_creation_input_tokens": 0,
    }
    assert cost_usd(usage, "claude-haiku-5-5") == pytest.approx(0.10 + 0.01)


def test_cost_usd_unknown_model_raises() -> None:
    # Silent $0 for a mistyped model would hide real spend.
    with pytest.raises(KeyError):
        cost_usd({"input_tokens": 1}, "claude-nope")


def test_summarize_pass_k() -> None:
    def make(rep: int, passed: bool) -> CaseResult:
        return CaseResult("A", "grounding", rep, passed, [], None, None, "", [], 1.0, 0.0, 0.0)

    # Passes rep 0 but fails rep 1: pass^k must count the case as failed.
    text = summarize([make(0, True), make(1, False)])
    assert "pass^2: 0/1" in text


def _raising(error: Exception):
    def answer_fn(message, history, *, model, use_tools):
        raise error

    return answer_fn


def test_advisor_api_error_fails_case_and_skips_judge(data: CatalogData) -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    judge = _judge_client(True, True)
    result = _run(
        CASE, data, judge_client=judge, answer_fn=_raising(anthropic.APIConnectionError(request=request))
    )
    assert not result.passed
    assert [c.name for c in result.checks] == ["advisor_error"]
    # Nothing to grade, so the paid judge must not be called.
    judge.beta.messages.parse.assert_not_called()
    assert "advisor errors: 1" in summarize([result])


def test_programming_error_in_advisor_still_raises(data: CatalogData) -> None:
    # Only API errors are absorbed; a TypeError is a bug and must surface.
    with pytest.raises(TypeError):
        _run(CASE, data, answer_fn=_raising(TypeError("bug")))
