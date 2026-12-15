"""
Runs eval cases against the advisor and grades them.

Flow per case: answer (the real advisor) -> hard checks (free, deterministic)
-> LLM judge on the rubric (paid, only if a judge client is given) -> passed.
Repeating a case N times and requiring every rep to pass gives pass^k, which
exposes flaky answers that a single lucky run would hide.
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import anthropic

from advisor_tools import CatalogData
from evals.cases import EvalCase
from evals.checks import (
    catalog_and_program_codes,
    CheckResult,
    check_codes_exist,
    check_mentions,
    check_recommendations_satisfy,
    check_stop,
    check_tool_calls,
    extract_course_codes,
    looked_up_codes,
)
from evals.judge import JUDGE_MODEL, JudgeVerdict, build_reference, judge_answer

# USD per 1M tokens (input, output). Includes the models a judge fallback can
# land on, so cost is priced by whichever model actually served the call.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


def cost_usd(usage: dict[str, int], model: str) -> float:
    """
    Dollar cost of one call. Cache writes bill at 1.25x input, reads at 0.1x.
    An unknown model raises KeyError on purpose: a silent $0 would hide spend.
    """
    price_in, price_out = PRICES[model]
    input_cost = (
        usage.get("input_tokens", 0)
        + 1.25 * usage.get("cache_creation_input_tokens", 0)
        + 0.1 * usage.get("cache_read_input_tokens", 0)
    ) * price_in
    return (input_cost + usage.get("output_tokens", 0) * price_out) / 1_000_000


@dataclass
class CaseResult:
    case_id: str
    category: str
    rep: int
    passed: bool
    checks: list[CheckResult]
    judge: JudgeVerdict | None
    judge_error: str | None
    answer: str
    tool_calls: list[dict]
    latency_s: float
    advisor_cost_usd: float
    judge_cost_usd: float


def run_case(
    case: EvalCase,
    rep: int,
    *,
    answer_fn: Callable,
    judge_client,
    data: CatalogData,
    model: str,
    use_tools: bool,
    known: set[str] | None = None,
) -> CaseResult:
    """
    Answer one case, run every applicable check, then the judge.

    `known` (all catalog codes) is passed in so a run computes it once, not
    per case. Codes the student wrote themselves are "allowed" so quoting
    them back is never flagged as an invented course.
    """
    known = known if known is not None else catalog_and_program_codes()
    started = time.perf_counter()
    try:
        result = answer_fn(case.question, case.history, model=model, use_tools=use_tools)
    except anthropic.APIError as error:
        # One flaky API call should fail one case, not abort a paid run. Only
        # API errors are caught: a TypeError is our bug and must stay visible.
        return CaseResult(
            case_id=case.id, category=case.category, rep=rep, passed=False,
            checks=[CheckResult("advisor_error", False, f"{type(error).__name__}: {error}")],
            judge=None, judge_error=None, answer="", tool_calls=[],
            latency_s=time.perf_counter() - started, advisor_cost_usd=0.0, judge_cost_usd=0.0,
        )
    latency = time.perf_counter() - started
    answer = result.text

    history_text = " ".join(turn["content"] for turn in case.history)
    # Codes the student typed, or the advisor looked up, may appear in the
    # answer even if they're not in our data ("I couldn't find CSC399H1").
    allowed = extract_course_codes(f"{case.question} {history_text}", known)
    allowed |= looked_up_codes(result.tool_calls)

    # Hard checks first: free, and they catch invented codes and filter breaks.
    checks = [
        check_stop(answer, result.stop_reason),
        check_codes_exist(answer, known, allowed),
        check_tool_calls(result.tool_calls, case.max_tool_calls),
    ]
    if case.must_mention or case.must_not_mention:
        checks.append(check_mentions(answer, case.must_mention, case.must_not_mention))
    if case.constraints is not None:
        checks.append(
            check_recommendations_satisfy(answer, data.code_to_course, case.constraints, ignore=allowed)
        )

    # The judge costs money, so only rubric cases get it, and only when asked.
    judge_verdict: JudgeVerdict | None = None
    judge_error: str | None = None
    judge_cost = 0.0
    if case.rubric and judge_client is not None:
        outcome = judge_answer(
            judge_client,
            question=case.question,
            answer=answer,
            rubric=case.rubric,
            reference=build_reference(
                case.reference_codes, case.reference_programs, data,
                answer=answer, tool_calls=result.tool_calls,
            ),
            history=case.history or None,
        )
        judge_verdict, judge_error = outcome.verdict, outcome.error
        # An empty model name (api-error outcomes) comes with empty usage, so $0 either way.
        judge_cost = cost_usd(outcome.usage, outcome.model or JUDGE_MODEL)

    # A judge error is not a pass: an ungraded answer must not look good.
    passed = (
        all(check.passed for check in checks)
        and judge_error is None
        and (judge_verdict is None or all(c.passed for c in judge_verdict.criteria))
    )
    return CaseResult(
        case_id=case.id,
        category=case.category,
        rep=rep,
        passed=passed,
        checks=checks,
        judge=judge_verdict,
        judge_error=judge_error,
        answer=answer,
        tool_calls=result.tool_calls,
        latency_s=latency,
        advisor_cost_usd=cost_usd(result.usage, model),
        judge_cost_usd=judge_cost,
    )


def _rate(results: list[CaseResult]) -> str:
    passed = sum(result.passed for result in results)
    return f"{passed}/{len(results)} ({passed / len(results):.0%})"


def summarize(results: list[CaseResult]) -> str:
    """Per-case and per-category pass rates, pass^k, errors, cost and latency."""
    if not results:
        return "No results."
    by_case: dict[str, list[CaseResult]] = {}
    by_category: dict[str, list[CaseResult]] = {}
    for result in results:
        by_case.setdefault(result.case_id, []).append(result)
        by_category.setdefault(result.category, []).append(result)

    lines = ["Per case (pass rate over reps):"]
    lines += [f"  {case_id:<4} {_rate(reps)}" for case_id, reps in by_case.items()]
    lines.append("Per category:")
    lines += [f"  {category:<14} {_rate(reps)}" for category, reps in by_category.items()]

    # pass^k: a case counts only if EVERY rep passed, so flakiness shows up.
    all_reps_passed = sum(all(rep.passed for rep in reps) for reps in by_case.values())
    reps_per_case = max(len(reps) for reps in by_case.values())
    lines.append(f"pass^{reps_per_case}: {all_reps_passed}/{len(by_case)} cases passed every rep")
    advisor_errors = sum(any(c.name == "advisor_error" for c in result.checks) for result in results)
    lines.append(f"advisor errors: {advisor_errors}")
    lines.append(f"judge errors: {sum(result.judge_error is not None for result in results)}")
    total_cost = sum(result.advisor_cost_usd + result.judge_cost_usd for result in results)
    lines.append(f"total cost: ${total_cost:.4f}")
    lines.append(f"median latency: {statistics.median(result.latency_s for result in results):.1f}s")
    lines.append(
        "Note: the query planner's call is not counted (AdvisorResult.usage covers only the advisor loop)."
    )
    return "\n".join(lines)
