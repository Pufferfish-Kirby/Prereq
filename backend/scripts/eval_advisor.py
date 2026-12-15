"""
eval_advisor.py - run the advisor eval suite (cases in evals/cases.py).

Each case goes through main._answer (the same pipeline /chat uses), then free
hard checks, then an Opus judge on the rubric. Results are written as JSONL
to backend/evals/results/ and summarized with per-case pass rates and pass^k.

Usage (from backend/, with the venv's Python):
    python scripts/eval_advisor.py                    # all cases, with judge
    python scripts/eval_advisor.py --only G3          # one case by id
    python scripts/eval_advisor.py --category safety  # one category
    python scripts/eval_advisor.py --reps 3           # repeat each case (pass^3)
    python scripts/eval_advisor.py --no-judge         # hard checks only, no Opus cost
    python scripts/eval_advisor.py --no-tools         # baseline: context only
    python scripts/eval_advisor.py --model claude-sonnet-5-5
    python scripts/eval_advisor.py --question "..."   # ad-hoc, generic checks only

Cost: this makes real API calls (advisor, plus the Opus judge unless
--no-judge). The summary prints the total.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make backend/ importable when run as `python scripts/eval_advisor.py`.
sys.path.insert(0, str(Path(__file__).parent.parent))

from evals.cases import CASES, CATEGORIES, EvalCase  # noqa: E402
from evals.runner import PRICES, CaseResult, run_case, summarize  # noqa: E402

RESULTS_DIR = Path(__file__).parent.parent / "evals" / "results"


def _static_prefix_tokens(main_module, model: str, use_tools: bool) -> int:
    """
    Count the tokens in the cached prefix (tools + static prompt block).

    A prefix under the model's minimum cacheable size is silently never
    cached, so this checks it clears that bar. count_tokens is free.
    """
    import advisor_tools

    prompt = main_module.ADVISOR_SYSTEM_PROMPT if use_tools else main_module._BASE_ADVISOR_PROMPT
    request = {
        "model": model,
        "system": [{"type": "text", "text": prompt}],
        # count_tokens needs a message; one character adds ~1 token.
        "messages": [{"role": "user", "content": "x"}],
    }
    if use_tools:
        request["tools"] = advisor_tools.TOOLS
    return main_module.claude_client.messages.count_tokens(**request).input_tokens


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="advisor model (default: Haiku 5.5)")
    parser.add_argument("--no-tools", action="store_true", help="send no tools (baseline)")
    parser.add_argument("--only", default=None, help="run only the case with this id (e.g. G3)")
    parser.add_argument("--category", choices=CATEGORIES, default=None, help="run only this category")
    parser.add_argument("--reps", type=int, default=1, help="repeat each case N times (default 1)")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge (hard checks only)")
    parser.add_argument("--question", default=None, help="run one ad-hoc question (generic checks, no judge)")
    return parser.parse_args()


def _select_cases(args: argparse.Namespace) -> list[EvalCase]:
    if args.question:
        # Ad-hoc: no rubric or constraints, so only the generic checks apply.
        return [EvalCase(id="adhoc", category="adhoc", question=args.question)]
    cases = CASES
    if args.only:
        cases = [case for case in cases if case.id.upper() == args.only.upper()]
        if not cases:
            sys.exit(f"No case with id {args.only!r}. Ids: {', '.join(case.id for case in CASES)}")
    if args.category:
        cases = [case for case in cases if case.category == args.category]
    return cases


def _jsonable(result: CaseResult) -> dict:
    # asdict handles the dataclasses; the pydantic verdict needs model_dump.
    record = dataclasses.asdict(result)
    record["judge"] = result.judge.model_dump() if result.judge else None
    return record


def _print_failure(result: CaseResult) -> None:
    print(f"- {result.case_id} (rep {result.rep}): {result.answer[:300]!r}")
    for check in result.checks:
        if not check.passed:
            print(f"    check {check.name}: {check.detail}")
    if result.judge_error:
        print(f"    judge error: {result.judge_error}")
    if result.judge:
        for criterion in result.judge.criteria:
            if not criterion.passed:
                print(f"    rubric FAIL: {criterion.criterion} -- {criterion.reason}")


def main() -> None:
    args = _parse_args()
    model = args.model or "claude-haiku-5-5"
    # Validate before importing main or calling anything: a typo costs nothing.
    if model not in PRICES:
        sys.exit(f"Unknown model {model!r}: no price known. Choose from: {', '.join(PRICES)}")
    if args.reps < 1:
        sys.exit("--reps must be at least 1")
    cases = _select_cases(args)

    # Windows consoles default to a legacy code page; answers contain em dashes.
    sys.stdout.reconfigure(encoding="utf-8")

    # Imported after arg parsing: importing main loads the catalog and warms
    # the embedding index, which takes a few seconds and calls Voyage.
    import anthropic

    import main as app_main
    from evals.checks import catalog_and_program_codes

    use_tools = not args.no_tools
    judge_client = None if args.no_judge or args.question else anthropic.Anthropic()

    def answer_fn(message, history, *, model, use_tools):
        # Case history is plain dicts; _answer wants ChatMessage objects.
        turns = [app_main.ChatMessage(role=turn["role"], content=turn["content"]) for turn in history]
        return app_main._answer(message, turns, model=model, use_tools=use_tools)

    print(f"Model: {model}   tools: {'on' if use_tools else 'off'}   judge: {'on' if judge_client else 'off'}")
    print(f"Static cached prefix: {_static_prefix_tokens(app_main, model, use_tools)} tokens")
    print(f"{len(cases)} case(s) x {args.reps} rep(s)\n")

    # Computed once per run, not per case.
    known = catalog_and_program_codes()
    results: list[CaseResult] = []
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{stamp}-{model}.jsonl"
    # Each line is written and flushed as its case finishes, so Ctrl-C or a
    # crash keeps everything already paid for.
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            for rep in range(args.reps):
                result = run_case(
                    case, rep, answer_fn=answer_fn, judge_client=judge_client,
                    data=app_main._ADVISOR_DATA, model=model, use_tools=use_tools, known=known,
                )
                results.append(result)
                handle.write(json.dumps(_jsonable(result)) + "\n")
                handle.flush()
                print(f"{'PASS' if result.passed else 'FAIL'} {case.id} rep {rep} ({result.latency_s:.1f}s)")
                if args.question:
                    print(result.answer)

    print("\n" + "=" * 78)
    print(summarize(results))
    failures = [result for result in results if not result.passed]
    if failures:
        print("\nFAILURES")
        for result in failures:
            _print_failure(result)
    print(f"\nResults: {path}")


if __name__ == "__main__":
    main()
