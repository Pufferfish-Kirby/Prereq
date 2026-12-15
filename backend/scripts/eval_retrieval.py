"""
eval_retrieval.py — score the pre-fetched context, with no advisor call.

For each case in evals/retrieval_cases.py it runs main._build_context (the same
retrieval /chat uses), pulls the course codes out of the course context, and
reports recall of the gold codes and precision against any constraints.

Usage (from backend/, with the venv's Python):
    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --no-planner          # baseline, guard only
    python scripts/eval_retrieval.py --top-n 20
    QUERY_REWRITER_MODEL=claude-haiku-5-5 QUERY_REWRITER_EFFORT=low python scripts/eval_retrieval.py

Cost: Voyage embedding calls, plus one planner call per message that names no
course code. The advisor model is never called.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Make backend/ importable when run as `python scripts/eval_retrieval.py`.
sys.path.insert(0, str(Path(__file__).parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-planner", action="store_true", help="skip the planner (guard + regex only) for a baseline")
    parser.add_argument("--top-n", type=int, default=None, help="override how many courses retrieval returns")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.no_planner:
        # Must be set before main reads it per call; env is how /chat's kill switch works too.
        os.environ["QUERY_REWRITER_ENABLED"] = "0"

    # Imported after arg parsing: importing main loads the catalog and warms
    # the embedding index, which takes a few seconds and calls Voyage.
    import main as app_main
    import scoring
    from evals.retrieval_cases import RETRIEVAL_CASES, constraint_precision, recall, retrieved_codes

    if args.top_n is not None:
        app_main._COURSE_CONTEXT_TOP_N = args.top_n

    import query_rewriter

    code_to_course = {c.get_course_code(): c for c in scoring.courses}
    recalls: list[float] = []
    precisions: list[float] = []
    seconds: list[float] = []

    planner = "off" if args.no_planner else f"{query_rewriter.rewriter_model()} ({query_rewriter.rewriter_effort()})"
    print(f"planner: {planner}   top_n: {app_main._COURSE_CONTEXT_TOP_N}")
    print(f"{'case':<5} {'recall':>7} {'precision':>10} {'secs':>5}  query")
    for case in RETRIEVAL_CASES:
        history = [app_main.ChatMessage(role=m["role"], content=m["content"]) for m in case.history]
        started = time.monotonic()
        _dynamic, course_context = app_main._build_context(case.query, history)
        seconds.append(time.monotonic() - started)
        retrieved = retrieved_codes(course_context)

        case_recall = recall(retrieved, case.must_include)
        recalls.append(case_recall)
        if case.constraints is not None:
            case_precision = constraint_precision(retrieved, code_to_course, case.constraints)
            precisions.append(case_precision)
            precision_text = f"{case_precision:.2f}"
        else:
            precision_text = "-"
        print(f"{case.id:<5} {case_recall:>7.2f} {precision_text:>10} {seconds[-1]:>5.1f}  {case.query}")

    print(f"\nmean recall: {sum(recalls) / len(recalls):.2f}")
    # Includes the Voyage embedding call, so compare runs to see the planner's added latency.
    print(f"mean seconds per message: {sum(seconds) / len(seconds):.2f}")
    if precisions:
        print(f"mean precision: {sum(precisions) / len(precisions):.2f}")


if __name__ == "__main__":
    main()
