"""
Benchmarks the RAG pipeline (program search -> course search -> Claude
generation) to get real latency numbers, rather than relying on the
hand-timed "~36s vs ~4s" memory of the Voyage migration.

Two modes, because they measure different things:

  local  Imports main.py's own functions in-process and times each stage
         with perf_counter(). No HTTP, no rate limit. Answers "where does
         the time go inside the pipeline?"

  prod   Sends real HTTP requests to the live Railway /chat endpoint and
         times only the total round trip (black-box) -- the same way the
         original 36s/4s numbers were observed, just with a stopwatch
         replaced by perf_counter(). Answers "what does a real user feel?"

Usage:
    python scripts/benchmark_rag_pipeline.py local --repeats 4
    python scripts/benchmark_rag_pipeline.py prod --url https://myuoft-production.up.railway.app --repeats 1
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import uuid
from pathlib import Path

# scripts/ is one level below backend/, where main.py and its sibling
# modules (scoring.py, embeddings.py, ...) live -- add that dir to the
# path so this script can be run from anywhere.
sys.path.insert(0, str(Path(__file__).parent.parent))

# 15 hand-written queries instead of a random/live sample: each one
# deliberately exercises a known code path (exact-code lookup, program+year
# detection, broad semantic search, breadth/difficulty filtering) so the
# results are explainable, not just a number.
QUERIES: list[dict] = [
    {"message": "I like machine learning and want a lighter workload", "history": []},
    {"message": "What courses are good for someone interested in AI?", "history": []},
    {"message": "prerequisites for CSC207", "history": []},          # the query you actually typed most
    {"message": "what are the prerequisites for CSC236H1", "history": []},
    {"message": "tell me about MAT137Y1", "history": []},
    {"message": "what do I need for second year CS specialist", "history": []},   # exercises the day-15 year-detector fix
    {"message": "what's required for a computer science major", "history": []},
    {"message": "I want to do a minor in statistics", "history": []},
    {"message": "what are some easy breadth courses", "history": []},
    {"message": "give me some hard courses in economics", "history": []},
    {"message": "second year requirements for math specialist", "history": []},
    {
        "message": "what about for third year",
        "history": [
            {"role": "user", "content": "I like machine learning"},
            {"role": "assistant", "content": "Great, here are some ML-adjacent courses to consider..."},
        ],
    },
    {"message": "I'm interested in psychology and neuroscience", "history": []},
    {"message": "CSC369H1 prerequisites and exclusions", "history": []},
    {"message": "what programs pair well with a CS specialist", "history": []},
]


def time_stage(fn, *args, **kwargs) -> tuple[object, float]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def run_local(repeats: int) -> dict:
    # Importing main.py runs its real startup path (load_dotenv, build the
    # Claude client, load the program catalog, warm the embedding indices)
    # so the functions we time here are the exact ones /chat calls in
    # production, not a re-implementation that could drift from them.
    from main import _build_course_context, _build_program_context, claude_client, ADVISOR_SYSTEM_PROMPT
    from scoring import _detect_year_level

    stage_times: dict[str, list[float]] = {"program_search": [], "course_search": [], "generation": [], "total": []}
    rows: list[dict] = []

    for _ in range(repeats):
        for q in QUERIES:
            message, history = q["message"], q["history"]

            (program_context, matched_programs), t_program = time_stage(_build_program_context, message)

            year = _detect_year_level(message)
            extra_codes: set[str] = set()
            if year is not None:
                for prog in matched_programs:
                    extra_codes.update(prog.get_course_codes_for_year(year))

            course_context, t_course = time_stage(_build_course_context, message, extra_codes=extra_codes)

            system_prompt = ADVISOR_SYSTEM_PROMPT
            if course_context:
                system_prompt += f"\n\n{course_context}"
            if program_context:
                system_prompt += f"\n\n{program_context}"
            messages = list(history) + [{"role": "user", "content": message}]

            _, t_generate = time_stage(
                claude_client.messages.create,
                model="claude-haiku-4-5",
                max_tokens=1024,
                system=system_prompt,
                messages=messages,
            )

            total = t_program + t_course + t_generate
            stage_times["program_search"].append(t_program)
            stage_times["course_search"].append(t_course)
            stage_times["generation"].append(t_generate)
            stage_times["total"].append(total)
            rows.append({
                "message": message,
                "program_search_s": round(t_program, 3),
                "course_search_s": round(t_course, 3),
                "generation_s": round(t_generate, 3),
                "total_s": round(total, 3),
            })
            print(f"[local] {total:6.2f}s total  (program {t_program:5.2f}s / course {t_course:5.2f}s / gen {t_generate:5.2f}s)  {message!r}")

    return {"mode": "local", "n": len(rows), "rows": rows, "summary": summarize(stage_times)}


def run_prod(url: str, repeats: int) -> dict:
    import httpx

    device_id = f"benchmark-{uuid.uuid4()}"
    totals: list[float] = []
    rows: list[dict] = []

    with httpx.Client(base_url=url.rstrip("/"), timeout=60.0) as client:
        for _ in range(repeats):
            for q in QUERIES:
                payload = {"message": q["message"], "history": q["history"], "session_id": None}
                start = time.perf_counter()
                resp = client.post("/chat", json=payload, headers={"X-Device-Id": device_id})
                elapsed = time.perf_counter() - start
                resp.raise_for_status()
                totals.append(elapsed)
                rows.append({"message": q["message"], "total_s": round(elapsed, 3)})
                print(f"[prod]  {elapsed:6.2f}s total  {q['message']!r}")
                # Stay well clear of the 20/minute limit on /chat -- 15 queries
                # at 1/sec is 15s of sleep, negligible next to the run itself.
                time.sleep(1.0)

    return {"mode": "prod", "n": len(rows), "rows": rows, "summary": summarize({"total": totals})}


def summarize(stage_times: dict[str, list[float]]) -> dict:
    out = {}
    for stage, values in stage_times.items():
        if not values:
            continue
        out[stage] = {
            "p50_s": round(statistics.median(values), 3),
            "p95_s": round(sorted(values)[int(len(values) * 0.95) - 1] if len(values) > 1 else values[0], 3),
            "mean_s": round(statistics.mean(values), 3),
            "n": len(values),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["local", "prod"])
    parser.add_argument("--url", default="https://myuoft-production.up.railway.app", help="Railway backend URL (prod mode only)")
    parser.add_argument("--repeats", type=int, default=4, help="How many times to run the full query set")
    parser.add_argument("--out", default=None, help="Path to write JSON results (defaults to benchmark_results_<mode>.json next to this script)")
    args = parser.parse_args()

    results = run_local(args.repeats) if args.mode == "local" else run_prod(args.url, args.repeats)

    out_path = Path(args.out) if args.out else Path(__file__).parent / f"benchmark_results_{args.mode}.json"
    out_path.write_text(json.dumps(results, indent=2))

    print("\n=== summary ===")
    print(json.dumps(results["summary"], indent=2))
    print(f"\nwrote {out_path}")
