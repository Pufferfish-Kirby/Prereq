"""
Tests for scripts/parse_requirements.py, the offline job that turns prerequisite
text and program requirement lines into checked structured data.

Mocking boundary: the Anthropic client only. Every test passes a MagicMock whose
messages.create / messages.batches.* return SimpleNamespace objects shaped like
SDK responses, so no real API call (or cost) can happen. Everything else is
real: the prompt builders, the validator from requirements_data, the file
writes (into tmp_path) and the cost arithmetic.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import parse_requirements as pr  # noqa: E402


# ── Fake SDK replies ────────────────────────────────────────────────────────
def _usage(input_tokens: int = 1000, output_tokens: int = 200) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens, output_tokens=output_tokens,
        cache_read_input_tokens=None, cache_creation_input_tokens=None,
    )


def _message(payload: dict | str, *, stop_reason: str = "end_turn", usage=None) -> SimpleNamespace:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    # Sonnet 5.5 always thinks, so the text block is not first in the content.
    content = [SimpleNamespace(type="thinking", thinking="", signature="s"), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage or _usage())


def _prereq_payload(expr: str | None, notes: list[str] | None = None, unparsed: list[str] | None = None) -> dict:
    return {"expr": expr, "notes": notes or [], "unparsed": unparsed or []}


def _tmp_paths(tmp_path: Path, courses: list[dict], programs: list[dict]) -> pr.Paths:
    courses_file = tmp_path / "courses.json"
    programs_file = tmp_path / "programs.json"
    courses_file.write_text(json.dumps(courses), encoding="utf-8")
    programs_file.write_text(json.dumps(programs), encoding="utf-8")
    return pr.Paths(
        courses=courses_file,
        programs=programs_file,
        prereq_out=tmp_path / "prereq_trees.json",
        program_out=tmp_path / "program_requirements_structured.json",
        batch_file=tmp_path / "batch.json",
    )


_PROGRAM = {
    "program_code": "ASMIN1478",
    "name": "Economics Minor (Arts Program)",
    "type": "Minor",
    "completion_requirements": {
        "summary": "Program Course Requirements: 4.0 credits",
        "first_year": {"credits": "2.0", "heading": "First Year (2.0 credits)",
                       "requirements": ["(ECO101H1 and ECO102H1) OR ECO105Y1", "CSC108H1"], "notes": ["ignored note"]},
        "upper_years": {"credits": None, "heading": "Third and Higher Years (1.0 credit)",
                        "requirements": ["1.0 credit from 300+ level ECO courses", "Complete the capstone."],
                        "notes": []},
    },
}
_COURSES = [
    {"code": "A100H1", "prerequisites": "CSC108H1/ CSC110Y1"},
    {"code": "A101H1", "prerequisites": "CSC108H1/ CSC110Y1"},  # duplicate string: parsed once
    {"code": "A102H1", "prerequisites": "None"},
    {"code": "A103H1", "prerequisites": "ECO100Y1 and 4.0 credits"},
    {"code": "A104H1", "prerequisites": ""},
]


# ── Which strings need the model ────────────────────────────────────────────
def test_plan_work_parses_plain_strings_in_code_and_sends_the_rest_to_the_model(tmp_path):
    work = pr.plan_work(_tmp_paths(tmp_path, _COURSES, [_PROGRAM]))
    assert set(work.deterministic_prereqs) == {"CSC108H1/ CSC110Y1", "None"}
    # Empty prerequisites aren't strings to parse at all; "and"/credits need the model.
    assert work.llm_prereqs == ["ECO100Y1 and 4.0 credits"]
    assert work.deterministic_prereqs["None"].tree is None
    assert work.deterministic_prereqs["CSC108H1/ CSC110Y1"].parse_status == "ok"


def test_hardest_looking_strings_sort_first():
    easy = "ECO100Y1 and 4.0 credits"
    hard = "(ECO101H1(63%), ECO102H1(63%))/ ECO105Y1(80%); students in the BMS program must have a B+ average [see note]"
    assert pr.hardest_first([easy, hard]) == [hard, easy]


# ── Program lines ───────────────────────────────────────────────────────────
def test_program_lines_carry_their_section_and_skip_notes(tmp_path):
    job = pr.plan_work(_tmp_paths(tmp_path, _COURSES, [_PROGRAM])).programs[0]
    texts = [line.text for line in job.lines]
    assert texts == [
        "(ECO101H1 and ECO102H1) OR ECO105Y1",
        "CSC108H1",
        "1.0 credit from 300+ level ECO courses",
        "Complete the capstone.",
    ]
    assert "ignored note" not in " ".join(texts)
    assert job.lines[0].section == "first_year"
    assert job.lines[2].heading == "Third and Higher Years (1.0 credit)"


def test_program_lines_without_courses_or_credits_are_unstructured_without_a_model_call(tmp_path):
    job = pr.plan_work(_tmp_paths(tmp_path, _COURSES, [_PROGRAM])).programs[0]
    # "Complete the capstone." names nothing checkable, so no model tokens are spent on it.
    assert job.resolved[4].rule.kind == "unstructured"
    # A lone code is plain notation: parsed in code.
    assert job.resolved[2].rule.kind == "course_set"
    assert [line.text for line in job.to_ask] == [
        "(ECO101H1 and ECO102H1) OR ECO105Y1",
        "1.0 credit from 300+ level ECO courses",
    ]


def test_program_dict_requirements_and_groups_become_lines():
    program = {
        "program_code": "X1", "name": "X",
        "completion_requirements": {
            "summary": "",
            "upper_years": {
                "heading": "Later years", "credits": "3.0", "requirements": [],
                "description": "3.0 credits from the groups below:",
                "groups": [{"name": "Group A", "courses": "CSC209H1; any 300-level CSC course"}],
                "criteria": ["at least 1.0 credit from Group A"],
                "integrative_activity": "Take one of CSC301H1, CSC302H1.",
            },
            "requirements": [{"text": "Take one of", "options": [["CSC108H1"], ["CSC110Y1", "CSC111H1"]]}],
        },
    }
    lines = pr.program_lines(program)
    assert [line.text for line in lines] == [
        "3.0 credits from the groups below:",
        "Group A: CSC209H1; any 300-level CSC course",
        "at least 1.0 credit from Group A",
        "Take one of CSC301H1, CSC302H1.",
        "Take one of: CSC108H1 OR (CSC110Y1, CSC111H1)",
    ]
    assert [line.id for line in lines] == [1, 2, 3, 4, 5]


def test_big_programs_are_split_into_chunks_of_lines():
    program = {"program_code": "BIG1", "name": "Big",
               "completion_requirements": {"summary": "", "requirements": [f"ECO{n}H1 OR ECO{n + 1}H1" for n in range(100, 250)]}}
    job = pr.plan_job(program)
    chunks = pr.chunk_lines(job.to_ask)
    assert len(chunks) == 3 and all(len(chunk) <= pr.LINES_PER_REQUEST for chunk in chunks)
    # Every line lands in exactly one chunk.
    assert sorted(line.id for chunk in chunks for line in chunk) == sorted(line.id for line in job.to_ask)


# ── Request building ────────────────────────────────────────────────────────
def test_prereq_request_uses_sonnet_structured_output_without_banned_params():
    params = pr.build_prereq_request("ECO100Y1 and 4.0 credits")
    assert params["model"] == "claude-sonnet-5-5"
    # Sonnet 5.5 rejects sampling parameters and prefills with a 400.
    assert not {"temperature", "top_p", "top_k"} & set(params)
    assert params["messages"][-1]["role"] == "user"
    assert "ECO100Y1 and 4.0 credits" in params["messages"][-1]["content"]
    fmt = params["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]) == {"expr", "notes", "unparsed"}
    assert params["max_tokens"] >= 8000  # thinking shares this budget


def test_program_request_lists_numbered_lines_with_their_headings(tmp_path):
    job = pr.plan_work(_tmp_paths(tmp_path, _COURSES, [_PROGRAM])).programs[0]
    params = pr.build_program_request(job, job.to_ask)
    prompt = params["messages"][-1]["content"]
    assert "Economics Minor" in prompt
    assert "[1] (first_year · First Year (2.0 credits))" in prompt
    assert "[3] (upper_years · Third and Higher Years (1.0 credit))" in prompt
    schema = params["output_config"]["format"]["schema"]
    item = schema["properties"]["lines"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])


# ── Reading replies ─────────────────────────────────────────────────────────
def test_reply_with_a_valid_expression_becomes_an_ok_entry():
    source = "ECO100Y1 and 4.0 credits"
    entry = pr.entry_from_message(source, _message(_prereq_payload("ECO100Y1", ["4.0 credits"])))
    assert entry.parse_status == "ok"
    assert entry.notes == ["4.0 credits"]


def test_reply_with_an_unparsed_clause_is_partial():
    source = "SOC201H1, and 1.0 credit from SOC251H1, SOC252H1"
    entry = pr.entry_from_message(source, _message(_prereq_payload("SOC201H1", [], ["1.0 credit from SOC251H1, SOC252H1"])))
    assert entry.parse_status == "partial"
    assert entry.unparsed


def test_reply_that_invents_a_course_is_failed_and_the_tree_dropped():
    entry = pr.entry_from_message("ECO100Y1", _message(_prereq_payload("any(ECO100Y1, ECO999H1)")))
    assert entry.parse_status == "failed"
    assert entry.tree is None


@pytest.mark.parametrize(
    "message",
    [
        _message("not json at all"),
        _message({"expr": "all(", "notes": [], "unparsed": []}),  # malformed expression
        _message({"wrong": "shape"}),
        _message(_prereq_payload("ECO100Y1"), stop_reason="refusal"),
        _message(_prereq_payload("ECO100Y1"), stop_reason="max_tokens"),  # JSON may be cut off
    ],
)
def test_unusable_replies_are_failed_entries_not_exceptions(message):
    # One bad reply must never abort a long paid run.
    entry = pr.entry_from_message("ECO100Y1", message)
    assert entry.parse_status == "failed"
    assert entry.problems


def test_program_reply_maps_line_ids_and_downgrades_unsafe_rules(tmp_path):
    job = pr.plan_work(_tmp_paths(tmp_path, _COURSES, [_PROGRAM])).programs[0]
    reply = _message({"lines": [
        {"id": 1, "kind": "course_set", "expr": "any(all(ECO101H1, ECO102H1), ECO105Y1)", "credits": None,
         "departments": [], "min_level": None, "max_level": None, "codes": [], "exclude_codes": [], "group": None},
        # Claims 2.0 credits from MAT, neither of which the line says: must be rejected.
        {"id": 3, "kind": "credits_from", "expr": None, "credits": 2.0,
         "departments": ["MAT"], "min_level": 300, "max_level": None, "codes": [], "exclude_codes": [], "group": None},
    ]})
    result = pr.apply_program_reply(job, job.to_ask, reply)
    by_id = {line.id: req for line, req in zip(job.lines, pr.assemble(job, result).requirements)}
    assert by_id[1].rule.kind == "course_set"
    assert by_id[3].rule.kind == "unstructured"
    assert by_id[2].rule.kind == "course_set"  # the deterministic lone code
    assert by_id[4].rule.kind == "unstructured"


def test_program_reply_missing_a_line_leaves_it_unstructured(tmp_path):
    job = pr.plan_work(_tmp_paths(tmp_path, _COURSES, [_PROGRAM])).programs[0]
    result = pr.apply_program_reply(job, job.to_ask, _message({"lines": []}))
    requirements = pr.assemble(job, result).requirements
    assert [r.rule.kind for r in requirements] == ["unstructured", "course_set", "unstructured", "unstructured"]
    assert "no answer" in requirements[0].rule.reason


def test_program_reply_for_a_failed_call_marks_every_asked_line_unstructured(tmp_path):
    job = pr.plan_work(_tmp_paths(tmp_path, _COURSES, [_PROGRAM])).programs[0]
    result = pr.apply_program_reply(job, job.to_ask, _message("garbage"))
    assert all(req.rule.kind == "unstructured" for req in pr.assemble(job, result).requirements if req.source_text != "CSC108H1")


# ── Cost ────────────────────────────────────────────────────────────────────
def test_cost_uses_sonnet_prices_and_halves_for_batches():
    usage = _usage(input_tokens=1_000_000, output_tokens=100_000)
    # $2/M in + $10/M out = $2 + $1.
    assert pr.message_cost(usage) == pytest.approx(3.0)
    assert pr.message_cost(usage, batch=True) == pytest.approx(1.5)


def test_cost_counts_cache_tokens_and_tolerates_none():
    usage = SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_input_tokens=1_000_000, cache_creation_input_tokens=None)
    assert pr.message_cost(usage) == pytest.approx(0.1)


# ── Pilot ───────────────────────────────────────────────────────────────────
def test_pilot_makes_one_sync_call_per_string_and_writes_nothing(tmp_path):
    paths = _tmp_paths(tmp_path, _COURSES, [_PROGRAM])
    client = MagicMock()
    client.messages.create.return_value = _message(_prereq_payload("ECO100Y1", ["4.0 credits"]))
    lines: list[str] = []
    summary = pr.run_pilot(client, pr.plan_work(paths), prereq_count=5, program_count=0, out=lines.append)
    assert client.messages.create.call_count == 1  # only one string needs the model
    assert summary["status_counts"] == {"ok": 1}
    assert summary["cost"] > 0
    assert not paths.prereq_out.exists() and not paths.program_out.exists()
    assert any("ECO100Y1" in line for line in lines)


# ── Batch submit / collect ──────────────────────────────────────────────────
def test_submit_records_the_batch_id_and_refuses_to_resubmit(tmp_path):
    paths = _tmp_paths(tmp_path, _COURSES, [_PROGRAM])
    client = MagicMock()
    client.messages.batches.create.return_value = SimpleNamespace(id="msgbatch_123")
    work = pr.plan_work(paths)
    pr.submit_batch(client, work, paths)
    requests = client.messages.batches.create.call_args.kwargs["requests"]
    ids = [request["custom_id"] for request in requests]
    assert ids == ["prereq-0", "program-ASMIN1478-0"]
    assert json.loads(paths.batch_file.read_text())["batch_id"] == "msgbatch_123"
    # A second submit would pay twice for the same work: it must refuse.
    with pytest.raises(RuntimeError, match="already submitted"):
        pr.submit_batch(client, work, paths)
    assert client.messages.batches.create.call_count == 1


def _batch_result(custom_id: str, message=None, result_type: str = "succeeded") -> SimpleNamespace:
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type=result_type, message=message))


def _ended_client(results: list) -> MagicMock:
    client = MagicMock()
    client.messages.batches.retrieve.return_value = SimpleNamespace(
        processing_status="ended", request_counts=SimpleNamespace(processing=0, succeeded=len(results), errored=0)
    )
    client.messages.batches.results.return_value = iter(results)
    return client


def test_collect_writes_both_files_with_every_string_and_program(tmp_path):
    paths = _tmp_paths(tmp_path, _COURSES, [_PROGRAM])
    pr.submit_batch(_batch_client(), pr.plan_work(paths), paths)
    client = _ended_client([
        _batch_result("prereq-0", _message(_prereq_payload("ECO100Y1", ["4.0 credits"]))),
        _batch_result("program-ASMIN1478-0", _message({"lines": [
            {"id": 1, "kind": "course_set", "expr": "any(all(ECO101H1, ECO102H1), ECO105Y1)", "credits": None,
             "departments": [], "min_level": None, "max_level": None, "codes": [], "exclude_codes": [], "group": None},
            {"id": 3, "kind": "credits_from", "expr": None, "credits": 1.0, "departments": ["ECO"], "min_level": 300,
             "max_level": None, "codes": [], "exclude_codes": [], "group": None},
        ]})),
    ])
    summary = pr.collect_batch(client, pr.plan_work(paths), paths)
    prereqs = json.loads(paths.prereq_out.read_text(encoding="utf-8"))["entries"]
    # Deterministic entries and model entries land in one file, one per distinct string.
    assert sorted(entry["source_text"] for entry in prereqs) == sorted(
        ["CSC108H1/ CSC110Y1", "None", "ECO100Y1 and 4.0 credits"]
    )
    programs = json.loads(paths.program_out.read_text(encoding="utf-8"))["programs"]
    assert [rule["rule"]["kind"] for rule in programs[0]["requirements"]] == [
        "course_set", "course_set", "credits_from", "unstructured",
    ]
    assert summary["status_counts"]["ok"] == 3
    assert summary["cost"] > 0


def _batch_client() -> MagicMock:
    client = MagicMock()
    client.messages.batches.create.return_value = SimpleNamespace(id="msgbatch_abc")
    return client


def test_collect_before_the_batch_ends_writes_nothing(tmp_path):
    paths = _tmp_paths(tmp_path, _COURSES, [_PROGRAM])
    pr.submit_batch(_batch_client(), pr.plan_work(paths), paths)
    client = MagicMock()
    client.messages.batches.retrieve.return_value = SimpleNamespace(
        processing_status="in_progress", request_counts=SimpleNamespace(processing=2, succeeded=0, errored=0)
    )
    assert pr.collect_batch(client, pr.plan_work(paths), paths) is None
    assert not paths.prereq_out.exists()
    client.messages.batches.results.assert_not_called()


def test_collect_marks_errored_and_missing_requests_as_failed(tmp_path):
    paths = _tmp_paths(tmp_path, _COURSES, [_PROGRAM])
    pr.submit_batch(_batch_client(), pr.plan_work(paths), paths)
    # prereq-0 errored; the program request has no result at all.
    client = _ended_client([_batch_result("prereq-0", None, result_type="errored")])
    summary = pr.collect_batch(client, pr.plan_work(paths), paths)
    entries = {e["source_text"]: e for e in json.loads(paths.prereq_out.read_text(encoding="utf-8"))["entries"]}
    assert entries["ECO100Y1 and 4.0 credits"]["parse_status"] == "failed"
    assert summary["status_counts"]["failed"] == 1
    programs = json.loads(paths.program_out.read_text(encoding="utf-8"))["programs"]
    assert {r["rule"]["kind"] for r in programs[0]["requirements"] if r["source_text"] != "CSC108H1"} == {"unstructured"}


def test_collect_refuses_when_the_data_changed_since_submit(tmp_path):
    paths = _tmp_paths(tmp_path, _COURSES, [_PROGRAM])
    pr.submit_batch(_batch_client(), pr.plan_work(paths), paths)
    # A new string needing the model would shift custom_ids onto the wrong text.
    changed = _COURSES + [{"code": "Z100H1", "prerequisites": "AAA100H1 and BBB100H1"}]
    changed_paths = _tmp_paths(tmp_path, changed, [_PROGRAM])
    with pytest.raises(RuntimeError, match="changed since"):
        pr.collect_batch(_ended_client([]), pr.plan_work(changed_paths), changed_paths)
