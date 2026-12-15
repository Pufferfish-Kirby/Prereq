"""
Tests for advisor_tools: the three lookup tools and the manual tool-use loop.

Mocking boundary: only the Anthropic client's messages.create is faked (a
MagicMock returning SimpleNamespace replies shaped like SDK Message objects).
Everything else is real — the real course catalog, the real QueryGuard and
the real program data — so a tool result here is exactly what Claude would
read. Course searches use filter-only queries (no topic words), which rank
the filtered pool deterministically without calling Voyage, so these tests
stay offline.
"""
import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import advisor_tools
from advisor_tools import TOOLS, CatalogData, answer, run_tool
from program_data import load_programs
from query_guard import QueryGuard
from scoring import _filter_by_breadth, courses as course_catalog

_CODE_LINE_RE = re.compile(r"^- ([A-Z]{3}\d{3}[HY]\d) —", re.MULTILINE)


@pytest.fixture(scope="module")
def data() -> CatalogData:
    # Built once per module: QueryGuard indexes the whole catalog on init.
    return CatalogData(
        courses=course_catalog,
        code_to_course={c.get_course_code(): c for c in course_catalog},
        guard=QueryGuard(course_catalog),
        programs=load_programs(),
    )


# ── Fake reply builders ─────────────────────────────────────────────────────
def _thinking() -> SimpleNamespace:
    # Haiku 5.5 always thinks; the block's text is empty by default.
    return SimpleNamespace(type="thinking", thinking="", signature="sig")


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _tool_use(block_id: str, name: str, tool_input: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def _reply(*blocks, stop_reason: str = "end_turn", usage=None) -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, stop_details=None, content=list(blocks), usage=usage)


def _fake_client(*replies) -> MagicMock:
    client = MagicMock()
    client.messages.create.side_effect = list(replies)
    return client


def _search_args(**overrides) -> dict:
    # Strict mode makes Claude send every key, nulls included; mirror that.
    args = {
        "query": "", "breadth_categories": None, "year": None, "no_prereqs": False,
        "term": None, "difficulty": None, "exclude_codes": None, "top_n": None,
    }
    args.update(overrides)
    return args


_SYSTEM = [{"type": "text", "text": "You are an advisor."}]
_MESSAGES = [{"role": "user", "content": "Tell me about CSC108."}]


# ── Tool definitions ────────────────────────────────────────────────────────
def test_tool_schemas_are_strict_and_list_every_property_as_required():
    # Strict mode rejects a schema whose optional fields aren't in `required`,
    # so optional params must be nullable *and* required.
    assert [tool["name"] for tool in TOOLS] == [
        "search_courses", "get_course", "get_program", "check_prereqs", "program_progress",
    ]
    for tool in TOOLS:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


# ── run_tool: course search ─────────────────────────────────────────────────
def test_search_returns_only_breadth3_courses_with_no_prerequisites(data):
    # The original screenshot bug, asked through the tool instead of prefetch.
    text, is_error = run_tool("search_courses", _search_args(breadth_categories=[3], no_prereqs=True), data)
    codes = _CODE_LINE_RE.findall(text)
    breadth3 = {c.get_course_code() for c in _filter_by_breadth(data.courses, {3})}
    assert not is_error
    assert codes
    for code in codes:
        assert code in breadth3
        assert not data.code_to_course[code].get_prerequisites().strip()


def test_search_caps_top_n_at_ten(data):
    # A model asking for 50 results would flood its own context window.
    text, _ = run_tool("search_courses", _search_args(year=1, top_n=50), data)
    assert len(_CODE_LINE_RE.findall(text)) == 10


def test_search_skips_excluded_codes(data):
    # "Any others?" — Claude passes what it already showed so it gets new options.
    first, _ = run_tool("search_courses", _search_args(breadth_categories=[3], no_prereqs=True, top_n=3), data)
    shown = _CODE_LINE_RE.findall(first)
    second, _ = run_tool(
        "search_courses",
        _search_args(breadth_categories=[3], no_prereqs=True, top_n=3, exclude_codes=shown),
        data,
    )
    assert not set(shown) & set(_CODE_LINE_RE.findall(second))


def test_bad_term_comes_back_as_a_readable_error(data):
    # search_courses raises ValueError for an unknown term; the tool must turn
    # that into an error result Claude can correct, not a 500.
    text, is_error = run_tool("search_courses", _search_args(term="Autumn"), data)
    assert is_error
    assert "Unknown term" in text


def test_unexpected_exception_inside_a_tool_becomes_an_error_result(data):
    # Any bug in a tool must cost one tool call, never the whole request.
    with patch.object(advisor_tools, "search_courses", side_effect=RuntimeError("boom")):
        text, is_error = run_tool("search_courses", _search_args(year=1), data)
    assert is_error
    assert "search_courses" in text


def test_unknown_tool_name_is_an_error(data):
    text, is_error = run_tool("delete_everything", {}, data)
    assert is_error
    assert "delete_everything" in text


# ── run_tool: course lookup ─────────────────────────────────────────────────
def test_get_course_returns_the_formatted_block(data):
    # A short code expands to the catalog code, like it does in chat messages.
    text, is_error = run_tool("get_course", {"code": "CSC108"}, data)
    assert not is_error
    assert "- CSC108H1 —" in text
    assert "Prerequisites:" in text


def test_unknown_code_is_an_error_with_the_guards_suggestions(data):
    # CSC999H1 doesn't exist; Claude should see nearby real codes it can
    # look up instead of guessing what the student meant.
    text, is_error = run_tool("get_course", {"code": "CSC999H1"}, data)
    assert is_error
    suggestions = data.guard.check("CSC999H1").suggestions["CSC999H1"]
    assert suggestions
    assert all(code in text for code in suggestions)


def test_retired_code_returns_its_replacements_not_an_error(data):
    # MAT137Y1 was retired; the useful answer is its replacements' real data.
    text, is_error = run_tool("get_course", {"code": "MAT137Y1"}, data)
    assert not is_error
    assert "retired" in text
    assert "- MAT148H1 —" in text


def test_text_that_isnt_a_course_code_is_an_error(data):
    # Claude sometimes passes a topic; point it at search_courses instead.
    text, is_error = run_tool("get_course", {"code": "intro programming"}, data)
    assert is_error
    assert "search_courses" in text


# ── run_tool: program lookup ────────────────────────────────────────────────
def test_get_program_by_exact_code(data):
    text, is_error = run_tool("get_program", {"code_or_name": "asmaj1689"}, data)
    assert not is_error
    assert "Computer Science Major" in text
    assert "Enrolment requirements:" in text


def test_get_program_by_exact_name_needs_no_search(data):
    # An exact (case-insensitive) name match skips semantic search entirely.
    name = next(p.name for p in data.programs if p.program_code == "ASMAJ1689")
    with patch.object(advisor_tools, "search_programs_by_message") as search:
        text, is_error = run_tool("get_program", {"code_or_name": name.upper()}, data)
    search.assert_not_called()
    assert not is_error
    assert "(ASMAJ1689)" in text


# ── The loop ────────────────────────────────────────────────────────────────
def test_tool_use_then_final_answer_passes_thinking_back_unchanged(data):
    first = _reply(
        _thinking(), _tool_use("toolu_1", "get_course", {"code": "CSC108H1"}), stop_reason="tool_use"
    )
    client = _fake_client(first, _reply(_thinking(), _text("Take CSC108H1.")))

    result = answer(client, _SYSTEM, _MESSAGES, data=data)

    assert result.text == "Take CSC108H1."
    assert result.stop_reason == "end_turn"
    assert result.tool_calls == [{"name": "get_course", "input": {"code": "CSC108H1"}}]
    assert client.messages.create.call_count == 2
    second_messages = client.messages.create.call_args_list[1].kwargs["messages"]
    # The assistant turn must be the reply's own content object, untouched:
    # rebuilding it would drop or alter the thinking block, which the API rejects.
    assert second_messages[1]["role"] == "assistant"
    assert second_messages[1]["content"] is first.content
    tool_result = second_messages[2]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["tool_use_id"] == "toolu_1"
    assert "- CSC108H1 —" in tool_result["content"]
    assert "is_error" not in tool_result


def test_request_shape_on_every_call(data):
    client = _fake_client(_reply(_text("ok")))
    answer(client, _SYSTEM, _MESSAGES, data=data)
    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["max_tokens"] == 16000
    assert kwargs["output_config"] == {"effort": "high"}
    assert kwargs["tools"] is TOOLS
    assert kwargs["tool_choice"] == {"type": "auto"}
    assert kwargs["timeout"] == 60
    # Both are 400s on Haiku 5.5: sampling params and an assistant prefill.
    assert "temperature" not in kwargs
    assert kwargs["messages"][-1]["role"] == "user"


def test_parallel_tool_calls_get_one_user_message_with_all_results(data):
    # Splitting results across messages teaches the model to stop calling in parallel.
    first = _reply(
        _tool_use("toolu_a", "get_course", {"code": "CSC108H1"}),
        _tool_use("toolu_b", "get_course", {"code": "CSC148H1"}),
        stop_reason="tool_use",
    )
    client = _fake_client(first, _reply(_text("done")))
    answer(client, _SYSTEM, _MESSAGES, data=data)
    results = client.messages.create.call_args_list[1].kwargs["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]


def test_tool_budget_forces_a_final_answer_after_four_rounds(data):
    # A model that keeps calling tools must still get one last, tool-free turn.
    replies = [
        _reply(_tool_use(f"toolu_{i}", "get_course", {"code": "CSC108H1"}), stop_reason="tool_use")
        for i in range(5)
    ]
    client = _fake_client(*replies)

    answer(client, _SYSTEM, _MESSAGES, data=data)

    calls = client.messages.create.call_args_list
    assert len(calls) == 5
    assert [c.kwargs["tool_choice"] for c in calls[:4]] == [{"type": "auto"}] * 4
    assert calls[-1].kwargs["tool_choice"] == {"type": "none"}
    # Tools stay declared on the last call: the history holds tool_use blocks,
    # and removing tools would also change the cached prefix.
    assert calls[-1].kwargs["tools"] is TOOLS
    last_user = calls[-1].kwargs["messages"][-1]["content"]
    assert last_user[-1] == {"type": "text", "text": advisor_tools.TOOL_BUDGET_NOTE}


def test_unknown_code_reaches_claude_as_an_error_result(data):
    first = _reply(_tool_use("toolu_x", "get_course", {"code": "CSC999H1"}), stop_reason="tool_use")
    client = _fake_client(first, _reply(_text("I don't have CSC999H1.")))
    answer(client, _SYSTEM, _MESSAGES, data=data)
    tool_result = client.messages.create.call_args_list[1].kwargs["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True


def test_refusal_on_the_final_call_is_returned_to_the_caller(data):
    # /chat turns a refusal into a friendly 422, so the loop must surface it.
    first = _reply(_tool_use("toolu_1", "get_course", {"code": "CSC108H1"}), stop_reason="tool_use")
    client = _fake_client(first, _reply(stop_reason="refusal"))
    result = answer(client, _SYSTEM, _MESSAGES, data=data)
    assert result.stop_reason == "refusal"
    assert result.text == ""


def test_text_is_read_only_from_the_final_response(data):
    # Preamble written before a tool call ("Let me check…") isn't the answer.
    first = _reply(
        _text("Let me check."), _tool_use("toolu_1", "get_course", {"code": "CSC108H1"}),
        stop_reason="tool_use",
    )
    client = _fake_client(first, _reply(_text("CSC108H1 has no prerequisites.")))
    result = answer(client, _SYSTEM, _MESSAGES, data=data)
    assert result.text == "CSC108H1 has no prerequisites."


def test_usage_is_summed_across_rounds_and_missing_usage_counts_as_zero(data):
    usage = SimpleNamespace(
        input_tokens=100, output_tokens=20, cache_read_input_tokens=2000, cache_creation_input_tokens=None
    )
    first = _reply(_tool_use("toolu_1", "get_course", {"code": "CSC108H1"}), stop_reason="tool_use", usage=usage)
    client = _fake_client(first, _reply(_text("ok"), usage=usage))
    result = answer(client, _SYSTEM, _MESSAGES, data=data)
    assert result.usage["input_tokens"] == 200
    assert result.usage["cache_read_input_tokens"] == 4000
    # None from the API (or no usage at all on a fake) must not crash the sum.
    assert result.usage["cache_creation_input_tokens"] == 0


def test_no_tools_mode_sends_a_plain_request(data):
    # The eval's baseline: same model and prompt, but no tools in the request.
    client = _fake_client(_reply(_text("ok")))
    answer(client, _SYSTEM, _MESSAGES, data=data, use_tools=False)
    kwargs = client.messages.create.call_args.kwargs
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


def test_model_override_threads_through_every_call(data):
    first = _reply(_tool_use("toolu_1", "get_course", {"code": "CSC108H1"}), stop_reason="tool_use")
    client = _fake_client(first, _reply(_text("ok")))
    answer(client, _SYSTEM, _MESSAGES, data=data, model="claude-sonnet-5-5")
    assert {c.kwargs["model"] for c in client.messages.create.call_args_list} == {"claude-sonnet-5-5"}


def test_callers_message_list_is_not_mutated(data):
    # /chat passes its own list; the loop's tool turns belong to this answer only.
    messages = list(_MESSAGES)
    first = _reply(_tool_use("toolu_1", "get_course", {"code": "CSC108H1"}), stop_reason="tool_use")
    answer(_fake_client(first, _reply(_text("ok"))), _SYSTEM, messages, data=data)
    assert messages == _MESSAGES
