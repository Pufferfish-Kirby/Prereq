"""
Tests for the /chat endpoint: blocking-call handling, the edit-and-resend
persistence order, history-aware course context, and truncation handling.

Mocks claude_client.messages.create (the real Anthropic network boundary) and
the two search functions main.py calls (the seam to the Voyage-backed
retrieval layer), so these tests exercise main.py's real request flow and
chat_db's real SQL — against a throwaway SQLite file, never myuoft.db.
"""
import inspect
from types import SimpleNamespace
from unittest.mock import patch

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient

import chat_db
import main

DEVICE = "test-device-0000000000000000000000"


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Point chat_db at a temp file so tests can't touch the real chat history.
    monkeypatch.setattr(chat_db, "DB_PATH", tmp_path / "test.db")
    chat_db.init_db()
    # Empty retrieval results keep requests offline (no Voyage calls).
    with patch("main.search_by_message", return_value=[]), \
         patch("main.search_programs_by_message", return_value=[]):
        yield TestClient(main.app)


def _claude_reply(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    # Haiku 5.5 replies usually lead with an empty thinking block, so the fake
    # does too — this is what broke the old content[0].text read.
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=None,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


def _post_chat(client: TestClient, **body) -> "httpx.Response":
    return client.post("/chat", json=body, headers={"X-Device-Id": DEVICE})


def test_chat_handler_is_sync_so_blocking_calls_dont_stall_the_server():
    # Regression: an `async def` handler running blocking Claude/Voyage/sqlite
    # calls froze the event loop for every other request.
    assert not inspect.iscoroutinefunction(main.chat)


def test_reply_text_is_read_past_the_leading_thinking_block(client):
    with patch.object(main.claude_client.messages, "create", return_value=_claude_reply("Try CSC108.")):
        response = _post_chat(client, message="intro CS course?")

    assert response.status_code == 200
    assert response.json()["response"] == "Try CSC108."


def test_failed_claude_call_during_edit_keeps_stored_history(client):
    # Regression: the edited message's tail used to be deleted BEFORE the
    # Claude call, so an API failure permanently wiped those messages.
    session_id = chat_db.create_session(owner_id=DEVICE)["id"]
    first_user_id, _ = chat_db.save_exchange(session_id, "first question", "first answer")

    api_error = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))
    with patch.object(main.claude_client.messages, "create", side_effect=api_error):
        response = _post_chat(
            client, message="edited question", session_id=session_id, edit_message_id=first_user_id
        )

    assert response.status_code == 502
    stored = [m["content"] for m in chat_db.get_messages(session_id)]
    assert stored == ["first question", "first answer"]


def test_successful_edit_replaces_the_tail_and_retitles_the_session(client):
    session_id = chat_db.create_session(owner_id=DEVICE)["id"]
    first_user_id, _ = chat_db.save_exchange(session_id, "first question", "first answer")
    chat_db.save_exchange(session_id, "second question", "second answer")

    with patch.object(main.claude_client.messages, "create", return_value=_claude_reply("new answer")):
        response = _post_chat(
            client, message="edited question", session_id=session_id, edit_message_id=first_user_id
        )

    assert response.status_code == 200
    stored = [m["content"] for m in chat_db.get_messages(session_id)]
    assert stored == ["edited question", "new answer"]
    # Editing the very first message empties the session, so the title should
    # follow the edited text rather than keep the stale original.
    titles = {s["id"]: s["title"] for s in chat_db.list_sessions(DEVICE)}
    assert titles[session_id] == "edited question"


def test_follow_up_reinjects_courses_named_earlier_in_the_conversation(client):
    # The reported bug: "put those into my breadth categories" has no course
    # codes, so retrieval on the latest message alone dropped the courses being
    # discussed. Short codes ("CSC108") must expand to catalog codes ("CSC108H1").
    history = [
        {"role": "user", "content": "I've taken CSC108 and PHL100Y1"},
        {"role": "assistant", "content": "Nice, those are solid first-year picks."},
    ]
    with patch.object(main.claude_client.messages, "create", return_value=_claude_reply("ok")) as create:
        _post_chat(client, message="put those into my breadth categories", history=history)

    system_prompt = create.call_args.kwargs["system"]
    assert "CSC108H1" in system_prompt
    assert "PHL100Y1" in system_prompt


def test_system_prompt_states_the_breadth_rules():
    # The model hedged on breadth because the prompt named the categories but
    # never gave the 4.0-credit rule, and rule 1 forbade stating it from memory.
    assert "1.0 credit in each of\n  any 4 of the 5 categories" in main.ADVISOR_SYSTEM_PROMPT
    assert "sanitize all user input" not in main.ADVISOR_SYSTEM_PROMPT


def test_truncated_reply_is_flagged_instead_of_saved_as_complete(client):
    session_id = chat_db.create_session(owner_id=DEVICE)["id"]
    reply = _claude_reply("Year 1: CSC108, MAT137, ...", stop_reason="max_tokens")
    with patch.object(main.claude_client.messages, "create", return_value=reply):
        response = _post_chat(client, message="make me a 4 year plan", session_id=session_id)

    assert "cut off" in response.json()["response"]
    assert "cut off" in chat_db.get_messages(session_id)[-1]["content"]


# ── Query guard wiring ─────────────────────────────────────────────────────
def test_guard_notes_reach_the_system_prompt_before_course_context(client):
    # MAT137Y1 is genuinely missing from the catalog — the advisor must be told.
    with patch.object(main.claude_client.messages, "create", return_value=_claude_reply("ok")) as create:
        _post_chat(client, message="should I take MAT137?")
    system_prompt = create.call_args.kwargs["system"]
    assert "QUERY CHECK" in system_prompt
    assert "MAT137 is not in Prereq's course data" in system_prompt


def test_search_receives_normalized_text_and_checked_filters(client):
    with patch("main.search_by_message", return_value=[]) as search, \
         patch.object(main.claude_client.messages, "create", return_value=_claude_reply("ok")):
        _post_chat(client, message="is csc 108 a BR5 course?")
    args, kwargs = search.call_args
    assert args[0] == "is CSC108 a BR5 course?"  # split code joined before search
    assert kwargs["detect_filters"] is False
    assert kwargs["breadth_categories"] == {5}


def test_whitespace_only_message_is_rejected_without_calling_claude(client):
    with patch.object(main.claude_client.messages, "create") as create:
        response = _post_chat(client, message="   \n ")
    assert response.status_code == 400
    create.assert_not_called()


def test_overlong_message_is_rejected_with_a_readable_detail(client):
    response = _post_chat(client, message="x" * 4001)
    assert response.status_code == 422
    # The frontend's readErrorMessage() shows detail[].msg, so it must be a string.
    assert isinstance(response.json()["detail"][0]["msg"], str)
