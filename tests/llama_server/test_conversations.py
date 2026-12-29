"""Conversations at `POST /chat` and `/conversations`, against `FAKE_SERVER`
(fakes.py), which counts a token a word."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import routes.inference_router as inference_router
from models.conversations import Conversation
from services.conversations import (
    ConversationBusyError,
    ConversationNotFoundError,
    Reply,
    ReplyRecorder,
    conversation_store,
    title_from,
)
from services.database import database
from services.history_fit import REPLY_LIMIT_FIELDS
from services.llama_servers import LlamaServerService
from tests.llama_server.fakes import FakeLibrary, app_served, last_request, local_proxy, running

GEMMA = "ggml-org/tinygemma3-GGUF"


def send(api: TestClient, content: str, **fields: Any) -> httpx.Response:
    return api.post("/chat", json={"content": content, **fields})


def started(api: TestClient, content: str, **fields: Any) -> str:
    response = send(api, content, **fields)
    assert response.status_code == 200, response.text
    return response.json()["conversation_id"]


def sent_messages(model: Path) -> list[dict[str, str]]:
    """The messages llama-server was sent last."""
    return json.loads(last_request(model)["body"])["messages"]


def conversation(api: TestClient, conversation_id: str) -> dict[str, Any]:
    response = api.get(f"/conversations/{conversation_id}")
    assert response.status_code == 200, response.text
    return response.json()


def said(api: TestClient, conversation_id: str) -> list[tuple[str, str]]:
    return [(message["role"], message["content"]) for message in conversation(api, conversation_id)["messages"]]


def user(content: str) -> dict[str, str]:
    return {"role": "user", "content": content}


def assistant(content: str) -> dict[str, str]:
    return {"role": "assistant", "content": content}


def test_a_message_without_an_id_starts_a_conversation(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply="Hello Sam")
    server = running(service)
    response = send(api, "My name is Sam.")
    assert response.status_code == 200, response.text
    reply = response.json()
    conversation_id = reply["conversation_id"]
    assert response.headers["conversation-id"] == conversation_id
    assert reply["choices"][0]["message"]["content"] == "Hello Sam"
    assert sent_messages(model) == [user("My name is Sam.")]

    saved = conversation(api, conversation_id)
    assert (saved["title"], saved["model"], saved["message_count"]) == ("My name is Sam.", server.model_name, 2)
    question, answer = saved["messages"]
    assert (question["role"], question["content"], question["model"]) == ("user", "My name is Sam.", None)
    assert (answer["role"], answer["content"], answer["model"]) == ("assistant", "Hello Sam", server.model_name)
    # A token a word: the 4 of the question, and the 2 of the reply.
    assert (answer["finish_reason"], answer["prompt_tokens"], answer["completion_tokens"]) == ("stop", 4, 2)
    asked, replied = (datetime.fromisoformat(message["created_at"]) for message in saved["messages"])
    assert asked <= replied == datetime.fromisoformat(saved["updated_at"])


def test_a_message_with_an_id_goes_on_from_the_history(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply="Noted")
    running(service)
    conversation_id = started(api, "My name is Sam.")
    response = send(api, "What is my name?", conversation_id=conversation_id)
    assert response.status_code == 200, response.text
    assert response.json()["conversation_id"] == conversation_id
    assert sent_messages(model) == [user("My name is Sam."), assistant("Noted"), user("What is my name?")]
    send(api, "And again?", conversation_id=conversation_id)
    assert sent_messages(model) == [
        user("My name is Sam."),
        assistant("Noted"),
        user("What is my name?"),
        assistant("Noted"),
        user("And again?"),
    ]
    assert [summary["id"] for summary in api.get("/conversations").json()] == [conversation_id]
    assert conversation(api, conversation_id)["message_count"] == 6


def test_the_system_prompt_comes_first_and_stays(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply="Hi")
    running(service)
    conversation_id = started(api, "Hello", system="Be brief.")
    system = {"role": "system", "content": "Be brief."}
    assert sent_messages(model) == [system, user("Hello")]
    send(api, "Again", conversation_id=conversation_id)
    assert sent_messages(model) == [system, user("Hello"), assistant("Hi"), user("Again")]
    assert said(api, conversation_id)[0] == ("system", "Be brief.")

    refused = send(api, "Now be long", conversation_id=conversation_id, system="Be long.")
    assert refused.status_code == 422
    assert "`system` can only start a conversation" in refused.text
    assert conversation(api, conversation_id)["message_count"] == 5


def test_the_model_is_the_conversations_unless_another_is_named(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply="From Qwen")
    library.add(GEMMA, "Q8_0", reply="From Gemma")
    qwen = running(service)
    gemma = running(service, repo_id=GEMMA)

    # With two running, a new conversation has to say which.
    response = send(api, "Hello")
    assert response.status_code == 404
    assert response.json()["error"]["message"].startswith("Several models are running")

    conversation_id = started(api, "Hello", model=gemma.model_name)
    reply = send(api, "Again", conversation_id=conversation_id).json()
    assert reply["choices"][0]["message"]["content"] == "From Gemma"
    reply = send(api, "And you?", conversation_id=conversation_id, model=qwen.model_name).json()
    assert reply["choices"][0]["message"]["content"] == "From Qwen"
    saved = conversation(api, conversation_id)
    assert saved["model"] == qwen.model_name
    assert [message["model"] for message in saved["messages"]] == [
        None,
        gemma.model_name,
        None,
        gemma.model_name,
        None,
        qwen.model_name,
    ]

    # Once its model has stopped, the reply says which are running.
    service.stop(qwen.id)
    response = send(api, "Still there?", conversation_id=conversation_id)
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert f"{qwen.model_name} isn't running. Running: {gemma.model_name}" in error["message"]


def test_without_a_model_the_only_one_running_replies(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    response = send(api, "Hello")
    assert response.status_code == 404
    assert response.json()["error"]["message"].startswith("No model is running")
    library.add()
    server = running(service)
    conversation_id = started(api, "Hello")
    assert conversation(api, conversation_id)["model"] == server.model_name


def test_llama_servers_errors_come_back_and_nothing_is_saved(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply="Fine")
    library.add(GEMMA, "Q8_0", reply_error="the request exceeds the available context size")
    good = running(service)
    bad = running(service, repo_id=GEMMA)

    response = send(api, "Hello", model=bad.model_name)
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "the request exceeds the available context size"
    assert api.get("/conversations").json() == []

    conversation_id = started(api, "Hello", model=good.model_name)
    assert send(api, "Again", conversation_id=conversation_id, model=bad.model_name).status_code == 400
    assert said(api, conversation_id) == [("user", "Hello"), ("assistant", "Fine")]
    assert conversation(api, conversation_id)["model"] == good.model_name
    # The conversation was let go, so it can just be sent again.
    assert send(api, "Again", conversation_id=conversation_id).status_code == 200


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        ({"raw_reply": "not json"}, "'s reply isn't a chat completion: Expecting value"),
        ({"raw_reply": '{"choices": []}'}, "'s reply isn't a chat completion: it has no `choices[0].message`"),
        ({"cut_reply": True}, " stopped before it finished replying"),
    ],
)
def test_a_reply_that_isnt_one_is_502_and_saves_nothing(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, behaviour: dict, message: str
) -> None:
    library.add(**behaviour)
    server = running(service)
    response = send(api, "Hello")
    assert response.status_code == 502
    assert response.json()["error"]["message"].startswith(server.model_name + message)
    assert api.get("/conversations").json() == []


def test_a_conversation_that_isnt_there_is_404(api: TestClient) -> None:
    missing = "0" * 32
    response = send(api, "Hello", conversation_id=missing)
    assert response.status_code == 404
    assert response.json()["error"] == {
        "message": f"No conversation {missing}.",
        "type": "invalid_request_error",
        "param": None,
        "code": "conversation_not_found",
    }
    assert api.get(f"/conversations/{missing}").status_code == 404
    assert api.delete(f"/conversations/{missing}").status_code == 404


def test_a_conversation_replies_to_one_message_at_a_time(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add()
    running(service)
    conversation_id = started(api, "Hello")
    # As while a reply to it is being written.
    with conversation_store.hold(conversation_id):
        response = send(api, "Again", conversation_id=conversation_id)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "conversation_busy"
        assert api.delete(f"/conversations/{conversation_id}").status_code == 409
        # Others aren't held up.
        assert send(api, "Hello").status_code == 200
    assert send(api, "Again", conversation_id=conversation_id).status_code == 200


@pytest.fixture
def served(service: LlamaServerService, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The app at a real address, running `service`'s models: only a real
    server sees a client leave. Yields its URL."""
    monkeypatch.setattr(inference_router, "servers", service)
    monkeypatch.setattr(inference_router, "proxy", local_proxy())
    monkeypatch.delenv("LOCALAI_API_KEY", raising=False)
    with app_served() as url:
        yield url


def eventually[T](check: Callable[[], T | None], timeout: float = 5) -> T:
    """What `check` returns once it's something, for what the app does after
    the client has gone."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.02)
    raise AssertionError(f"{check.__name__} didn't come true within {timeout} s")


def saved(conversation_id: str) -> Callable[[], Conversation | None]:
    def conversation_saved() -> Conversation | None:
        try:
            return conversation_store.get(conversation_id)
        except ConversationNotFoundError:
            return None

    return conversation_saved


def let_go(conversation_id: str) -> Callable[[], bool]:
    def conversation_let_go() -> bool:
        try:
            with conversation_store.hold(conversation_id):
                return True
        except ConversationBusyError:
            return False

    return conversation_let_go


@pytest.mark.parametrize("path", ["/chat", "/v1/chat/completions"])
def test_a_client_that_leaves_stops_a_reply_that_isnt_streamed(
    served: str, service: LlamaServerService, library: FakeLibrary, path: str
) -> None:
    # 5 words at 0.2 s each: a reply that takes a second.
    model = library.add(reply="one two three four five", word_seconds=0.2)
    running(service)
    body = {"content": "Count to five"} if path == "/chat" else {"messages": [user("Count to five")]}
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(5, read=0.4)) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post(f"{served}{path}", json=body)
        # Let go before the reply would have been finished, so the next message can follow.
        eventually(lambda: not conversation_store._busy, timeout=0.4)
    eventually(Path(f"{model}.cancelled").exists)
    # There's no telling how far it got, so nothing is kept.
    assert conversation_store.summaries() == []


@pytest.mark.parametrize(
    ("fields", "limits"),
    [
        ({}, {"max_tokens": 16_384}),
        ({"max_tokens": None}, {"max_tokens": 16_384}),
        ({"max_tokens": 50}, {"max_tokens": 50}),
        ({"max_tokens": -1}, {"max_tokens": -1}),
        ({"n_predict": 20}, {"n_predict": 20}),
        ({"max_completion_tokens": 30_000}, {"max_completion_tokens": 30_000}),
    ],
)
def test_a_reply_has_a_limit_unless_the_request_sets_one(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, fields: dict[str, Any], limits: dict[str, int]
) -> None:
    model = library.add()
    running(service)
    started(api, "Hello", **fields)
    sent = json.loads(last_request(model)["body"])
    assert {name: sent[name] for name in REPLY_LIMIT_FIELDS if name in sent} == limits


def test_conversations_are_listed_newest_first(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add()
    running(service)
    first, second, third = (started(api, f"Conversation {number}") for number in range(3))
    send(api, "Back to the first", conversation_id=first)
    listed = api.get("/conversations").json()
    assert [summary["id"] for summary in listed] == [first, third, second]
    assert [summary["message_count"] for summary in listed] == [4, 2, 2]
    assert "messages" not in listed[0]
    page = api.get("/conversations", params={"limit": 1, "offset": 1}).json()
    assert [summary["id"] for summary in page] == [third]
    assert api.get("/conversations", params={"limit": 0}).status_code == 422


def test_deleting_a_conversation_deletes_its_messages(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add()
    running(service)
    deleted = started(api, "Hello")
    kept = started(api, "Hello again")
    response = api.delete(f"/conversations/{deleted}")
    assert response.status_code == 204
    assert response.content == b""
    assert api.get(f"/conversations/{deleted}").status_code == 404
    with database.transaction() as connection:
        left = connection.execute("SELECT conversation_id FROM messages").fetchall()
    assert left == [(kept,), (kept,)]
    assert [summary["id"] for summary in api.get("/conversations").json()] == [kept]


def test_other_fields_go_on_to_llama_server(api: TestClient, service: LlamaServerService, library: FakeLibrary) -> None:
    model = library.add()
    server = running(service)
    send(api, "Hello", temperature=0.25, max_tokens=12, something_new={"a": [1, 2]})
    assert json.loads(last_request(model)["body"]) == {
        "temperature": 0.25,
        "max_tokens": 12,
        "something_new": {"a": [1, 2]},
        "model": server.model_name,
        "messages": [user("Hello")],
        "stream": False,
    }


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"content": "Hello", "messages": [user("Hello")]}, "`messages` can't be sent to /chat"),
        ({"content": "Hello", "prompt": "Hello"}, "`prompt` can't be sent to /chat"),
        ({"content": "Hello", "tools": [{"type": "function"}]}, "`tools` takes names from GET /tools: current_time"),
        ({"content": "Hello", "tools": ["rm"]}, "`tools` takes names"),
        ({"content": "Hello", "tool_choice": "required"}, "`tool_choice` can't be sent to /chat"),
        ({"content": " \n "}, "The message is empty."),
        ({}, "Field required"),
    ],
)
def test_what_chat_cant_take_is_refused(api: TestClient, body: dict, message: str) -> None:
    response = api.post("/chat", json=body)
    assert response.status_code == 422
    assert message in response.text


def test_reasoning_is_kept_but_not_sent_again(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply="Four", reasoning="Two and two make four.")
    running(service)
    conversation_id = started(api, "What is 2 + 2?")
    assert conversation(api, conversation_id)["messages"][1]["reasoning"] == "Two and two make four."
    send(api, "And 3 + 3?", conversation_id=conversation_id)
    assert sent_messages(model) == [user("What is 2 + 2?"), assistant("Four"), user("And 3 + 3?")]


def test_chat_and_conversations_need_the_api_key(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAI_API_KEY", "app-secret")
    assert send(api, "Hello").status_code == 401
    for method in ("GET", "DELETE"):
        response = api.request(method, "/conversations/" + "0" * 32)
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "invalid_api_key"
    assert api.get("/conversations").status_code == 401
    assert api.get("/conversations", headers={"Authorization": "Bearer app-secret"}).status_code == 200


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("  Hello\n\tthere  ", "Hello there"),
        ("a" * 80, "a" * 80),
        # Cut where a word ends.
        ("word " * 30, "word " * 15 + "word…"),
        # Cut inside a word, so back to the space before it.
        (
            "Please summarise the attached quarterly report and list the most important findings first",
            "Please summarise the attached quarterly report and list the most important…",
        ),
        # Unless that would lose more than half the title.
        ("See https://example.com/" + "x" * 100, "See https://example.com/" + "x" * 55 + "…"),
    ],
)
def test_a_title_is_the_first_message_cut_at_a_word(text: str, title: str) -> None:
    assert title_from(text) == title
    assert len(title_from(text)) <= 80


@pytest.mark.parametrize(
    ("completion", "reply"),
    [
        (
            {
                "choices": [{"finish_reason": "length", "message": {"content": "Hi", "reasoning_content": "Hmm"}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1},
            },
            Reply("Hi", "Hmm", "length", 9, 1),
        ),
        # All but the text can be missing, and the text is empty when the
        # model called a tool instead.
        ({"choices": [{"message": {"content": None, "reasoning_content": ""}}]}, Reply("")),
        ({"choices": [{"message": {"content": "Hi"}}], "usage": "odd"}, Reply("Hi")),
    ],
)
def test_a_reply_is_read_from_llama_servers_completion(completion: dict, reply: Reply) -> None:
    assert Reply.from_completion(completion) == reply


@pytest.mark.parametrize(
    "completion", [[], {}, {"choices": []}, {"choices": [{}]}, {"choices": [{"message": {"content": 3}}]}]
)
def test_what_isnt_a_completion_is_refused(completion: Any) -> None:
    with pytest.raises(ValueError):
        Reply.from_completion(completion)


# Streamed replies


def streamed(api: TestClient, content: str, **fields: Any) -> tuple[str, list[dict[str, Any]]]:
    """Sends a message with `"stream": true`. Returns the conversation's id and
    the chunks that came, before `[DONE]`."""
    with api.stream("POST", "/chat", json={"content": content, "stream": True, **fields}) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = [line for line in response.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    return response.headers["conversation-id"], [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]


def test_a_streamed_reply_is_passed_on_and_saved(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply="Hello Sam", reasoning="They said their name.")
    server = running(service)
    conversation_id, chunks = streamed(api, "My name is Sam.")
    assert json.loads(last_request(model)["body"])["stream"] is True
    # As llama-server sent them: the id is only in the header.
    assert all("conversation_id" not in chunk for chunk in chunks)
    assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks) == "Hello Sam "

    question, answer = conversation(api, conversation_id)["messages"]
    assert (question["role"], question["content"]) == ("user", "My name is Sam.")
    assert (answer["content"], answer["reasoning"]) == ("Hello Sam ", "They said their name. ")
    assert (answer["model"], answer["finish_reason"]) == (server.model_name, "stop")
    # From the last chunk's timings, a token a word: the prompt's 1 found in
    # the cache and 3 read, and the reply's 4 thoughts and 2 words.
    assert (answer["prompt_tokens"], answer["completion_tokens"]) == (4, 6)

    send(api, "What is my name?", conversation_id=conversation_id)
    assert sent_messages(model) == [user("My name is Sam."), assistant("Hello Sam "), user("What is my name?")]


def test_usage_is_passed_on_when_the_client_asks_for_it(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply="Hi")
    running(service)
    conversation_id, chunks = streamed(api, "Hello there", stream_options={"include_usage": True})
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["prompt_tokens"] == 2
    reply = conversation(api, conversation_id)["messages"][1]
    assert (reply["prompt_tokens"], reply["completion_tokens"]) == (2, 1)


def test_a_streamed_request_that_fails_gets_the_error_and_saves_nothing(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply_error="the request exceeds the available context size")
    running(service)
    response = send(api, "Hello", stream=True)
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "the request exceeds the available context size"
    assert api.get("/conversations").json() == []


def test_a_conversation_is_held_until_its_streamed_reply_is_saved(
    served: str, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply=" ".join(["word"] * 20), word_seconds=0.05)
    running(service)
    with httpx.Client(trust_env=False) as client:
        with client.stream("POST", f"{served}/chat", json={"content": "Count", "stream": True}) as response:
            conversation_id = response.headers["conversation-id"]
            # Before it's saved, even: a new conversation is held too.
            again = client.post(f"{served}/chat", json={"conversation_id": conversation_id, "content": "Again"})
            assert again.status_code == 409
            assert again.json()["error"]["code"] == "conversation_busy"
            response.read()
        # The stream ends once the reply is saved and the conversation let go.
        again = client.post(f"{served}/chat", json={"conversation_id": conversation_id, "content": "Again"})
        assert again.status_code == 200, again.text


def test_a_client_that_leaves_keeps_what_came_as_stopped(
    served: str, service: LlamaServerService, library: FakeLibrary
) -> None:
    # 200 words at 0.05 s each: a reply that takes 10 seconds.
    model = library.add(reply=" ".join(f"word{number}" for number in range(200)), word_seconds=0.05)
    running(service)
    with httpx.Client(trust_env=False) as client:
        with client.stream("POST", f"{served}/chat", json={"content": "Count", "stream": True}) as response:
            conversation_id = response.headers["conversation-id"]
            assert next(response.iter_lines()).startswith("data: ")
    # llama-server was told to stop, as the client left.
    eventually(Path(f"{model}.cancelled").exists)
    reply = eventually(saved(conversation_id)).messages[1]
    assert reply.finish_reason == "stopped"
    assert reply.content.startswith("word0 ")
    assert len(reply.content.split()) < 200


def test_a_server_that_dies_partway_leaves_what_came_as_interrupted(
    served: str, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply=" ".join(f"word{number}" for number in range(200)), word_seconds=0.05, crashes=True)
    running(service)
    with httpx.Client(trust_env=False) as client:
        with client.stream("POST", f"{served}/chat", json={"content": "Count", "stream": True}) as response:
            conversation_id = response.headers["conversation-id"]
            lines = response.iter_lines()
            assert next(lines).startswith("data: ")
            Path(f"{model}.crash").touch()
            # The stream ends when llama-server does, without `[DONE]`.
            assert "data: [DONE]" not in list(lines)
    reply = eventually(saved(conversation_id)).messages[1]
    assert reply.finish_reason == "interrupted"
    assert reply.content.startswith("word0 ")
    assert len(reply.content.split()) < 200


def test_a_client_that_leaves_before_anything_comes_saves_nothing(
    served: str, service: LlamaServerService, library: FakeLibrary
) -> None:
    # The model thinks for 2 seconds before its first word.
    library.add(think_seconds=2)
    running(service)
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(5, read=0.3)) as client:
        with client.stream("POST", f"{served}/chat", json={"content": "Hello", "stream": True}) as response:
            conversation_id = response.headers["conversation-id"]
            with pytest.raises(httpx.ReadTimeout):
                next(response.iter_lines())
    # Once the app has let go of the conversation, it has decided what to keep.
    eventually(let_go(conversation_id))
    assert conversation_store.summaries() == []


STREAM = b"".join(
    [
        b'data: {"choices":[{"index":0,"finish_reason":null,"delta":{"role":"assistant","content":null}}]}\n\n',
        b'data: {"choices":[{"index":0,"finish_reason":null,"delta":{"reasoning_content":"Hmm."}}]}\n\n',
        b'data: {"choices":[{"index":0,"finish_reason":null,"delta":{"content":"Hello"}}]}\n\n',
        # Text that's more than a byte a character, which a cut can split.
        b'data: {"choices":[{"index":0,"finish_reason":null,"delta":{"content":" caf\xc3\xa9"}}]}\n\n',
        (
            b'data: {"choices":[{"index":0,"finish_reason":"stop","delta":{}}],'
            b'"timings":{"cache_n":31,"prompt_n":1,"predicted_n":8}}\n\n'
        ),
        b"data: [DONE]\n\n",
    ]
)


@pytest.mark.parametrize("stream", [STREAM, STREAM.replace(b"\n", b"\r\n")], ids=["lf", "crlf"])
@pytest.mark.parametrize("size", [1, 7, len(STREAM) * 2])
def test_a_streamed_reply_is_read_however_its_pieces_are_cut(stream: bytes, size: int) -> None:
    recorder = ReplyRecorder()
    for start in range(0, len(stream), size):
        recorder.feed(stream[start : start + size])
    # The whole prompt is what was in the cache and what was read: 31 + 1.
    assert recorder.reply("stopped") == Reply("Hello café", "Hmm.", "stop", 32, 8)


def test_usage_counts_over_timings() -> None:
    recorder = ReplyRecorder()
    recorder.feed(
        b'data: {"choices":[{"finish_reason":"length","delta":{"content":"Hi"}}],'
        b'"timings":{"cache_n":0,"prompt_n":5,"predicted_n":1}}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\n'
    )
    assert recorder.reply("stopped") == Reply("Hi", None, "length", 7, 2)


def test_a_reply_cut_short_is_what_came() -> None:
    recorder = ReplyRecorder()
    # The last line never finished.
    recorder.feed(b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\ndata: {"choices":[{"delta":{"content":"lo"')
    assert recorder.reply("interrupted") == Reply("Hel", finish_reason="interrupted")


def test_a_prompt_isnt_counted_from_timings_without_the_cache() -> None:
    recorder = ReplyRecorder()
    recorder.feed(b'data: {"choices":[{"finish_reason":"stop","delta":{}}],"timings":{"prompt_n":5,"predicted_n":3}}\n')
    # Without `cache_n`, `prompt_n` may be only the part that wasn't cached.
    assert recorder.reply("stopped") == Reply("", None, "stop", None, 3)


@pytest.mark.parametrize(
    "stream",
    [b"", b'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n', b": a comment\n\nnot sse\n"],
)
def test_when_nothing_came_there_is_no_reply(stream: bytes) -> None:
    recorder = ReplyRecorder()
    recorder.feed(stream)
    assert recorder.reply("stopped") is None


# Fitting the history into the context. At a context of 40 and without a limit
# on the reply, a quarter is kept for it: 40 // 4 = 10, which leaves 30 for the
# prompt. A token a word, so each turn here is 10: a five-word message and the
# fake's five-word reply.
REPLY = "the reply has five words"


def five_words(name: str) -> str:
    return f"turn {name} has five words"


def omitted(response: httpx.Response) -> int:
    return int(response.headers["conversation-omitted-messages"])


def requests_to(model: Path, path: str) -> list[dict[str, Any]]:
    """The bodies of what llama-server was sent at `path`."""
    lines = Path(f"{model}.requests.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(request["body"]) for request in map(json.loads, lines) if request["path"] == path]


def test_the_oldest_turns_are_left_out_once_the_history_outgrows_the_context(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply=REPLY)
    running(service, context_size=40)
    first = send(api, five_words("one"))
    conversation_id = first.json()["conversation_id"]
    assert omitted(first) == 0
    # A new conversation has no history to count.
    assert requests_to(model, "/apply-template") == []

    # 10 + 5, then 20 + 5, fit in 30.
    for name in ("two", "three"):
        assert omitted(send(api, five_words(name), conversation_id=conversation_id)) == 0
    # 30 + 5 doesn't, so the first turn is left out: 20 + 5.
    response = send(api, five_words("four"), conversation_id=conversation_id, temperature=0.5)
    assert omitted(response) == 2
    assert sent_messages(model) == [
        user(five_words("two")),
        assistant(REPLY),
        user(five_words("three")),
        assistant(REPLY),
        user(five_words("four")),
    ]
    assert response.json()["usage"]["prompt_tokens"] == 25
    # The conversation keeps them all.
    assert conversation(api, conversation_id)["message_count"] == 8
    # Counted as llama-server will read it: with the request's other fields,
    # which can change the template, and the special tokens it adds.
    assert requests_to(model, "/apply-template")[-1]["temperature"] == 0.5
    assert all(request["add_special"] is True for request in requests_to(model, "/tokenize"))

    # A reply limited to 20 tokens is kept 20, which leaves 20: the latest turn and the new message.
    response = send(api, five_words("five"), conversation_id=conversation_id, max_tokens=20)
    assert omitted(response) == 6
    assert sent_messages(model) == [user(five_words("four")), assistant(REPLY), user(five_words("five"))]


def test_the_system_prompt_and_the_new_message_are_always_sent(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply=REPLY)
    running(service, context_size=40)
    system = {"role": "system", "content": "Be brief."}
    conversation_id = started(api, five_words("one"), system="Be brief.")
    # 2 + 10 + 25 = 37 is more than 30, and 2 + 25 isn't.
    long = " ".join(["word"] * 25)
    response = send(api, long, conversation_id=conversation_id)
    assert omitted(response) == 2
    assert sent_messages(model) == [system, user(long)]

    # 2 + 35 = 37 doesn't leave the reply its 10 even alone. It fits the
    # context, though, so it goes without the history.
    longer = " ".join(["word"] * 35)
    response = send(api, longer, conversation_id=conversation_id)
    assert response.status_code == 200, response.text
    assert omitted(response) == 4
    assert sent_messages(model) == [system, user(longer)]


def test_a_message_longer_than_the_context_gets_llama_servers_error(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply=REPLY)
    running(service, context_size=40)
    conversation_id = started(api, five_words("one"))
    too_long = " ".join(["word"] * 41)
    response = send(api, too_long, conversation_id=conversation_id)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "exceed_context_size_error"
    # It went alone, and isn't saved.
    assert sent_messages(model) == [user(too_long)]
    assert conversation(api, conversation_id)["message_count"] == 2


def test_a_streamed_reply_says_how_many_were_left_out_too(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply=REPLY)
    # A quarter of 20 is 5, which leaves 15 for the prompt.
    running(service, context_size=20)
    conversation_id = started(api, five_words("one"))
    # 10 + 5 is just 15.
    assert omitted(send(api, five_words("two"), conversation_id=conversation_id)) == 0
    body = {"conversation_id": conversation_id, "content": five_words("three"), "stream": True}
    with api.stream("POST", "/chat", json=body) as response:
        assert response.status_code == 200, response.read()
        assert omitted(response) == 2
        response.read()
    assert sent_messages(model) == [user(five_words("two")), assistant(REPLY), user(five_words("three"))]


def test_without_a_count_the_whole_history_is_sent(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    """As to a llama-server without `/apply-template`: its reply then says if
    it's too long."""
    model = library.add(reply=REPLY, no_counting=True)
    running(service, context_size=40)
    conversation_id = started(api, five_words("one"))
    for name in ("two", "three"):
        send(api, five_words(name), conversation_id=conversation_id)
    # 30 + 5 would have left out the first turn.
    response = send(api, five_words("four"), conversation_id=conversation_id)
    assert response.status_code == 200, response.text
    assert omitted(response) == 0
    assert len(sent_messages(model)) == 7
