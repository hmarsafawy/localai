"""Conversations at `POST /chat` and `/conversations`, against `FAKE_SERVER`
(fakes.py), which counts a token a word."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import routes.inference_router as inference_router
from services.conversations import Reply, conversation_store, title_from
from services.database import database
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


def test_a_client_that_leaves_doesnt_lose_the_reply(
    service: LlamaServerService, library: FakeLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reply that isn't streamed is written and saved whole even so, and
    can be read later."""
    monkeypatch.setattr(inference_router, "servers", service)
    monkeypatch.setattr(inference_router, "proxy", local_proxy())
    monkeypatch.delenv("LOCALAI_API_KEY", raising=False)
    # 5 words at 0.2 s each: a reply that takes a second.
    library.add(reply="one two three four five", word_seconds=0.2)
    running(service)
    with app_served() as url, httpx.Client(trust_env=False, timeout=httpx.Timeout(5, read=0.3)) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post(f"{url}/chat", json={"content": "Count to five"})
        deadline = time.monotonic() + 5
        while not conversation_store.summaries() and time.monotonic() < deadline:
            time.sleep(0.02)
    [summary] = conversation_store.summaries()
    assert summary.message_count == 2
    assert conversation_store.history(summary.id).messages[1] == assistant("one two three four five")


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
        ({"content": "Hello", "tools": []}, "`tools` can't be sent to /chat"),
        ({"content": "Hello", "stream": True}, "/chat doesn't stream yet"),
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
