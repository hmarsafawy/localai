"""Tools at `POST /chat` (services/chat_tools.py), against `FAKE_SERVER`
(fakes.py), which asks for the ones its `tool_rounds` say."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

import services.chat_tools as tools_module
from models.tools import ToolCall
from services.chat_tools import (
    GENERATE_IMAGE,
    MAX_TOOL_ROUNDS,
    TOOLS,
    Tool,
    ToolContext,
    ToolError,
    checked,
    run_tool,
    without_tool_calls,
)
from services.conversations import conversation_store
from services.history_fit import MAX_REPLY_TOKENS
from services.llama_servers import LlamaServerService
from tests.llama_server.fakes import FakeLibrary, app_served, running

TIME = "Tuesday 29 December 2026, 21:05:00 (UTC+09:00)"


class Place(BaseModel):
    timezone: str = ""


@pytest.fixture(autouse=True)
def tools(monkeypatch: pytest.MonkeyPatch) -> dict[str, Tool[Any]]:
    """`current_time` at a time that stands still, and a tool that fails."""

    async def current_time(arguments: Place, _: ToolContext) -> str:
        if arguments.timezone == "Mars":
            raise ToolError("there's no Mars time.")
        return TIME

    async def broken(arguments: Place, _: ToolContext) -> str:
        raise RuntimeError("secret detail")

    # It's there when an image model is, and is tested in test_image_generation.py.
    monkeypatch.delitem(TOOLS, GENERATE_IMAGE)
    monkeypatch.setitem(TOOLS, "current_time", Tool("current_time", "The time.", Place, current_time))
    monkeypatch.setitem(TOOLS, "broken", Tool("broken", "Fails.", Place, broken))
    return TOOLS


def asks(*calls: tuple[str, str], say: str = "") -> dict[str, Any]:
    return {"say": say, "calls": calls}


TOKYO = asks(("current_time", '{"timezone": "Asia/Tokyo"}'), say="Let me look.")


def chats(model: Path) -> list[dict[str, Any]]:
    """The chat requests llama-server was sent."""
    lines = Path(f"{model}.requests.jsonl").read_text(encoding="utf-8").splitlines()
    requests = [json.loads(line) for line in lines]
    return [json.loads(request["body"]) for request in requests if request["path"] == "/v1/chat/completions"]


def ask(api: TestClient, content: str = "Time in Tokyo?", **fields: Any) -> httpx.Response:
    return api.post("/chat", json={"content": content, **fields})


def messages(api: TestClient, conversation_id: str) -> list[dict[str, Any]]:
    return api.get(f"/conversations/{conversation_id}").json()["messages"]


def events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


ASKED = {
    "role": "assistant",
    "content": "Let me look.",
    "tool_calls": [
        {
            "id": "call-0-0",
            "type": "function",
            "function": {"name": "current_time", "arguments": '{"timezone": "Asia/Tokyo"}'},
        }
    ],
}
GOT = {"role": "tool", "tool_call_id": "call-0-0", "content": TIME}
DONE = {
    "id": "call-0-0",
    "name": "current_time",
    "arguments": '{"timezone": "Asia/Tokyo"}',
    "result": TIME,
    "failed": False,
}


def test_a_tool_is_run_and_the_model_goes_on(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply="It's 21:05", reasoning="Hmm", tool_rounds=[TOKYO])
    server = running(service)
    assert server.loaded is not None and server.loaded.tools
    response = ask(api)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "It's 21:05"
    assert body["tool_calls"] == [DONE]

    first, second = chats(model)
    assert [tool["function"]["name"] for tool in first["tools"]] == list(TOOLS)
    # Within the turn the model gets its reasoning back.
    question = {"role": "user", "content": "Time in Tokyo?"}
    assert second["messages"] == [question, {**ASKED, "reasoning_content": "Hmm"}, GOT]

    question_saved, asked, answer = messages(api, body["conversation_id"])
    assert (question_saved["role"], question_saved["tool_calls"]) == ("user", [])
    assert (asked["content"], asked["finish_reason"], asked["tool_calls"]) == ("Let me look.", "tool_calls", [DONE])
    assert (answer["content"], answer["finish_reason"], answer["tool_calls"]) == ("It's 21:05", "stop", [])

    # The next message sends the call and its result too, without the reasoning.
    assert ask(api, "Sure?", conversation_id=body["conversation_id"], tools=[]).status_code == 200
    last = chats(model)[-1]
    assert "tools" not in last
    assert last["messages"] == [
        question,
        ASKED,
        GOT,
        {"role": "assistant", "content": "It's 21:05"},
        {"role": "user", "content": "Sure?"},
    ]


def test_a_streamed_reply_with_tools_is_one_stream(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply="It's 21:05", tool_rounds=[TOKYO])
    running(service)
    response = ask(api, stream=True, stream_options={"include_usage": True})
    assert response.status_code == 200, response.text
    chunks = events(response.text)
    # Nothing a client of OpenAI's API would take for a call of its own to run, or for the end.
    assert not any("tool_calls" in choice["delta"] for chunk in chunks for choice in chunk["choices"])
    reasons = [choice["finish_reason"] for chunk in chunks for choice in chunk["choices"] if choice["finish_reason"]]
    assert reasons == ["stop"]
    assert response.text.count("[DONE]") == 1 and response.text.endswith("data: [DONE]\n\n")
    assert sum("usage" in chunk for chunk in chunks) == 1
    told = [chunk["tool_call"] for chunk in chunks if "tool_call" in chunk]
    assert told == [{**DONE, "result": None}, DONE]
    # In the order things happened.
    seen = [
        "tool" if "tool_call" in chunk else chunk["choices"][0]["delta"].get("content", "").strip()
        for chunk in chunks
        if chunk["choices"]
    ]
    assert [part for part in seen if part] == ["Let", "me", "look.", "tool", "tool", "It's", "21:05"]
    _, asked, answer = messages(api, response.headers["conversation-id"])
    assert (asked["tool_calls"], answer["content"]) == ([DONE], "It's 21:05 ")


def test_a_reply_without_tools_streams_unchanged_when_they_are_offered(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply="Hello there", tool_rounds=[])
    running(service)
    offered, not_offered = ask(api, stream=True), ask(api, stream=True, tools=[])
    assert offered.text == not_offered.text
    assert offered.text.endswith("data: [DONE]\n\n")


@pytest.mark.parametrize("stream", [False, True])
def test_several_calls_and_rounds(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, stream: bool
) -> None:
    rounds = [
        asks(("current_time", ""), ("current_time", '{"timezone": "Mars"}')),
        asks(("broken", "{}"), ("nothing", "{}"), ("current_time", "{oops"), ("current_time", '{"timezone": 5}')),
    ]
    model = library.add(reply="Done", tool_rounds=rounds)
    running(service)
    response = ask(api, stream=stream)
    assert response.status_code == 200, response.text
    _, first, second, answer = messages(api, response.headers["conversation-id"])
    assert [(call["result"], call["failed"]) for call in first["tool_calls"]] == [
        (TIME, False),
        ("Error: there's no Mars time.", True),
    ]
    broken, unknown, not_json, wrong = second["tool_calls"]
    assert broken["result"] == "Error: broken failed."
    assert unknown["result"].startswith("Error: there's no tool named 'nothing'. There is: current_time")
    # llama-server would refuse what the model wrote, so it's left out.
    assert (not_json["arguments"], "{oops" in not_json["result"]) == ("{}", True)
    assert "timezone: Input should be a valid string" in wrong["result"]
    assert all(call["failed"] for call in second["tool_calls"])
    assert answer["content"].strip() == "Done"
    assert len(chats(model)) == 3


def test_a_model_that_never_stops_calling_is_stopped(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(reply="Fine", tool_rounds=[TOKYO] * 50)
    running(service)
    body = ask(api).json()
    assert body["choices"][0]["message"]["content"] == "Fine"
    sent = chats(model)
    assert len(sent) == MAX_TOOL_ROUNDS + 1
    assert all("tools" in request for request in sent[:-1]) and "tools" not in sent[-1]


@pytest.mark.parametrize(
    ("fields", "names"),
    [
        ({}, ["current_time", "broken"]),
        ({"tools": ["current_time"]}, ["current_time"]),
        ({"tools": []}, None),
        # llama-server doesn't take both.
        ({"grammar": 'root ::= "a"'}, None),
        ({"response_format": {"type": "json_object"}}, None),
    ],
)
def test_which_tools_the_model_is_offered(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, fields: dict, names: list[str] | None
) -> None:
    model = library.add(tool_rounds=[])
    running(service)
    assert ask(api, **fields).status_code == 200
    (sent,) = chats(model)
    assert ([tool["function"]["name"] for tool in sent["tools"]] if "tools" in sent else None) == names


def test_a_model_that_cant_use_tools_chats_without_them(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    library.add(reply="It's 21:05", tool_rounds=[TOKYO])
    running(service)
    conversation_id = ask(api).json()["conversation_id"]
    other = library.add("a/plain", reply="Hi")
    plain = running(service, repo_id="a/plain")
    assert plain.loaded is not None and not plain.loaded.tools
    response = ask(api, "And now?", conversation_id=conversation_id, model=plain.model_name, tools=["current_time"])
    assert response.status_code == 200, response.text
    (sent,) = chats(other)
    assert "tools" not in sent
    # The earlier turn's tools are left out, and its two replies are one.
    assert sent["messages"] == [
        {"role": "user", "content": "Time in Tokyo?"},
        {"role": "assistant", "content": "Let me look.\n\nIt's 21:05"},
        {"role": "user", "content": "And now?"},
    ]


def test_tools_count_towards_the_context(api: TestClient, service: LlamaServerService, library: FakeLibrary) -> None:
    # 2 rounds of a call, each 3 words and a result of 6, in a context of 40.
    model = library.add(reply="ok", tool_rounds=[TOKYO, TOKYO])
    running(service, context_size=40)
    first = ask(api, "one two three", max_tokens=10)
    second = ask(api, "four five six", max_tokens=10, conversation_id=first.json()["conversation_id"])
    assert second.status_code == 200, second.text
    # The first turn is 3 messages the conversation keeps besides the question,
    # and its results aren't counted.
    assert second.headers["conversation-omitted-messages"] == "4"
    assert [message["role"] for message in chats(model)[-1]["messages"]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]


def test_an_error_after_tools(api: TestClient, service: LlamaServerService, library: FakeLibrary) -> None:
    library.add(tool_rounds=[TOKYO], error_after_tools="too long")
    running(service)
    response = ask(api)
    assert (response.status_code, response.json()["error"]["message"]) == (400, "too long")
    assert api.get("/conversations").json() == []

    # Streamed, the client has seen the tool by then, so it's kept.
    response = ask(api, stream=True)
    assert response.status_code == 200
    assert events(response.text)[-1]["error"]["message"] == "too long"
    assert "[DONE]" not in response.text
    _, asked, end = messages(api, response.headers["conversation-id"])
    assert asked["tool_calls"] == [DONE]
    assert (end["content"], end["finish_reason"]) == ("", "interrupted")


def test_a_call_cut_short_isnt_run(api: TestClient, service: LlamaServerService, library: FakeLibrary) -> None:
    library.add(tool_rounds=[TOKYO], finish_reason="length")
    running(service)
    for stream in (False, True):
        response = ask(api, stream=stream)
        assert response.status_code == 200, response.text
        _, answer = messages(api, response.headers["conversation-id"])
        assert (answer["content"].strip(), answer["finish_reason"]) == ("Let me look.", "length")
        assert answer["tool_calls"] == []


@pytest.mark.parametrize("say", ["Let me look.", ""])
def test_a_client_that_leaves_while_a_tool_runs(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, monkeypatch: pytest.MonkeyPatch, say: str
) -> None:
    async def slow(arguments: Place, _: ToolContext) -> str:
        await anyio.sleep(60)
        return "late"

    monkeypatch.setitem(TOOLS, "current_time", Tool("current_time", "Slow.", Place, slow))
    library.add(tool_rounds=[asks(("current_time", "{}"), say=say)])
    running(service)
    with app_served() as url, httpx.Client(trust_env=False) as client:
        with client.stream("POST", f"{url}/chat", json={"content": "Hi", "stream": True}) as response:
            conversation_id = response.headers["conversation-id"]
            next(line for line in response.iter_lines() if '"tool_call"' in line)
        eventually(lambda: conversation_id not in conversation_store._busy)
    found = api.get(f"/conversations/{conversation_id}")
    if not say:
        assert found.status_code == 404
        return
    _, answer = found.json()["messages"]
    assert (answer["content"].strip(), answer["finish_reason"], answer["tool_calls"]) == (say, "stopped", [])


def eventually(check: Callable[[], bool], tries: int = 500) -> None:
    for _ in range(tries):
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("it didn't come true")


def test_a_client_that_leaves_while_a_tool_runs_for_a_reply_that_isnt_streamed(
    api: TestClient, service: LlamaServerService, library: FakeLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    ended: list[str] = []

    async def slow(arguments: Place, _: ToolContext) -> str:
        try:
            await anyio.sleep(60)
        finally:
            ended.append("stopped")
        return "late"

    monkeypatch.setitem(TOOLS, "current_time", Tool("current_time", "Slow.", Place, slow))
    model = library.add(tool_rounds=[TOKYO])
    running(service)
    with app_served() as url, httpx.Client(trust_env=False, timeout=httpx.Timeout(5, read=1)) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post(f"{url}/chat", json={"content": "Hi"})
        eventually(lambda: not conversation_store._busy)
    assert ended == ["stopped"]
    assert len(chats(model)) == 1
    assert api.get("/conversations").json() == []


def test_every_round_has_the_limit_on_the_reply(
    api: TestClient, service: LlamaServerService, library: FakeLibrary
) -> None:
    model = library.add(tool_rounds=[TOKYO])
    running(service)
    assert ask(api).status_code == 200
    assert [request["max_tokens"] for request in chats(model)] == [MAX_REPLY_TOKENS] * 2


def test_the_tools_are_listed(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    listed = api.get("/tools").json()
    assert [tool["name"] for tool in listed] == list(TOOLS)
    assert listed[0]["parameters"]["properties"] == {"timezone": {"type": "string", "default": ""}}
    monkeypatch.setenv("LOCALAI_API_KEY", "app-secret")
    assert api.get("/tools").status_code == 401


def test_a_tool_that_takes_too_long_is_given_up_on() -> None:
    async def slow(arguments: Place, _: ToolContext) -> str:
        await anyio.sleep(60)
        return "late"

    done = anyio.run(
        run_tool,
        ToolCall(id="1", name="slow", arguments="{}"),
        {"slow": Tool("slow", "", Place, slow, timeout=0.05)},
        ToolContext(),
    )
    assert done.failed and "took longer than" in (done.result or "")


@pytest.mark.parametrize("arguments", ["[1]", "5", "null", '{"a":', "word"])
def test_arguments_that_arent_an_object_are_left_out(arguments: str) -> None:
    call = checked(ToolCall(id="1", name="x", arguments=arguments))
    assert (call.arguments, call.failed) == ("{}", True)
    assert arguments in (call.result or "")


def test_history_without_tool_calls_doesnt_change_the_original() -> None:
    history = [{"role": "user", "content": "a"}, ASKED, GOT, {"role": "assistant", "content": ""}]
    before = json.dumps(history)
    assert without_tool_calls(history) == [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "Let me look."},
    ]
    assert json.dumps(history) == before


# The tool itself, which the fixture above replaces in TOOLS only.


def told(*timezones: str) -> str:
    arguments = tools_module.CurrentTimeArguments(timezones=list(timezones))
    return anyio.run(tools_module.current_time, arguments, ToolContext())


def assert_is_now(text: str, offset: str | None = None) -> None:
    match = re.fullmatch(r"\w+day (\d+ \w+ \d{4}, \d\d:\d\d:\d\d) \(UTC([+-]\d\d:\d\d)\)", text)
    assert match is not None, text
    moment = datetime.strptime(f"{match[1]} {match[2]}", "%d %B %Y, %H:%M:%S %z")
    assert abs((datetime.now().astimezone() - moment).total_seconds()) < 5
    assert offset is None or match[2] == offset


@pytest.mark.parametrize("zones", [(), ("",), (" ",)])
def test_current_time(zones: tuple[str, ...]) -> None:
    assert_is_now(told(*zones))


def test_current_time_in_other_places() -> None:
    tokyo, dubai = told(" Asia/Tokyo ", "Asia/Dubai").splitlines()
    assert_is_now(tokyo.removeprefix("Asia/Tokyo: "), "+09:00")
    assert_is_now(dubai.removeprefix("Asia/Dubai: "), "+04:00")


@pytest.mark.parametrize("zone", ["Mars/Base", "../../etc/passwd", "Europe", "C:/", "\0"])
def test_a_time_zone_that_isnt_one(zone: str) -> None:
    with pytest.raises(ToolError, match="IANA"):
        told("Asia/Tokyo", zone)


def test_no_tool_takes_plain_text() -> None:
    """Some templates write it without quotes, and small models then miss its
    end and never stop. Inside a list it's written as JSON."""
    for tool in (tools_module.CurrentTimeArguments, tools_module.GenerateImageArguments):
        for name, argument in tool.model_json_schema()["properties"].items():
            assert argument["type"] != "string", name
