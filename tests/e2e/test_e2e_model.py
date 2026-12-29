"""A user's first run, for real: llama.cpp is installed, a GGUF model is
downloaded, run and asked questions, then stopped and deleted (by the fixtures,
whose teardown fails the run if either goes wrong).

The questions don't grade the model. A 135M model knows little, but what it
knows it says the same way every time, so a wrong or garbled answer means
something between the download and the reply broke it: a corrupt file, the
wrong chat template, or the proxy changing what it passes on."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import httpx
import pytest

from .helpers import AUTH, GGUF_QUANTIZATION, GGUF_REPO, chat, chat_body

pytestmark = pytest.mark.e2e


def test_the_machine_is_read_for_real(client: httpx.Client) -> None:
    hardware = client.get("/system/hardware").json()
    assert hardware["os"]["system"] == {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    assert hardware["cpu"]["logical_cores"] and hardware["cpu"]["logical_cores"] > 0
    assert hardware["memory"]["total_bytes"] > 1024**3
    assert hardware["storage"], "no disks were found"


def test_the_runtime_installed_is_one_that_runs_here(runtime: dict[str, Any]) -> None:
    assert runtime["compatible"] and runtime["verified"], runtime.get("verification_error")
    assert runtime["server_path"]


def test_requirements_recommend_an_option_that_fits(client: httpx.Client) -> None:
    requirements = client.get(f"/models/{GGUF_REPO}/requirements").json()
    options = [option for role in requirements["roles"] for option in role["options"]]
    assert any(option["quantization"] == GGUF_QUANTIZATION for option in options)
    recommended = [option for option in options if option["recommended"]]
    assert len(recommended) == 1
    assert recommended[0]["fit"] != "too_large"
    # Sized from the model's own layers: SmolLM2 was trained for 8K, so that's
    # what it's rated at rather than the 16K default.
    assert recommended[0]["memory"]["context"] == 8192


def test_the_download_is_in_the_library_whole(client: httpx.Client, gguf_model: dict[str, Any]) -> None:
    model = next(item for item in client.get("/library").json()["models"] if item["repo_id"] == GGUF_REPO)
    option = next(item for item in model["quantizations"] if item["quantization"] == GGUF_QUANTIZATION)
    assert option["status"] == "complete"
    assert option["bytes_on_disk"] == option["size_bytes"] > 50 * 1024**2


def test_the_memory_estimate_is_close_to_the_vram_it_took(
    client: httpx.Client, gguf_server: dict[str, Any]
) -> None:
    """On a GPU, the estimate for the context it loaded is never under what it
    took, and over by no more than the slack the runtime is allowed: SmolLM2
    measured 115 MiB under its estimate on ROCm, 84 on Vulkan. VRAM is only
    measured on Windows, a couple of seconds after it's ready."""
    if gguf_server["gpu_plan"] is None:
        pytest.skip("it runs on the CPU here")
    memory = gguf_server["loaded"]["memory"]
    assert memory["context"] == gguf_server["loaded"]["context_size"]
    if sys.platform != "win32":
        return
    deadline = time.monotonic() + 15
    server = gguf_server
    while server["loaded"]["gpu_memory"] is None and time.monotonic() < deadline:
        time.sleep(0.5)
        server = client.get(f"/servers/{gguf_server['id']}").json()
    measured = server["loaded"]["gpu_memory"]
    assert measured is not None, "its VRAM was never read"
    over = memory["total_bytes"] - measured["vram_bytes"]
    assert -64 * 1024**2 <= over <= 256 * 1024**2, f"estimated {memory['total_bytes']}, measured {measured}"


def test_a_running_model_is_listed_by_v1(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    models = client.get("/v1/models", headers=AUTH).json()["data"]
    assert gguf_server["model_name"] in [model["id"] for model in models]


def test_v1_turns_away_a_request_without_the_key(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    response = client.post("/v1/chat/completions", json=chat_body(gguf_server["model_name"], "Hi"))
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the capital of France?", "paris"),
        ("What color is the sky on a clear day?", "blue"),
    ],
)
def test_the_model_answers_what_it_knows(
    client: httpx.Client, gguf_server: dict[str, Any], question: str, expected: str
) -> None:
    assert expected in chat(client, gguf_server["model_name"], question).lower()


def test_the_same_question_gets_the_same_answer(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    question = "Name three fruits."
    answers = {chat(client, gguf_server["model_name"], question) for _ in range(3)}
    assert len(answers) == 1, answers


def test_a_streamed_answer_is_the_same_as_a_whole_one(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    question = "What is the capital of France?"
    whole = chat(client, gguf_server["model_name"], question)
    pieces: list[str] = []
    body = chat_body(gguf_server["model_name"], question, stream=True)
    with client.stream("POST", "/v1/chat/completions", headers=AUTH, json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                delta = json.loads(line.removeprefix("data: "))["choices"][0]["delta"]
                pieces.append(delta.get("content") or "")
    assert "".join(pieces) == whole


def test_the_app_passes_on_exactly_what_llama_server_says(
    client: httpx.Client, gguf_server: dict[str, Any]
) -> None:
    body = chat_body(gguf_server["model_name"], "Name three fruits.")
    through_app = client.post("/v1/chat/completions", headers=AUTH, json=body).json()
    direct = httpx.post(f"{gguf_server['base_url']}/v1/chat/completions", json=body, timeout=120).json()
    assert through_app["choices"][0]["message"] == direct["choices"][0]["message"]


def test_chat_sends_the_conversation_so_far(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    """Shown by llama-server's own count of the prompt, which doesn't depend
    on what the model makes of it."""
    settings = {"temperature": 0, "seed": 1, "max_tokens": 32}
    body = {"model": gguf_server["model_name"], "content": "My favourite colour is green.", **settings}
    first = client.post("/chat", headers=AUTH, json=body)
    assert first.status_code == 200, first.text
    conversation_id = first.json()["conversation_id"]
    # Without `model`: it goes to the conversation's.
    second = client.post(
        "/chat",
        headers=AUTH,
        json={"conversation_id": conversation_id, "content": "What is my favourite colour?", **settings},
    )
    assert second.status_code == 200, second.text
    before, after = first.json()["usage"], second.json()["usage"]
    # The second prompt is the first, its reply, and the new question.
    assert after["prompt_tokens"] > before["prompt_tokens"] + before["completion_tokens"]

    saved = client.get(f"/conversations/{conversation_id}", headers=AUTH).json()
    assert [message["role"] for message in saved["messages"]] == ["user", "assistant", "user", "assistant"]
    reply = saved["messages"][3]
    assert reply["content"] == second.json()["choices"][0]["message"]["content"]
    assert reply["model"] == gguf_server["model_name"]
    assert (reply["prompt_tokens"], reply["completion_tokens"]) == (after["prompt_tokens"], after["completion_tokens"])
    assert reply["finish_reason"] in ("stop", "length")
    assert client.delete(f"/conversations/{conversation_id}", headers=AUTH).status_code == 204


def test_a_streamed_chat_reply_is_saved_as_it_came(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    settings = {"temperature": 0, "seed": 1, "max_tokens": 32}
    body = {"model": gguf_server["model_name"], "content": "Name three fruits.", "stream": True, **settings}
    pieces: list[str] = []
    with client.stream("POST", "/chat", headers=AUTH, json=body) as response:
        assert response.status_code == 200, response.read()
        conversation_id = response.headers["conversation-id"]
        for line in response.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                choices = json.loads(line.removeprefix("data: "))["choices"]
                if choices:
                    pieces.append(choices[0]["delta"].get("content") or "")
    reply = client.get(f"/conversations/{conversation_id}", headers=AUTH).json()["messages"][1]
    assert reply["content"] == "".join(pieces)
    assert reply["finish_reason"] in ("stop", "length")
    # From llama-server's timings, since the request didn't ask for usage.
    assert reply["prompt_tokens"] > 0
    assert 0 < reply["completion_tokens"] <= settings["max_tokens"]
    # Saved and let go before the stream ended, so the next message can follow at once.
    following = client.post(
        "/chat", headers=AUTH, json={"conversation_id": conversation_id, "content": "And three more?", **settings}
    )
    assert following.status_code == 200, following.text
    assert client.delete(f"/conversations/{conversation_id}", headers=AUTH).status_code == 204


def test_chat_leaves_out_the_oldest_turn_once_it_doesnt_fit(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    """At the very edge, with the model's own count of the prompt: a reply
    limit that leaves just room for the whole prompt sends it all, and one
    token more leaves out the oldest turn."""
    model, context = gguf_server["model_name"], gguf_server["loaded"]["context_size"]
    # The limits here are thousands of tokens, and the model can use them all, so
    # it's held to a reply that's always the same and short. A longer one would
    # fill the context, and the next prompt wouldn't fit at all.
    settings = {"temperature": 0, "grammar": 'root ::= "Green."'}
    first = client.post(
        "/chat", headers=AUTH, json={"model": model, "content": "My favourite colour is green.", **settings}
    )
    assert first.status_code == 200, first.text
    conversation_id = first.json()["conversation_id"]
    question = {"role": "user", "content": "What is my favourite colour?"}

    def history() -> list[dict[str, str]]:
        saved = client.get(f"/conversations/{conversation_id}", headers=AUTH).json()["messages"]
        return [{"role": message["role"], "content": message["content"]} for message in saved]

    def prompt_tokens(messages: list[dict[str, str]]) -> int:
        body = {"model": model, "messages": messages, "max_tokens": 1}
        response = client.post("/v1/chat/completions", headers=AUTH, json=body)
        assert response.status_code == 200, response.text
        return response.json()["usage"]["prompt_tokens"]

    def ask(max_tokens: int) -> tuple[int, int]:
        """How many messages were left out, and the prompt's length."""
        body = {"conversation_id": conversation_id, "content": question["content"], "max_tokens": max_tokens}
        response = client.post("/chat", headers=AUTH, json={**body, **settings})
        assert response.status_code == 200, response.text
        return int(response.headers["conversation-omitted-messages"]), response.json()["usage"]["prompt_tokens"]

    whole = prompt_tokens([*history(), question])
    assert ask(context - whole) == (0, whole)

    earlier = history()
    whole = prompt_tokens([*earlier, question])
    assert ask(context - whole + 1) == (2, prompt_tokens([*earlier[2:], question]))
    replies = [message["content"] for message in history() if message["role"] == "assistant"]
    assert replies == ["Green."] * 3
    assert client.delete(f"/conversations/{conversation_id}", headers=AUTH).status_code == 204


def test_plain_completions_go_through_too(client: httpx.Client, gguf_server: dict[str, Any]) -> None:
    body = {"model": gguf_server["model_name"], "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}
    response = client.post("/v1/completions", headers=AUTH, json=body)
    assert response.status_code == 200, response.text
    assert "paris" in response.json()["choices"][0]["text"].lower()
