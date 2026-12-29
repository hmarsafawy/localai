"""The tools a chat model can use while it replies at `POST /chat`.

A `Tool` is a name, a description and arguments for the model to read, and the
function that runs it. To add one, write the function and put it in `TOOLS`.

A tool that can't do what it was asked raises `ToolError`. The model is told
why, as the tool's result, and can try again or say so. Nothing a tool does
fails the reply.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import anyio
from pydantic import BaseModel, Field, ValidationError

from models.tools import ToolCall

logger = logging.getLogger(__name__)

# How many times in one reply the model can ask for tools. After that it's sent
# none, so it has to answer with what it has.
MAX_TOOL_ROUNDS = 5
TOOL_TIMEOUT_SECONDS = 30
# How much of the model's own mistake it's shown.
QUOTED_LENGTH = 200


class ToolError(Exception):
    """The tool can't do what it was asked. The message is for the model."""


@dataclass(frozen=True)
class Tool[Arguments: BaseModel]:
    name: str
    # For the model, to know when to use it. Every tool's description and
    # arguments are part of the prompt of every message, so keep them short.
    description: str
    arguments: type[Arguments]
    run: Callable[[Arguments], Awaitable[str]]

    def parameters(self) -> dict[str, Any]:
        """The arguments' JSON schema, without the titles pydantic adds: they
        only repeat the names."""
        schema = self.arguments.model_json_schema()
        schema.pop("title", None)
        for field in schema.get("properties", {}).values():
            field.pop("title", None)
        return schema

    def definition(self) -> dict[str, Any]:
        """As OpenAI's chat request lists it."""
        function = {"name": self.name, "description": self.description, "parameters": self.parameters()}
        return {"type": "function", "function": function}


class CurrentTimeArguments(BaseModel):
    timezone: str = Field(
        default="", description="IANA name, such as Asia/Tokyo. Leave it out for the user's own time zone."
    )


async def current_time(arguments: CurrentTimeArguments) -> str:
    name = arguments.timezone.strip()
    if not name:
        # The app's computer's, which is the user's when it's the same one.
        now = datetime.now().astimezone()
    else:
        try:
            now = datetime.now(ZoneInfo(name))
        except (KeyError, ValueError, OSError) as error:
            raise ToolError(f"{name!r} isn't an IANA time zone name, such as Europe/Paris.") from error
    return f"{now:%A} {now.day} {now:%B %Y, %H:%M:%S} (UTC{now:%:z})"


TOOLS: dict[str, Tool[Any]] = {
    tool.name: tool
    for tool in (
        Tool(
            name="current_time",
            description=(
                "Get the current date, weekday and time. You can't know them otherwise, so use this whenever the "
                "answer depends on them. Don't use it for anything else."
            ),
            arguments=CurrentTimeArguments,
            run=current_time,
        ),
    )
}


def checked(call: ToolCall) -> ToolCall:
    """The call, with a result already if its arguments aren't a JSON object.
    They're left out then: llama-server fails a whole request that has such a
    call in its history."""
    try:
        arguments = json.loads(call.arguments or "{}")
    except ValueError:
        arguments = None
    if isinstance(arguments, dict):
        return call.model_copy(update={"arguments": call.arguments or "{}"})
    wrong = f"Error: the arguments must be a JSON object, not {call.arguments[:QUOTED_LENGTH]!r}."
    return call.model_copy(update={"arguments": "{}", "result": wrong, "failed": True})


async def run_tool(call: ToolCall, tools: Mapping[str, Tool[Any]]) -> ToolCall:
    """Runs a `checked` call, and returns it with its result."""
    if call.result is not None:
        return call
    try:
        return call.model_copy(update={"result": await _run(call, tools)})
    except ToolError as error:
        reason = str(error)
    except Exception:
        logger.exception("The tool %s failed", call.name)
        reason = f"{call.name} failed."
    return call.model_copy(update={"result": f"Error: {reason}", "failed": True})


async def _run(call: ToolCall, tools: Mapping[str, Tool[Any]]) -> str:
    tool = tools.get(call.name)
    if tool is None:
        names = ", ".join(tools)
        raise ToolError(f"there's no tool named {call.name[:QUOTED_LENGTH]!r}. There is: {names}.")
    try:
        arguments = tool.arguments.model_validate_json(call.arguments)
    except ValidationError as error:
        problems = (f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors())
        raise ToolError(f"the arguments are wrong. {'; '.join(problems)}") from error
    try:
        with anyio.fail_after(TOOL_TIMEOUT_SECONDS):
            return await tool.run(arguments)
    except TimeoutError as error:
        raise ToolError(f"{call.name} took longer than {TOOL_TIMEOUT_SECONDS} seconds.") from error


def called(calls: Iterable[ToolCall]) -> list[dict[str, Any]]:
    """The calls as an assistant message's `tool_calls`."""
    return [
        {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
        for call in calls
    ]


def results(calls: Iterable[ToolCall]) -> list[dict[str, Any]]:
    """The messages that follow the calls, with what each gave back."""
    return [{"role": "tool", "tool_call_id": call.id, "content": call.result or ""} for call in calls]


def without_tool_calls(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The history for a model whose chat template has no place for tools: the
    calls and results are left out, and what the model wrote around them is
    joined into one reply, so that the roles still take turns."""
    kept: list[dict[str, Any]] = []
    for message in messages:
        role, content = message["role"], message["content"]
        if role == "tool":
            continue
        if role == "assistant" and kept and kept[-1]["role"] == "assistant":
            kept[-1]["content"] = "\n\n".join(text for text in (kept[-1]["content"], content) if text)
        else:
            kept.append({"role": role, "content": content})
    return kept
