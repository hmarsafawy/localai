"""The tools a chat model can use while it replies at `POST /chat`.

A `Tool` is a name, a description and arguments for the model to read, and the
function that runs it. To add one, write the function and put it in `TOOLS`.

A tool that can't do what it was asked raises `ToolError`. The model is told
why, as the tool's result, and can try again or say so. Nothing a tool does
fails the reply.

The tool that makes images ends the reply. The chat model is usually paused to
make room for one, and loading it again would only be for it to say that the
image is there.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo

import anyio
from anyio import to_thread
from pydantic import BaseModel, Field, ValidationError

from models.tools import ToolCall
from services.image_generation import (
    IMAGE_ERRORS,
    GeneratedImage,
    ImageRequest,
    image_generation_service as image_service,
)

logger = logging.getLogger(__name__)

# How many times in one reply the model can ask for tools. After that it's sent
# none, so it has to answer with what it has.
MAX_TOOL_ROUNDS = 5
TOOL_TIMEOUT_SECONDS = 30
# The tool that's only there when an image model is.
GENERATE_IMAGE = "generate_image"
# How much of the model's own mistake it's shown.
QUOTED_LENGTH = 200


class ToolError(Exception):
    """The tool can't do what it was asked. The message is for the model."""


@dataclass
class ToolContext:
    """What the tools of one reply share with the request."""

    # The image model the request named, or None for the only one there is.
    image_model: str | None = None
    # What's been made, with the prompts it was made from.
    images: list[GeneratedImage] = field(default_factory=list)
    image_prompts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Tool[Arguments: BaseModel]:
    name: str
    # For the model, to know when to use it. Every tool's description and
    # arguments are part of the prompt of every message, so keep them short.
    description: str
    arguments: type[Arguments]
    run: Callable[[Arguments, ToolContext], Awaitable[str]]
    # None: as long as it takes, or until the client leaves.
    timeout: float | None = TOOL_TIMEOUT_SECONDS
    # Once it has done what it was asked, the model isn't asked again.
    ends_reply: bool = False

    def parameters(self) -> dict[str, Any]:
        """The arguments' JSON schema, without the titles pydantic adds: they
        only repeat the names."""
        schema = self.arguments.model_json_schema()
        schema.pop("title", None)
        for argument in schema.get("properties", {}).values():
            argument.pop("title", None)
        return schema

    def definition(self) -> dict[str, Any]:
        """As OpenAI's chat request lists it."""
        function = {"name": self.name, "description": self.description, "parameters": self.parameters()}
        return {"type": "function", "function": function}


class CurrentTimeArguments(BaseModel):
    # A list for the same reason as `GenerateImageArguments.prompts`. The longest
    # IANA name has 32 characters. The description starts with when not to use it,
    # or small models ask for the example's time zone when there's no place.
    timezones: list[Annotated[str, Field(max_length=40)]] = Field(
        default=[],
        max_length=5,
        description="Only when the user names a place: its IANA name, such as Europe/Paris.",
    )


def time_in(zone: ZoneInfo | None) -> str:
    # Without a zone it's the app's computer's, which is the user's when it's the same one.
    now = datetime.now(zone) if zone else datetime.now().astimezone()
    return f"{now:%A} {now.day} {now:%B %Y, %H:%M:%S} (UTC{now:%:z})"


async def current_time(arguments: CurrentTimeArguments, _: ToolContext) -> str:
    times = []
    for name in filter(None, map(str.strip, arguments.timezones)):
        try:
            times.append(f"{name}: {time_in(ZoneInfo(name))}")
        except (KeyError, ValueError, OSError) as error:
            raise ToolError(f"{name!r} isn't an IANA time zone name, such as Europe/Paris.") from error
    return "\n".join(times) or time_in(None)


# About a megapixel each, which is what image models are made for, in blocks of 16.
SQUARE, WIDE, TALL = (1024, 1024), (1216, 832), (832, 1216)


class GenerateImageArguments(BaseModel):
    # A list even for one image, and not only so that several can differ. A list
    # is written as JSON, so a prompt ends with its quote. Text on its own isn't,
    # in some models' templates: it ends with a tag on a line of its own, and
    # Qwen3.5 squeezed to 2 bits missed that in half its calls and never stopped.
    # The length limit only holds in a list too.
    prompts: list[Annotated[str, Field(min_length=1, max_length=1000)]] = Field(
        min_length=1,
        max_length=4,
        description=(
            "One for each image, and just one unless the user asks for more. Describe everything in the picture and "
            "its style. The image model sees only this, not the chat."
        ),
    )
    # Yes or no rather than a word for the shape: these are written as JSON too.
    wide: bool = Field(default=False, description="A landscape picture. Square otherwise.")
    tall: bool = Field(default=False, description="A portrait picture.")


async def generate_image(arguments: GenerateImageArguments, context: ToolContext) -> str:
    prompts = [text for prompt in arguments.prompts if (text := prompt.strip())]
    if not prompts:
        raise ToolError("the prompt is empty.")
    width, height = SQUARE if arguments.wide == arguments.tall else WIDE if arguments.wide else TALL
    images: list[GeneratedImage] = []
    failure: Exception | None = None
    cancelled = threading.Event()
    try:
        # Those with the same prompt are made together, which loads the model once.
        for prompt, count in Counter(prompts).items():
            wanted = ImageRequest(prompt=prompt, model=context.image_model, width=width, height=height, count=count)
            # It's let go of when the client leaves, and stops by itself then.
            images += await to_thread.run_sync(image_service.generate, wanted, cancelled, abandon_on_cancel=True)
            context.image_prompts.append(prompt)
    except IMAGE_ERRORS as error:
        failure = error
    finally:
        cancelled.set()
    context.images += images
    if failure is not None:
        made = f"only {len(images)} of {len(prompts)} images were made. " if images else ""
        raise ToolError(f"{made}{failure}") from failure
    return f"{'The image was' if len(images) == 1 else f'{len(images)} images were'} made and shown to the user."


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
        Tool(
            name=GENERATE_IMAGE,
            description=(
                "Make a picture and show it to the user. Use this whenever the user asks for an image, a drawing, a "
                "photo or a changed version of one. Don't use it for anything else."
            ),
            arguments=GenerateImageArguments,
            run=generate_image,
            # It waits its turn for the GPU, then loads the image model.
            timeout=None,
            ends_reply=True,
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


def checked_round(calls: Iterable[ToolCall], tools: Mapping[str, Tool[Any]]) -> list[ToolCall]:
    """A round's calls, `checked`. One that would end the reply is refused when
    it comes with others that don't, since the model would never get to use what
    those give back."""
    calls = [checked(call) for call in calls]

    def ends_reply(call: ToolCall) -> bool:
        return call.name in tools and tools[call.name].ends_reply

    if all(map(ends_reply, calls)):
        return calls
    return [
        call.model_copy(
            update={
                "result": f"Error: {call.name} ends the reply, so call it by itself, after you've used the others.",
                "failed": True,
            }
        )
        if ends_reply(call)
        else call
        for call in calls
    ]


async def run_tool(call: ToolCall, tools: Mapping[str, Tool[Any]], context: ToolContext) -> ToolCall:
    """Runs a `checked` call, and returns it with its result."""
    if call.result is not None:
        return call
    try:
        return call.model_copy(update={"result": await _run(call, tools, context)})
    except ToolError as error:
        reason = str(error)
    except Exception:
        logger.exception("The tool %s failed", call.name)
        reason = f"{call.name} failed."
    return call.model_copy(update={"result": f"Error: {reason}", "failed": True})


async def _run(call: ToolCall, tools: Mapping[str, Tool[Any]], context: ToolContext) -> str:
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
        with anyio.fail_after(tool.timeout):
            return await tool.run(arguments, context)
    except TimeoutError as error:
        raise ToolError(f"{call.name} took longer than {tool.timeout:g} seconds.") from error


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
