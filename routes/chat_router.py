"""`POST /chat`: chat with a running model in a conversation the app keeps, and
`POST /chat/images`: make images in one.

The client sends only the new message. The app adds the conversation's history,
sends it on to llama-server as an OpenAI chat request, saves the exchange and
returns llama-server's reply, streamed or not. The past conversations are at
`/conversations`.

When the history no longer leaves room for the reply in the model's context,
its oldest turns are left out of what's sent (services/history_fit.py).

The model can use the app's tools while it replies (services/chat_tools.py).

Errors are in OpenAI's format, as at `/v1`: llama-server's own go back as they
are, and nothing is saved, so the message can just be sent again. How a
streamed reply that's cut short is kept is in docs/conversations.md."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from typing import Any

import anyio
import httpx
from anyio import to_thread
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from models.conversations import Message as SavedMessage
from models.servers import ModelServer
from models.tools import ToolCall
from routes.image_router import image_errors, make_images
from routes.inference_router import OpenAIError, find_server, open_upstream, require_api_key, until_client_leaves
from schemas.conversations import ChatImageRequest, ChatImageResponse, ChatRequest
from services.chat_tools import (
    GENERATE_IMAGE,
    MAX_TOOL_ROUNDS,
    TOOLS,
    Tool,
    ToolContext,
    checked_round,
    run_tool,
    without_tool_calls,
)
from services.conversations import (
    ConversationBusyError,
    ConversationNotFoundError,
    History,
    Reply,
    ReplyRecorder,
    conversation_store as store,
    new_conversation_id,
    now,
)
from services.history_fit import Fitted, Message, fit_history, reply_room, with_reply_limit
from services.image_generation import image_generation_service as image_service

logger = logging.getLogger(__name__)

# Ways a request can set the format of the reply.
FORMAT_FIELDS = ("response_format", "json_schema", "grammar")

router = APIRouter(dependencies=[Depends(require_api_key)])


@contextmanager
def _conversation_errors() -> Iterator[None]:
    try:
        yield
    except ConversationNotFoundError as error:
        raise OpenAIError(404, str(error), code="conversation_not_found") from error
    except ConversationBusyError as error:
        raise OpenAIError(409, str(error), code="conversation_busy") from error


@router.post("", response_class=JSONResponse)
async def chat(request: ChatRequest, http_request: Request) -> Response:
    """Replies to `content`, in a new conversation or, with `conversation_id`,
    in that one. The reply is llama-server's chat completion with
    `conversation_id` added. The id is also in the `Conversation-Id` header,
    which is the only place it is when the reply is streamed (`"stream": true`).
    `Conversation-Omitted-Messages` says how many of the oldest messages were
    left out to fit the model's context: 0 when the whole history was sent.

    The model can use tools before it answers, if it knows how to: all of `GET
    /tools`, or those named in `tools`. The reply's `tool_calls` has the ones it
    used. When it's streamed, a chunk with a `tool_call` comes as each tool
    starts and again, with its `result`, when it's done.

    One of the tools makes images, if an image model is downloaded; name it as
    `image_model` when there are several. Images end the reply, which has them
    in `images`, each with a `url`. When it's streamed, they're in its last chunk.

    A conversation answers one message at a time: another sent to it while a
    reply is being written is refused with 409. If the conversation's model has
    been stopped, the reply says which are running; send one as `model`. If it
    was paused to make an image, it's loaded again first, so the reply takes
    longer to start.

    Closing the connection stops the reply. What had come of a streamed one is
    kept. A reply is stopped at 16,384 tokens, with the `finish_reason`
    `length`, unless `max_tokens` sets another limit; -1 is none."""
    conversation_id = request.conversation_id or new_conversation_id()
    with _conversation_errors(), ExitStack() as held:
        # A new one too: a streamed reply's headers give its id away before
        # it's saved.
        held.enter_context(store.hold(conversation_id))
        turn = await until_client_leaves(http_request, _start(request, conversation_id))
        if request.stream and turn.upstream.is_success:
            # From here the stream holds the conversation, until it has
            # saved the reply.
            return _StreamedReply(turn, held.pop_all()).response()
        return await until_client_leaves(http_request, _whole_reply(turn))


@router.post("/images")
async def chat_images(body: ChatImageRequest, request: Request) -> ChatImageResponse:
    """Makes `n` images of a `prompt`, in a new conversation or, with
    `conversation_id`, in that one. They're made as at `/v1/images/generations`,
    and kept: each has a `url` that gives it for as long as the conversation is
    there. No chat model has to be running.

    The next messages to the conversation tell the chat model that the images
    were made and from what prompt, but don't show it them.

    The conversation takes no other message until they're done. Closing the
    connection stops them, and nothing is saved then."""
    conversation_id = body.conversation_id or new_conversation_id()
    asked_at = now()
    with _conversation_errors(), store.hold(conversation_id):
        if body.conversation_id is not None:
            # So a wrong id fails now, not once the images are made.
            await to_thread.run_sync(store.history, conversation_id)
        images = await make_images(body, request)
        save = partial(
            store.save_images,
            conversation_id,
            new=body.conversation_id is None,
            system=body.system,
            prompt=body.prompt,
            asked_at=asked_at,
            images=images,
        )
        with _image_saving_errors(conversation_id):
            message = await to_thread.run_sync(save)
    return ChatImageResponse(conversation_id=conversation_id, message=message)


@contextmanager
def _image_saving_errors(conversation_id: str) -> Iterator[None]:
    try:
        yield
    except OSError as error:
        logger.exception("Couldn't save the images of conversation %s", conversation_id)
        raise OpenAIError(
            500, f"The images were made but couldn't be saved: {error}", "server_error", "image_not_saved"
        ) from error


class _Turn:
    """A message being answered. The model may use tools before it answers, in
    rounds: it stops to ask for some, they're run, and it's asked again with
    their results. Images end it without asking again. Everything is saved at
    the end, as one turn."""

    def __init__(self, request: ChatRequest, conversation_id: str, history: History, server: ModelServer) -> None:
        self.request = request
        self.conversation_id = conversation_id
        self.server = server
        self.asked_at = now()
        self._history = history.messages
        self._new: list[Message] = []
        if request.system is not None:
            self._new.append({"role": "system", "content": request.system})
        self._new.append({"role": "user", "content": request.content})
        # The replies in which it used tools, with the results.
        self.rounds: list[Reply] = []
        # The one whose tools are being run, and those that have been.
        self._round: tuple[Reply, list[ToolCall]] | None = None
        self._context = ToolContext(image_model=request.image_model)
        # Whether there's a model to make images with (`look_for_image_model`).
        self._can_make_images = False
        # How many of the history's messages were left out of what was sent last.
        self.omitted = 0
        self._upstream: httpx.Response | None = None

    @property
    def upstream(self) -> httpx.Response:
        """llama-server's latest reply, its status and headers in and its body
        not yet read."""
        assert self._upstream is not None
        return self._upstream

    def headers(self) -> dict[str, str]:
        return {"Conversation-Id": self.conversation_id, "Conversation-Omitted-Messages": str(self.omitted)}

    @property
    def tools(self) -> dict[str, Tool[Any]]:
        """What the model may use in this round. The one for images is left out
        when there's no model to make them with. There are none at all when the
        model can't use tools, when llama-server would refuse them (it doesn't
        take them with a set format for the reply), or once it has had all its
        rounds.

        They're then left out altogether, rather than sent with `tool_choice`
        `none`: with that, models still wrote a call, as the reply's text."""
        fields = self.request.passed_on
        if not self._takes_tools or len(self.rounds) >= MAX_TOOL_ROUNDS or any(map(fields.get, FORMAT_FIELDS)):
            return {}
        allowed = self.request.tools
        return {
            name: tool
            for name, tool in TOOLS.items()
            if (allowed is None or name in allowed) and (name != GENERATE_IMAGE or self._can_make_images)
        }

    @property
    def _takes_tools(self) -> bool:
        return self.server.loaded is not None and self.server.loaded.tools

    async def look_for_image_model(self) -> None:
        """Finds out if images can be made. Raises OpenAIError if the request
        names a model that can't make them."""
        self._can_make_images = True
        if GENERATE_IMAGE not in self.tools:
            return
        try:
            with image_errors():
                await to_thread.run_sync(image_service.check, self.request.image_model)
        except OpenAIError:
            if self.request.image_model is not None:
                raise
            self._can_make_images = False

    @property
    def made_images(self) -> bool:
        """The reply is over then, and holds them."""
        return bool(self._context.images)

    async def use_tools(self, reply: Reply) -> AsyncIterator[ToolCall]:
        """Runs the tools a reply asked for, and adds it to the rounds. Yields
        each call before it's run, with no result, and after."""
        tools = self.tools
        self._round = reply, []
        for call in checked_round(reply.tool_calls, tools):
            yield call.model_copy(update={"result": None, "failed": False})
            done = await run_tool(call, tools, self._context)
            self._round[1].append(done)
            yield done
        self._end_round()

    def _end_round(self) -> None:
        if self._round is not None:
            reply, calls = self._round
            self.rounds.append(replace(reply, tool_calls=tuple(calls)))
            self._round = None

    async def ask(self) -> None:
        """Sends the model the conversation so far, tools' results included."""
        if self.rounds:
            # It may have been paused to make an image while the tools ran.
            self.server = await find_server(self.server.model_name)
        fields = self.request.passed_on
        if tools := self.tools:
            fields["tools"] = [tool.definition() for tool in tools.values()]
        history = self._history if self._takes_tools else without_tool_calls(self._history)
        new = [*self._new, *(message for reply in self.rounds for message in reply.as_messages())]
        fitted = await _fit(self.server, fields, history, new)
        self.omitted = fitted.omitted
        body = {
            **with_reply_limit(fields),
            "model": self.server.model_name,
            "messages": fitted.messages,
            "stream": self.request.stream,
        }
        self._upstream = await open_upstream(
            self.server, "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
        )

    async def save(self, reply: Reply | None) -> SavedMessage | None:
        """Saves the turn, with `reply` as its last, or else the images that
        were made. Returns the message that holds those."""
        if self.made_images:
            # The client may have left while more were being made.
            self._end_round()
        save = partial(
            store.save_turn,
            self.conversation_id,
            new=self.request.conversation_id is None,
            model=self.server.model_name,
            system=self.request.system,
            message=self.request.content,
            asked_at=self.asked_at,
            replies=self.rounds if reply is None else [*self.rounds, replace(reply, tool_calls=())],
            image_prompts=self._context.image_prompts,
            images=self._context.images,
        )
        with _image_saving_errors(self.conversation_id) if self.made_images else nullcontext():
            return await to_thread.run_sync(save)


async def _start(request: ChatRequest, conversation_id: str) -> _Turn:
    if request.conversation_id is None:
        history = History(model=None)
    else:
        history = await to_thread.run_sync(store.history, conversation_id)
    turn = _Turn(request, conversation_id, history, await find_server(request.model or history.model))
    await turn.look_for_image_model()
    await turn.ask()
    return turn


async def _fit(server: ModelServer, settings: dict[str, Any], history: list[Message], new: list[Message]) -> Fitted:
    """The history, less its oldest turns if it doesn't leave room for the
    reply in the context, with the new messages."""
    whole = Fitted([*history, *new], 0)
    context_size = server.loaded.context_size if server.loaded else None
    if not history or context_size is None:
        return whole
    budget = context_size - reply_room(context_size, settings)
    try:
        return await fit_history(history, new, budget, partial(_count_tokens, server, settings))
    except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
        # Such as a build without these endpoints. The model then gets it all,
        # and its own reply says if that's too long.
        logger.warning("Couldn't count %s's prompt, so the whole history is sent: %s", server.model_name, error)
        return whole


async def _count_tokens(server: ModelServer, settings: Mapping[str, Any], messages: list[Message]) -> int:
    """The prompt's length as llama-server counts a chat request's: the
    messages laid out by the model's chat template, which the request's other
    fields can change (`chat_template_kwargs`), then split into tokens as it
    splits a prompt, with any special tokens the tokenizer adds, such as BOS.
    Checked against the `prompt_tokens` of the same messages on b12359."""
    template = await _ask(server, "/apply-template", {**settings, "messages": messages})
    tokens = await _ask(server, "/tokenize", {"content": template["prompt"], "add_special": True})
    return len(tokens["tokens"])


async def _ask(server: ModelServer, path: str, payload: dict[str, Any]) -> Any:
    upstream = await open_upstream(server, path, json.dumps(payload).encode(), {"content-type": "application/json"})
    try:
        data = await upstream.aread()
    finally:
        with anyio.CancelScope(shield=True):
            await upstream.aclose()
    upstream.raise_for_status()
    return json.loads(data)


async def _read(turn: _Turn) -> bytes:
    try:
        return await turn.upstream.aread()
    except httpx.HTTPError as error:
        raise OpenAIError(
            502,
            f"{turn.server.model_name} stopped before it finished replying: {error}",
            "server_error",
            "model_unavailable",
        ) from error
    finally:
        with anyio.CancelScope(shield=True):
            await turn.upstream.aclose()


async def _whole_reply(turn: _Turn) -> Response:
    """A reply that isn't streamed, or an error, streamed or not."""
    while True:
        data = await _read(turn)
        upstream = turn.upstream
        if not upstream.is_success:
            return Response(data, status_code=upstream.status_code, media_type=upstream.headers.get("content-type"))
        try:
            completion = json.loads(data)
            reply = Reply.from_completion(completion)
        except ValueError as error:
            raise OpenAIError(
                502, f"{turn.server.model_name}'s reply isn't a chat completion: {error}", "server_error"
            ) from error
        tools = turn.tools
        if not tools or not reply.tool_calls:
            break
        async for _ in turn.use_tools(reply):
            pass
        if turn.made_images:
            break
        await turn.ask()
    saved = await turn.save(None if turn.made_images else reply)
    if saved is not None:
        # The model stopped to use a tool, which a client of OpenAI's API would
        # take for a call it has to run. All there's left is what it said.
        choice = completion["choices"][0]
        message = {name: value for name, value in choice["message"].items() if name != "tool_calls"}
        message["content"] = reply.content
        completion["choices"][0] = {**choice, "message": message, "finish_reason": "stop"}
    body = {
        **completion,
        "conversation_id": turn.conversation_id,
        "tool_calls": [call.model_dump() for earlier in turn.rounds for call in earlier.tool_calls],
        "images": _images(saved),
    }
    return JSONResponse(body, headers=turn.headers())


def _images(message: SavedMessage | None) -> list[dict[str, Any]]:
    return [image.model_dump() for image in message.images] if message else []


class _StreamedReply:
    """Passes llama-server's streamed reply on as it comes, unchanged, and
    saves it once it ends, however it ends:
    - the model finished: with the model's `finish_reason`;
    - the client left: what came, as `stopped`, and closing the connection to
      llama-server stops it generating;
    - llama-server stopped partway: what came, as `interrupted`.

    The id goes in the `Conversation-Id` header only: an extra event in the
    stream would trip OpenAI's client libraries.

    When the model uses tools, the client gets one stream all the same. What
    llama-server sends about the calls is left out, along with each round's end,
    and a chunk of the app's own says when a tool starts and what it gave back
    (`_chunk`). If they were images, the turn is saved before the stream
    ends, so that the last chunk can say where they are.

    `_finish` saves it, once, from whichever runs first: the end of the stream,
    or the response's background task. Starlette runs that after a client has
    left while a chunk was being sent to it, which leaves the stream stopped at
    its `yield`."""

    def __init__(self, turn: _Turn, held: ExitStack) -> None:
        self._turn = turn
        self._held = held
        self._recorder = ReplyRecorder()
        # How it ended, if the model didn't say: the client left, unless the
        # stream comes to an end first.
        self._unfinished = "stopped"
        self._finished = False
        # The message with the images, if any were made, or why it wasn't saved.
        self._images: SavedMessage | None = None
        self._failure: OpenAIError | None = None

    def response(self) -> StreamingResponse:
        upstream = self._turn.upstream
        headers = self._turn.headers()
        if "cache-control" in upstream.headers:
            headers["cache-control"] = upstream.headers["cache-control"]
        return StreamingResponse(
            self._relay(),
            status_code=upstream.status_code,
            headers=headers,
            media_type=upstream.headers.get("content-type"),
            background=BackgroundTask(self._finish),
        )

    async def _relay(self) -> AsyncIterator[bytes]:
        turn = self._turn
        try:
            while True:
                tools = turn.tools
                async for chunk in _events(turn.upstream) if tools else turn.upstream.aiter_bytes():
                    if not self._read(chunk):
                        yield chunk
                reply = self._recorder.reply("interrupted")
                if not tools or reply is None or not reply.tool_calls:
                    break
                await turn.upstream.aclose()
                async for call in turn.use_tools(reply):
                    yield _chunk(turn, tool_call=call.model_dump())
                if turn.made_images:
                    with anyio.CancelScope(shield=True):
                        await self._finish()
                    if self._failure is not None:
                        raise self._failure
                    yield _chunk(turn, "stop", images=_images(self._images))
                    if self._recorder.usage:
                        yield _event({**_chunk_fields(turn), "choices": [], "usage": self._recorder.usage})
                    yield b"data: [DONE]\n\n"
                    return
                self._recorder = ReplyRecorder()
                await turn.ask()
                if not turn.upstream.is_success:
                    # The client has had its 200, so the error goes in the
                    # stream, as llama-server puts its own there.
                    yield _error_event(await _read(turn))
                    break
            # It ended on its own. Unless the model sent a finish_reason, the
            # server stopped partway.
            self._unfinished = "interrupted"
        except httpx.HTTPError as error:
            logger.warning("%s stopped partway through a reply: %s", turn.server.model_name, error)
            self._unfinished = "interrupted"
        except OpenAIError as error:
            logger.warning("%s couldn't go on after using tools: %s", turn.server.model_name, error)
            self._unfinished = "interrupted"
            yield _error_event(bytes(error.response().body))
        finally:
            # A client that leaves while this waits for a chunk gets here
            # cancelled, which mustn't stop the saving.
            with anyio.CancelScope(shield=True):
                await self._finish()

    def _read(self, chunk: bytes) -> bool:
        """Records it, and says whether it's to be left out: it's part of a tool
        call, or it ends a round, which isn't the end of the reply. The model
        only calls tools when it was sent some, and then a chunk is one event."""
        pieces = self._recorder.call_pieces
        self._recorder.feed(chunk)
        if not self._turn.tools:
            return False
        return self._recorder.call_pieces > pieces or self._recorder.finish_reason == "tool_calls"

    async def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            await self._turn.upstream.aclose()
            if self._turn.made_images:
                self._images = await self._turn.save(None)
                return
            reply = self._recorder.reply(self._unfinished)
            if reply is not None and reply.tool_calls:
                # The client left before its tools were done, so all there is of
                # this round is what the model said before them.
                reply = replace(reply, finish_reason=self._unfinished) if reply.content or reply.reasoning else None
            if reply is None and self._turn.rounds:
                # Tools were used, and nothing came after. The turn ends with a
                # reply all the same, or some chat templates refuse the history.
                reply = Reply("", finish_reason=self._unfinished)
            if reply is not None:
                await self._turn.save(reply)
        except Exception as error:
            self._failure = (
                error
                if isinstance(error, OpenAIError)
                else OpenAIError(500, "The reply couldn't be saved.", "server_error")
            )
            # Text has gone to the client already, so all that can be done is say so.
            logger.exception("Couldn't save the reply to conversation %s", self._turn.conversation_id)
        finally:
            self._held.close()


async def _events(upstream: httpx.Response) -> AsyncIterator[bytes]:
    """The stream an event at a time. Each ends with a blank line."""
    partial_event = b""
    async for data in upstream.aiter_bytes():
        *events, partial_event = (partial_event + data).split(b"\n\n")
        for event in events:
            yield event + b"\n\n"
    if partial_event:
        yield partial_event


def _chunk(turn: _Turn, finish_reason: str | None = None, **added: Any) -> bytes:
    """A chunk of the app's own, with what it adds to the format: a `tool_call`
    when a tool starts, with no `result`, and again when it's done, or the
    `images` it made. It adds nothing to the reply's text, so a client that
    doesn't know of those can read it."""
    choice = {"index": 0, "delta": {}, "finish_reason": finish_reason}
    return _event({**_chunk_fields(turn), "choices": [choice], **added})


def _chunk_fields(turn: _Turn) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{turn.conversation_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": turn.server.model_name,
    }


def _event(data: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(data).encode() + b"\n\n"


def _error_event(body: bytes) -> bytes:
    """`body` is an error in OpenAI's format. As an event, it's on one line."""
    try:
        error = json.loads(body)
    except ValueError:
        error = {"error": {"message": body.decode(errors="replace"), "type": "server_error"}}
    return _event(error)
