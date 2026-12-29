"""`POST /chat`: chat with a running model in a conversation the app keeps, and
`POST /chat/images`: make images in one.

The client sends only the new message. The app adds the conversation's history,
sends it on to llama-server as an OpenAI chat request, saves the exchange and
returns llama-server's reply, streamed or not. The past conversations are at
`/conversations`.

When the history no longer leaves room for the reply in the model's context,
its oldest turns are left out of what's sent (services/history_fit.py).

Errors are in OpenAI's format, as at `/v1`: llama-server's own go back as they
are, and nothing is saved, so the message can just be sent again. How a
streamed reply that's cut short is kept is in docs/conversations.md."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import anyio
import httpx
from anyio import to_thread
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from models.servers import ModelServer
from routes.image_router import make_images
from routes.inference_router import OpenAIError, find_server, open_upstream, require_api_key, until_client_leaves
from schemas.conversations import ChatImageRequest, ChatImageResponse, ChatRequest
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

logger = logging.getLogger(__name__)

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
        turn = await until_client_leaves(http_request, _send(request, conversation_id))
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
        width, height = body.dimensions()
        save = partial(
            store.save_images,
            conversation_id,
            new=body.conversation_id is None,
            system=body.system,
            prompt=body.prompt,
            asked_at=asked_at,
            width=width,
            height=height,
            images=images,
        )
        try:
            message = await to_thread.run_sync(save)
        except OSError as error:
            logger.exception("Couldn't save the images of conversation %s", conversation_id)
            raise OpenAIError(
                500, f"The images were made but couldn't be saved: {error}", "server_error", "image_not_saved"
            ) from error
    return ChatImageResponse(conversation_id=conversation_id, message=message)


@dataclass
class _Turn:
    request: ChatRequest
    conversation_id: str
    server: ModelServer
    asked_at: str
    # How many of the history's messages were left out of what was sent.
    omitted: int
    # llama-server's reply, its status and headers in and its body not yet read.
    upstream: httpx.Response

    def headers(self) -> dict[str, str]:
        return {"Conversation-Id": self.conversation_id, "Conversation-Omitted-Messages": str(self.omitted)}

    async def save(self, reply: Reply) -> None:
        save = partial(
            store.save_turn,
            self.conversation_id,
            new=self.request.conversation_id is None,
            model=self.server.model_name,
            system=self.request.system,
            message=self.request.content,
            asked_at=self.asked_at,
            reply=reply,
        )
        await to_thread.run_sync(save)


async def _send(request: ChatRequest, conversation_id: str) -> _Turn:
    asked_at = now()
    if request.conversation_id is None:
        history = History(model=None)
    else:
        history = await to_thread.run_sync(store.history, conversation_id)
    server = await find_server(request.model or history.model)

    new: list[Message] = []
    if request.system is not None:
        new.append({"role": "system", "content": request.system})
    new.append({"role": "user", "content": request.content})
    fitted = await _fit(server, request.passed_on, history.messages, new)
    settings = with_reply_limit(request.passed_on)
    body = {**settings, "model": server.model_name, "messages": fitted.messages, "stream": request.stream}
    upstream = await open_upstream(
        server, "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    return _Turn(request, conversation_id, server, asked_at, fitted.omitted, upstream)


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


async def _whole_reply(turn: _Turn) -> Response:
    """A reply that isn't streamed, or an error, streamed or not."""
    upstream = turn.upstream
    try:
        data = await upstream.aread()
    except httpx.HTTPError as error:
        raise OpenAIError(
            502,
            f"{turn.server.model_name} stopped before it finished replying: {error}",
            "server_error",
            "model_unavailable",
        ) from error
    finally:
        with anyio.CancelScope(shield=True):
            await upstream.aclose()
    if not upstream.is_success:
        return Response(data, status_code=upstream.status_code, media_type=upstream.headers.get("content-type"))

    try:
        completion = json.loads(data)
        reply = Reply.from_completion(completion)
    except ValueError as error:
        raise OpenAIError(
            502, f"{turn.server.model_name}'s reply isn't a chat completion: {error}", "server_error"
        ) from error
    await turn.save(reply)
    return JSONResponse({**completion, "conversation_id": turn.conversation_id}, headers=turn.headers())


class _StreamedReply:
    """Passes llama-server's streamed reply on as it comes, unchanged, and
    saves it once it ends, however it ends:
    - the model finished: with the model's `finish_reason`;
    - the client left: what came, as `stopped`, and closing the connection to
      llama-server stops it generating;
    - llama-server stopped partway: what came, as `interrupted`.

    The id goes in the `Conversation-Id` header only: an extra event in the
    stream would trip OpenAI's client libraries.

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
        try:
            async for chunk in self._turn.upstream.aiter_bytes():
                self._recorder.feed(chunk)
                yield chunk
            # It ended on its own. Unless the model sent a finish_reason, the
            # server stopped partway.
            self._unfinished = "interrupted"
        except httpx.HTTPError as error:
            logger.warning("%s stopped partway through a reply: %s", self._turn.server.model_name, error)
            self._unfinished = "interrupted"
        finally:
            # A client that leaves while this waits for a chunk gets here
            # cancelled, which mustn't stop the saving.
            with anyio.CancelScope(shield=True):
                await self._finish()

    async def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            await self._turn.upstream.aclose()
            reply = self._recorder.reply(self._unfinished)
            if reply is not None:
                await self._turn.save(reply)
        except Exception:
            # The reply has gone to the client already, so all that can be done is say so.
            logger.exception("Couldn't save the reply to conversation %s", self._turn.conversation_id)
        finally:
            self._held.close()
