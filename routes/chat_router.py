"""`POST /chat`: chat with a running model in a conversation the app keeps.

The client sends only the new message. The app adds the conversation's history,
sends it on to llama-server as an OpenAI chat request, saves the exchange and
returns llama-server's reply. The past conversations are at `/conversations`.

Errors are in OpenAI's format, as at `/v1`: llama-server's own go back as they
are, and nothing is saved, so the message can just be sent again."""

from __future__ import annotations

import json
from contextlib import ExitStack
from functools import partial

import anyio
import httpx
from anyio import to_thread
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response

from routes.inference_router import OpenAIError, find_server, open_upstream, require_api_key
from schemas.conversations import ChatRequest
from services.conversations import (
    ConversationBusyError,
    ConversationNotFoundError,
    History,
    Reply,
    conversation_store as store,
    now,
)

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("", response_class=JSONResponse)
async def chat(request: ChatRequest) -> Response:
    """Replies to `content`, in a new conversation or, with `conversation_id`,
    in that one. The reply is llama-server's chat completion with
    `conversation_id` added, which is also in the `Conversation-Id` header.

    A conversation answers one message at a time: another sent to it while a
    reply is being written is refused with 409. If the conversation's model has
    been stopped, the reply says which are running; send one as `model`."""
    try:
        with ExitStack() as held:
            if request.conversation_id is not None:
                held.enter_context(store.hold(request.conversation_id))
            return await _reply(request)
    except ConversationNotFoundError as error:
        raise OpenAIError(404, str(error), code="conversation_not_found") from error
    except ConversationBusyError as error:
        raise OpenAIError(409, str(error), code="conversation_busy") from error


async def _reply(request: ChatRequest) -> Response:
    asked_at = now()
    if request.conversation_id is None:
        history = History(model=None)
    else:
        history = await to_thread.run_sync(store.history, request.conversation_id)
    server = find_server(request.model or history.model)

    messages = list(history.messages)
    if request.system is not None:
        messages.append({"role": "system", "content": request.system})
    messages.append({"role": "user", "content": request.content})
    body = {**request.passed_on, "model": server.model_name, "messages": messages, "stream": False}

    upstream = await open_upstream(
        server, "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    try:
        data = await upstream.aread()
    except httpx.HTTPError as error:
        raise OpenAIError(
            502,
            f"{server.model_name} stopped before it finished replying: {error}",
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
            502, f"{server.model_name}'s reply isn't a chat completion: {error}", "server_error"
        ) from error

    save = partial(
        store.save_turn,
        request.conversation_id,
        model=server.model_name,
        system=request.system,
        message=request.content,
        asked_at=asked_at,
        reply=reply,
    )
    conversation_id = await to_thread.run_sync(save)
    return JSONResponse(
        {**completion, "conversation_id": conversation_id}, headers={"Conversation-Id": conversation_id}
    )
