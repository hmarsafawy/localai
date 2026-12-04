"""The conversations kept by `POST /chat`. With `LOCALAI_API_KEY` set they need
it too, like `/chat`, since they hold what was said."""

from __future__ import annotations

from anyio import to_thread
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from models.conversations import Conversation, ConversationSummary
from routes.inference_router import require_api_key
from schemas.conversations import ConversationResponse, ConversationSummaryResponse
from services.conversations import ConversationBusyError, ConversationNotFoundError, conversation_store as store

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("", response_model=list[ConversationSummaryResponse])
async def list_conversations(
    limit: int = Query(default=50, ge=1, le=500), offset: int = Query(default=0, ge=0)
) -> list[ConversationSummary]:
    """Newest first, by when each was last replied to, without their messages."""
    return await to_thread.run_sync(store.summaries, limit, offset)


@router.get("/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(conversation_id: str) -> Conversation:
    """The conversation with its messages, in order, the system prompt first if it has one."""
    try:
        return await to_thread.run_sync(store.get, conversation_id)
    except ConversationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conversation_id: str) -> Response:
    """Deletes the conversation and its messages for good. Not while a reply to it is being written."""
    try:
        await to_thread.run_sync(store.delete, conversation_id)
    except ConversationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ConversationBusyError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return Response(status_code=status.HTTP_204_NO_CONTENT)
