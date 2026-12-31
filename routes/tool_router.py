"""`GET /tools`: what a chat model can use while it replies at `/chat`."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from routes.inference_router import require_api_key
from services.chat_tools import TOOLS

router = APIRouter(dependencies=[Depends(require_api_key)])


class ToolInfo(BaseModel):
    # What to send in `tools` at `/chat`.
    name: str
    description: str
    # The arguments' JSON schema.
    parameters: dict[str, Any]


@router.get("")
async def list_tools() -> list[ToolInfo]:
    """The tools, as the chat model is told about them. `generate_image` is only
    offered to it when there's an image model to use."""
    return [
        ToolInfo(name=tool.name, description=tool.description, parameters=tool.parameters()) for tool in TOOLS.values()
    ]
