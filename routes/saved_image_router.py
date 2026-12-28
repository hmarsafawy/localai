"""`GET /images/{id}`: the pictures made in conversations. With
`LOCALAI_API_KEY` set they need it too, like the conversations they're in."""

from __future__ import annotations

from anyio import to_thread
from fastapi import APIRouter, Depends, HTTPException, Response

from routes.inference_router import require_api_key
from services.conversations import ImageNotFoundError, conversation_store as store

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/{image_id}", response_class=Response, responses={200: {"content": {"image/png": {}}}})
async def get_image(image_id: str) -> Response:
    """The picture, as a PNG. It's there for as long as its conversation is."""
    try:
        png = await to_thread.run_sync(store.image, image_id)
    except ImageNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return Response(png, media_type="image/png")
