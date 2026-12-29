from __future__ import annotations

from pydantic import BaseModel


class ToolCall(BaseModel):
    """A tool the chat model asked for while replying, and what it gave back."""

    id: str
    name: str
    # As the model wrote them: a JSON object, as text. `{}` if what it wrote isn't one.
    arguments: str
    # What the model was told. Null while the tool is running.
    result: str | None = None
    # The tool couldn't do it, and `result` says why.
    failed: bool = False
