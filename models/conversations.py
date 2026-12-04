from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ConversationSummary(BaseModel):
    """A conversation as listed, without its messages."""

    id: str
    # The first message, cut to 80 characters.
    title: str
    # The model that replied last, which the next message goes to unless it names another.
    model: str | None = None
    # Counting the system prompt, if there is one.
    message_count: int
    created_at: datetime
    # When the last reply was saved.
    updated_at: datetime


class Message(BaseModel):
    id: int
    role: str  # "system" | "user" | "assistant"
    content: str
    # What a thinking model thought before replying. It's kept, but not sent
    # back to the model with the history.
    reasoning: str | None = None
    # The rest are set on replies only.
    model: str | None = None
    # llama-server's: "stop" when the model ended the reply, "length" when it
    # hit `max_tokens` or the end of the context. A streamed reply cut short is
    # "stopped" when the client left, and "interrupted" when llama-server
    # stopped partway.
    finish_reason: str | None = None
    # The tokens llama-server read (the whole history), and the reply's.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    created_at: datetime


class Conversation(ConversationSummary):
    messages: list[Message] = Field(default_factory=list)
