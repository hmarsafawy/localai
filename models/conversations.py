from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, computed_field

from models.tools import ToolCall


class ConversationSummary(BaseModel):
    """A conversation as listed, without its messages."""

    id: str
    # The first message, cut to 80 characters.
    title: str
    # The chat model that replied last, which the next message goes to unless it
    # names another. None if there have only been images.
    model: str | None = None
    # Counting the system prompt, if there is one.
    message_count: int
    created_at: datetime
    # When the last reply was saved.
    updated_at: datetime


class MessageImage(BaseModel):
    """A picture in a reply."""

    id: str
    width: int
    height: int
    # What to send to make it again, with the same prompt, model and size.
    seed: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def url(self) -> str:
        return f"/images/{self.id}"


class Message(BaseModel):
    id: int
    role: str  # "system" | "user" | "assistant"
    # For a reply with images, it's the note that tells the chat model about them.
    content: str
    images: list[MessageImage] = Field(default_factory=list)
    # The tools the model asked for here. What it said once it had their results
    # is the next message.
    tool_calls: list[ToolCall] = Field(default_factory=list)
    # What a thinking model thought before replying. It's kept, but not sent
    # back to the model with the history.
    reasoning: str | None = None
    # The rest are set on replies only.
    model: str | None = None
    # llama-server's: "stop" when the model ended the reply, "tool_calls" when it
    # stopped to use tools, "length" when it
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
