from __future__ import annotations

from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from models.conversations import Conversation, ConversationSummary, Message
from schemas.images import ImageSettings

# Fields of OpenAI's chat request that /chat can't take, and why.
REFUSED_FIELDS = {
    "messages": (
        "The conversation keeps the messages: send only the new one, as `content`. To send messages of your "
        "own, use /v1/chat/completions."
    ),
    "prompt": "Send the message as `content`. For a plain completion, use /v1/completions.",
    # The history has no place for a tool's result, so a conversation that
    # called one couldn't go on.
    "tools": "/chat doesn't call tools yet. Use /v1/chat/completions.",
    "functions": "/chat doesn't call functions. Use /v1/chat/completions.",
}


class ConversationTurn(BaseModel):
    """What's said about the conversation when a message is sent to it."""

    conversation_id: str | None = Field(default=None, max_length=64)
    system: str | None = None

    @model_validator(mode="after")
    def _system_starts_a_conversation(self) -> Self:
        if self.system is not None and self.conversation_id is not None:
            raise ValueError("`system` can only start a conversation. One that's going on keeps the one it began with.")
        return self


class ChatRequest(ConversationTurn):
    """One message in a conversation. Without `conversation_id` it starts a new
    one; with it, it goes on from that conversation's history.

    `model` defaults to the model that replied last in the conversation, and
    for a new one to the only model running. `system` sets a new conversation's
    system prompt. With `stream`, the reply comes as server-sent events, as at
    `/v1`. Any other field, such as `temperature` or `max_tokens`, is passed on
    to llama-server as it is."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={"examples": [{"content": "My name is Sam.", "system": "You are a helpful assistant."}]},
    )

    model: str | None = Field(default=None, max_length=300)
    content: str
    stream: bool = False

    @model_validator(mode="before")
    @classmethod
    def _refuse_what_the_conversation_keeps(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for name, reason in REFUSED_FIELDS.items():
                if name in data:
                    raise ValueError(f"`{name}` can't be sent to /chat. {reason}")
        return data

    @field_validator("content")
    @classmethod
    def _not_blank(cls, content: str) -> str:
        if not content.strip():
            raise ValueError("The message is empty.")
        return content

    @property
    def passed_on(self) -> dict[str, Any]:
        """The fields for llama-server, such as `temperature`."""
        return dict(self.model_extra or {})


class ChatImageRequest(ConversationTurn, ImageSettings):
    """Images for a conversation. Without `conversation_id` it starts a new
    one, whose system prompt `system` sets, for the messages after it. `model`
    is a downloaded image model's repo, with `:quantization` when several of it
    are downloaded; by default the only one there is."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"prompt": "A red fox in the snow", "size": "1024x1024"}]}
    )

    @field_validator("prompt")
    @classmethod
    def _not_blank(cls, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("The prompt is empty.")
        return prompt


class ChatImageResponse(BaseModel):
    conversation_id: str
    # The reply, as `/conversations` gives it, with its `images`.
    message: Message


class ConversationSummaryResponse(ConversationSummary):
    model_config = ConfigDict(from_attributes=True)


class ConversationResponse(Conversation):
    model_config = ConfigDict(from_attributes=True)
