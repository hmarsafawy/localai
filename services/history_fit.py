"""Fits a conversation's history into the model's context.

`/chat` sends the whole history every turn, so a long conversation outgrows
the context in the end. When the prompt wouldn't leave room for the reply, the
oldest turns are left out of what's sent, fewest first. The conversation itself
keeps every message. The rule, its numbers and how they were measured are in
docs/conversations.md."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# As a chat request has them. One with `tool_calls` is followed by their results,
# with the role `tool`.
Message = dict[str, Any]
# The prompt's length in tokens: the messages laid out by the model's chat
# template, as the model will read them.
CountTokens = Callable[[list[Message]], Awaitable[int]]

# The fields llama-server reads the reply's limit from, in the order it reads
# them: measured on b12359, n_predict wins over max_completion_tokens, which
# wins over max_tokens, and -1 in the first one set means no limit.
REPLY_LIMIT_FIELDS = ("n_predict", "max_completion_tokens", "max_tokens")
# Without a limit, the room kept for the reply is a quarter of the context, so
# the history keeps three quarters, and at most 4,096 tokens: about 3,000
# English words at 0.75 words a token. The two meet at 16,384 tokens, the
# context the app rates models for (16,384 / 4 = 4,096). It's room kept, not a
# limit: a reply goes on until it reaches one, or the context is full.
DEFAULT_REPLY_SHARE = 4
DEFAULT_REPLY_TOKENS = 4096
# Where a reply is stopped when the request sets no limit: about 12,000 English
# words. Some models now and then never end a reply but repeat themselves, and
# with nothing else to stop them that goes on until the context is full, which
# can take the better part of an hour (docs/conversations.md).
MAX_REPLY_TOKENS = 16_384


def with_reply_limit(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The request's fields, with a limit on the reply if they set none. -1 is
    one they set: it means no limit."""
    if any(settings.get(name) is not None for name in REPLY_LIMIT_FIELDS):
        return dict(settings)
    return {**settings, "max_tokens": MAX_REPLY_TOKENS}


def reply_room(context_size: int, settings: Mapping[str, Any]) -> int:
    """The tokens to keep free for the reply: the request's limit on it when it
    sets one, since that's what it asked to be able to get."""
    for name in REPLY_LIMIT_FIELDS:
        value = settings.get(name)
        if value is None:
            continue
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        # -1 for no limit, or a value llama-server will refuse anyway.
        break
    return min(context_size // DEFAULT_REPLY_SHARE, DEFAULT_REPLY_TOKENS)


@dataclass(frozen=True)
class Fitted:
    messages: list[Message]
    # How many of the history's messages were left out: the oldest. Tools' results
    # aren't counted, since the conversation keeps them in the message that asked.
    omitted: int


async def fit_history(history: Sequence[Message], new: Sequence[Message], budget: int, count: CountTokens) -> Fitted:
    """The messages to send: the history's system prompt, as many of its latest
    turns as fit in `budget` tokens with them, and the `new` messages.

    A turn is a user message and the reply after it, with any tools it used, and
    turns are left out whole, so the roles still take turns: some chat templates (Mistral's,
    Gemma's) refuse a history where they don't. The system prompt and the new
    message are always sent. If they don't fit even alone, every earlier turn
    is left out, and llama-server's reply says whether what's left fits the
    context at all.

    The prompt is counted whole each time, since the template adds tokens
    around each message. Leaving out more turns never makes it longer, so the
    fewest to leave out are found by halving: 1 count when it all fits, and
    1 + ceil(log2(turns)) when it doesn't, 7 for 60 turns."""
    start = 0
    while start < len(history) and history[start]["role"] == "system":
        start += 1
    kept, turns = list(history[:start]), _turns(history[start:])

    def without(left_out: int) -> list[Message]:
        return [*kept, *(message for turn in turns[left_out:] for message in turn), *new]

    async def fits(left_out: int) -> bool:
        return await count(without(left_out)) <= budget

    if not turns or await fits(0):
        return Fitted(without(0), 0)
    # The fewest left out that fit, between 1 and all of them. When none fit,
    # this ends at all of them without counting that.
    low, high = 1, len(turns)
    while low < high:
        middle = (low + high) // 2
        if await fits(middle):
            high = middle
        else:
            low = middle + 1
    return Fitted(without(low), sum(message["role"] != "tool" for turn in turns[:low] for message in turn))


def _turns(messages: Sequence[Message]) -> list[list[Message]]:
    """The messages in turns, each starting at a user message."""
    turns: list[list[Message]] = []
    for message in messages:
        if message["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns
