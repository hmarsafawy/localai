"""Fitting a conversation's history into the model's context
(services/history_fit.py), with a count that needs no model. The route's use of
it, against the fake llama-server, is in llama_server/test_conversations.py."""

from __future__ import annotations

import math
from typing import Any

import anyio
import pytest

from services.history_fit import Fitted, Message, fit_history, reply_room

# A template that adds 3 tokens around each message, as real ones do.
AROUND = 3


def said(role: str, words: int) -> Message:
    return {"role": role, "content": " ".join([role] * words)}


class Counter:
    """Counts a token a word, plus the template's tokens, and how often it was asked."""

    def __init__(self) -> None:
        self.counts = 0

    async def __call__(self, messages: list[Message]) -> int:
        self.counts += 1
        return sum(len(message["content"].split()) + AROUND for message in messages)


def fitted(history: list[Message], new: list[Message], budget: int) -> tuple[Fitted, int]:
    """The messages that fit, and how many times the prompt was counted."""
    counter = Counter()
    result = anyio.run(fit_history, history, new, budget, counter)
    return result, counter.counts


def chat(turns: int) -> list[Message]:
    """A system prompt and `turns` turns of 4 + 6 words: 16 tokens a turn with the template's."""
    history = [said("system", 2)]
    for _ in range(turns):
        history += [said("user", 4), said("assistant", 6)]
    return history


NEW = [said("user", 5)]


def test_a_history_that_fits_is_sent_whole_after_one_count() -> None:
    history = chat(3)
    # 5 for the system prompt, 3 × 16, and 8 for the new message.
    result, counts = fitted(history, NEW, budget=61)
    assert result == Fitted([*history, *NEW], 0)
    assert counts == 1


def test_a_new_conversation_isnt_counted() -> None:
    new = [said("system", 2), said("user", 5)]
    result, counts = fitted([], new, budget=0)
    assert result == Fitted(new, 0)
    assert counts == 0


@pytest.mark.parametrize("turns", [1, 2, 3, 7, 60])
def test_the_fewest_turns_are_left_out_the_oldest_first(turns: int) -> None:
    history = chat(turns)
    full = 5 + 16 * turns + 8
    # Every budget from one that fits nothing but the system prompt and the new
    # message, up to one that fits it all.
    for budget in range(12, full + 1):
        result, counts = fitted(history, NEW, budget)
        # Found by trying each in turn, oldest first.
        left_out = next((n for n in range(turns + 1) if 5 + 16 * (turns - n) + 8 <= budget), turns)
        assert result.omitted == 2 * left_out
        assert result.messages == [history[0], *history[1 + 2 * left_out :], *NEW]
        # One count, then halving between 1 and all of them.
        assert counts <= 1 + math.ceil(math.log2(turns))


def test_when_nothing_fits_only_the_system_prompt_and_the_new_message_go() -> None:
    history = chat(4)
    result, _ = fitted(history, NEW, budget=0)
    assert result == Fitted([history[0], *NEW], 8)


def test_a_turn_is_left_out_with_all_that_follows_its_message() -> None:
    """Up to the next user message, so the roles still take turns."""
    first = [said("user", 1), said("assistant", 1), said("assistant", 1)]
    second = [said("user", 1), said("assistant", 1)]
    result, _ = fitted([*first, *second], NEW, budget=2 * (1 + AROUND) + 5 + AROUND)
    assert result == Fitted([*second, *NEW], 3)


@pytest.mark.parametrize(
    ("settings", "room"),
    [
        # A quarter of the context, at most 4,096.
        ({}, 512),
        ({"temperature": 0}, 512),
        ({"max_tokens": None}, 512),
        # What the request limits the reply to.
        ({"max_tokens": 100}, 100),
        ({"max_tokens": 5000}, 5000),
        # llama-server's own order: n_predict, then max_completion_tokens, then max_tokens.
        ({"max_completion_tokens": 6, "max_tokens": 5}, 6),
        ({"n_predict": 7, "max_completion_tokens": 6, "max_tokens": 5}, 7),
        ({"n_predict": None, "max_tokens": 5}, 5),
        # -1 is no limit, even with another field set after it.
        ({"n_predict": -1, "max_tokens": 4}, 512),
        # What llama-server would refuse, or a reply of nothing.
        ({"max_tokens": "100"}, 512),
        ({"max_tokens": True}, 512),
        ({"max_tokens": 0}, 512),
    ],
)
def test_the_reply_is_given_the_room_it_asks_for(settings: dict[str, Any], room: int) -> None:
    assert reply_room(2048, settings) == room


@pytest.mark.parametrize(("context_size", "room"), [(40, 10), (2048, 512), (16384, 4096), (262144, 4096)])
def test_without_a_limit_the_reply_gets_a_quarter_up_to_4096(context_size: int, room: int) -> None:
    assert reply_room(context_size, {}) == room
