"""Conversations kept in the database, for `POST /chat` and `/conversations`.

- A turn is saved whole, in one transaction: the user's message and the reply
  together, and the conversation too when it's new. A reply that failed saves
  nothing, so the client can just send the message again. A streamed reply
  that's cut short is kept as far as it got (`ReplyRecorder`), since the client
  has seen that much.
- One reply at a time per conversation. A second message sent while the first is
  being answered would be answered from the same history, and the two exchanges
  would then be stored one after the other as if the second had seen the first.
- Images are a turn too: the prompt as the user's message, and a reply holding
  the pictures. Most chat models can't see pictures, so the reply's text is a
  note saying what was made, which is what the model is sent with the history.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from models.conversations import Conversation, ConversationSummary, Message, MessageImage
from services.database import Database, database
from services.image_generation import GeneratedImage
from services.saved_images import SavedImages, saved_images

# A title is the first message, cut to this many characters.
TITLE_LENGTH = 80


class ConversationNotFoundError(Exception):
    pass


class ImageNotFoundError(Exception):
    pass


class ConversationBusyError(Exception):
    """A reply to the conversation is being written, or it's being deleted."""


@dataclass(frozen=True)
class Reply:
    """What the model replied, as llama-server reported it."""

    content: str
    reasoning: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @classmethod
    def from_completion(cls, completion: Any) -> Reply:
        """From llama-server's chat completion, not streamed. Raises ValueError
        if it isn't one. Anything but the reply's text may be missing."""
        try:
            choice = completion["choices"][0]
            message = choice["message"]
            content = message.get("content") or ""
        except (LookupError, TypeError, AttributeError) as error:
            raise ValueError("it has no `choices[0].message`") from error
        if not isinstance(content, str):
            raise ValueError("its `content` isn't text")
        usage = completion.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return cls(
            content=content,
            # Where llama-server puts a thinking model's thoughts, unless it was
            # told to leave them in the content.
            reasoning=_of_type(message.get("reasoning_content"), str) or None,
            finish_reason=_of_type(choice.get("finish_reason"), str),
            prompt_tokens=_of_type(usage.get("prompt_tokens"), int),
            completion_tokens=_of_type(usage.get("completion_tokens"), int),
        )


class ReplyRecorder:
    """Reads a streamed reply as it's passed on to the client, so it can be
    saved once it ends.

    llama-server streams server-sent events: a `data:` line for each piece of
    the reply, holding a chat completion chunk, then `data: [DONE]`. A piece of
    the stream can end partway through a line, so the rest of a line is kept
    until the next piece completes it."""

    def __init__(self) -> None:
        self._partial_line = b""
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self.finish_reason: str | None = None
        self._usage: dict[str, Any] = {}
        self._timings: dict[str, Any] = {}

    def feed(self, data: bytes) -> None:
        *lines, self._partial_line = (self._partial_line + data).split(b"\n")
        for line in lines:
            self._read(line.rstrip(b"\r"))

    def _read(self, line: bytes) -> None:
        # Anything else is the blank line between events, or a comment.
        if not line.startswith(b"data:"):
            return
        try:
            chunk = json.loads(line.removeprefix(b"data:"))
        except ValueError:
            # `[DONE]`, or something that isn't a chunk.
            return
        if not isinstance(chunk, dict):
            return
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            if isinstance(delta, dict):
                if isinstance(content := delta.get("content"), str):
                    self._content.append(content)
                if isinstance(reasoning := delta.get("reasoning_content"), str):
                    self._reasoning.append(reasoning)
            if isinstance(finish_reason := choices[0].get("finish_reason"), str):
                self.finish_reason = finish_reason
        if isinstance(usage := chunk.get("usage"), dict):
            self._usage = usage
        if isinstance(timings := chunk.get("timings"), dict):
            self._timings = timings

    def reply(self, unfinished: str) -> Reply | None:
        """What came, as a reply. If the model didn't finish it, `unfinished`
        is its finish_reason, and if nothing came either, there's no reply."""
        content = "".join(self._content)
        reasoning = "".join(self._reasoning)
        if self.finish_reason is None and not content and not reasoning:
            return None
        prompt_tokens, completion_tokens = self._token_counts()
        return Reply(
            content=content,
            reasoning=reasoning or None,
            finish_reason=self.finish_reason or unfinished,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _token_counts(self) -> tuple[int | None, int | None]:
        """From `usage`, which llama-server streams only when the client asks
        for it (`stream_options.include_usage`), or else from the `timings` in
        its last chunk. Those split the prompt into the tokens it found in its
        cache (`cache_n`) and those it read (`prompt_n`), so the whole prompt is
        their sum. Both were checked against `usage` on b12359: 31 + 1 = 32."""
        prompt = _of_type(self._usage.get("prompt_tokens"), int)
        completion = _of_type(self._usage.get("completion_tokens"), int)
        cached = _of_type(self._timings.get("cache_n"), int)
        read = _of_type(self._timings.get("prompt_n"), int)
        if prompt is None and cached is not None and read is not None:
            prompt = cached + read
        if completion is None:
            completion = _of_type(self._timings.get("predicted_n"), int)
        return prompt, completion


@dataclass(frozen=True)
class History:
    # The chat model that replied last, if any did.
    model: str | None
    # As the model is sent them: `role` and `content`, in order. Reasoning is
    # left out, as thinking models' chat templates (Qwen3's, DeepSeek-R1's)
    # leave earlier turns' thinking out anyway.
    messages: list[dict[str, str]] = field(default_factory=list)


def new_conversation_id() -> str:
    return uuid.uuid4().hex


def now() -> str:
    # Microseconds always, so every time has the same width and they sort as text.
    return datetime.now(UTC).isoformat(timespec="microseconds")


def title_from(text: str) -> str:
    """The first message with its whitespace collapsed, cut at a word to
    TITLE_LENGTH characters, ending in "…" when cut."""
    words = " ".join(text.split())
    if len(words) <= TITLE_LENGTH:
        return words
    # One character short, for the "…".
    cut = words[: TITLE_LENGTH - 1]
    if words[TITLE_LENGTH - 1] != " ":
        # It ends inside a word, so go back to the space before it, unless that
        # would lose more than half the title, as with a long URL.
        space = cut.rfind(" ")
        if space > TITLE_LENGTH // 2:
            cut = cut[:space]
    return cut.rstrip() + "…"


def image_note(prompt: str, count: int) -> str:
    """The text of a reply with images. The prompt is cut as a title is: the
    model has it in full, in the message before."""
    made = "an image" if count == 1 else f"{count} images"
    return f'[Generated {made}: "{title_from(prompt)}"]'


class ConversationStore:
    def __init__(self, db: Database = database, images: SavedImages = saved_images) -> None:
        self._db = db
        self._images = images
        self._busy: set[str] = set()
        self._lock = threading.Lock()

    @contextmanager
    def hold(self, conversation_id: str) -> Iterator[None]:
        """Holds the conversation while a reply to it is written, or while it's
        deleted. Raises ConversationBusyError if something else holds it."""
        with self._lock:
            if conversation_id in self._busy:
                raise ConversationBusyError(
                    f"A reply to conversation {conversation_id} is being written. Try again once it's in."
                )
            self._busy.add(conversation_id)
        try:
            yield
        finally:
            with self._lock:
                self._busy.discard(conversation_id)

    def history(self, conversation_id: str) -> History:
        with self._db.transaction() as connection:
            row = connection.execute("SELECT model FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            if row is None:
                raise _not_found(conversation_id)
            messages = connection.execute(
                "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,)
            ).fetchall()
        return History(model=row[0], messages=[{"role": role, "content": content} for role, content in messages])

    def save_turn(
        self,
        conversation_id: str,
        *,
        new: bool,
        model: str,
        system: str | None,
        message: str,
        asked_at: str,
        reply: Reply,
    ) -> None:
        """Saves the user's message and the reply, starting the conversation if
        it's `new`."""
        replied_at = now()
        with self._db.transaction() as connection:
            _insert_question(connection, conversation_id, new, model, system, message, asked_at, replied_at)
            _insert(
                connection,
                conversation_id,
                "assistant",
                reply.content,
                replied_at,
                model=model,
                reasoning=reply.reasoning,
                finish_reason=reply.finish_reason,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
            )

    def save_images(
        self,
        conversation_id: str,
        *,
        new: bool,
        system: str | None,
        prompt: str,
        asked_at: str,
        width: int,
        height: int,
        images: Sequence[GeneratedImage],
    ) -> Message:
        """Saves the prompt and the reply with its pictures, starting the
        conversation if it's `new`, and returns the reply. The conversation's
        model stays the chat model it had. Raises OSError if the files can't
        be written."""
        replied_at = now()
        content = image_note(prompt, len(images))
        model = images[0].model
        saved = [MessageImage(id=uuid.uuid4().hex, width=width, height=height, seed=image.seed) for image in images]
        # The files first, so that no record is ever without its file.
        self._images.write({record.id: image.png for record, image in zip(saved, images)})
        try:
            with self._db.transaction() as connection:
                _insert_question(connection, conversation_id, new, None, system, prompt, asked_at, replied_at)
                message_id = _insert(connection, conversation_id, "assistant", content, replied_at, model=model)
                connection.executemany(
                    "INSERT INTO images (id, message_id, position, width, height, seed) VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (image.id, message_id, position, image.width, image.height, image.seed)
                        for position, image in enumerate(saved)
                    ],
                )
        except BaseException:
            self._images.delete(image.id for image in saved)
            raise
        return Message(
            id=message_id,
            role="assistant",
            content=content,
            images=saved,
            model=model,
            created_at=datetime.fromisoformat(replied_at),
        )

    def image(self, image_id: str) -> bytes:
        """The picture's PNG. Only an id that's in the database is looked for
        on the disk, so nothing else there can be asked for."""
        with self._db.transaction() as connection:
            found = connection.execute("SELECT 1 FROM images WHERE id = ?", (image_id,)).fetchone()
        if found is None:
            raise ImageNotFoundError(f"No image {image_id}.")
        try:
            return self._images.read(image_id)
        except FileNotFoundError as error:
            raise ImageNotFoundError(f"Image {image_id}'s file is gone from the data folder.") from error

    def summaries(self, limit: int = 50, offset: int = 0) -> list[ConversationSummary]:
        """Newest first: the one replied to last at the top. The count comes
        from the index on messages, so no message is read."""
        with self._db.transaction() as connection:
            cursor = connection.execute(
                """
                SELECT id, title, model, created_at, updated_at,
                    (SELECT count(*) FROM messages WHERE conversation_id = conversations.id) AS message_count
                FROM conversations
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
            return [ConversationSummary.model_validate(row) for row in _rows(cursor)]

    def get(self, conversation_id: str) -> Conversation:
        with self._db.transaction() as connection:
            cursor = connection.execute(
                "SELECT id, title, model, created_at, updated_at FROM conversations WHERE id = ?", (conversation_id,)
            )
            found = _rows(cursor)
            if not found:
                raise _not_found(conversation_id)
            cursor = connection.execute(
                """
                SELECT id, role, content, reasoning, model, finish_reason, prompt_tokens, completion_tokens, created_at
                FROM messages WHERE conversation_id = ? ORDER BY id
                """,
                (conversation_id,),
            )
            rows = _rows(cursor)
            images: dict[int, list[dict[str, Any]]] = {}
            for image in _images_of(connection, conversation_id):
                images.setdefault(image["message_id"], []).append(image)
        messages = [Message.model_validate({**row, "images": images.get(row["id"], [])}) for row in rows]
        return Conversation.model_validate({**found[0], "message_count": len(messages), "messages": messages})

    def delete(self, conversation_id: str) -> None:
        """Deletes the conversation with its messages and pictures, and gives
        their space back to the disk. Not while a reply to it is being written."""
        with self.hold(conversation_id):
            with self._db.transaction() as connection:
                images = [image["id"] for image in _images_of(connection, conversation_id)]
                deleted = connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
                if deleted.rowcount == 0:
                    raise _not_found(conversation_id)
            self._images.delete(images)
            self._db.reclaim_space()


def _insert_question(
    connection: sqlite3.Connection,
    conversation_id: str,
    new: bool,
    chat_model: str | None,
    system: str | None,
    message: str,
    asked_at: str,
    replied_at: str,
) -> None:
    """The first half of a turn: the conversation if it's `new`, or else its
    time and model brought up to date, then the user's message. Without a
    `chat_model` it keeps the one it had."""
    if new:
        connection.execute(
            "INSERT INTO conversations (id, title, model, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, title_from(message), chat_model, asked_at, replied_at),
        )
        if system is not None:
            _insert(connection, conversation_id, "system", system, asked_at)
    else:
        updated = connection.execute(
            "UPDATE conversations SET model = coalesce(?, model), updated_at = ? WHERE id = ?",
            (chat_model, replied_at, conversation_id),
        )
        if updated.rowcount == 0:
            raise _not_found(conversation_id)
    _insert(connection, conversation_id, "user", message, asked_at)


def _images_of(connection: sqlite3.Connection, conversation_id: str) -> list[dict[str, Any]]:
    """Every picture in the conversation, in order."""
    cursor = connection.execute(
        """
        SELECT images.id, message_id, width, height, seed
        FROM messages JOIN images ON images.message_id = messages.id
        WHERE conversation_id = ? ORDER BY message_id, position
        """,
        (conversation_id,),
    )
    return _rows(cursor)


def _insert(
    connection: sqlite3.Connection,
    conversation_id: str,
    role: str,
    content: str,
    created_at: str,
    *,
    model: str | None = None,
    reasoning: str | None = None,
    finish_reason: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> int:
    """Returns the message's id."""
    cursor = connection.execute(
        """
        INSERT INTO messages (conversation_id, role, model, finish_reason, prompt_tokens, completion_tokens,
            created_at, reasoning, content)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (conversation_id, role, model, finish_reason, prompt_tokens, completion_tokens, created_at, reasoning, content),
    )
    assert cursor.lastrowid is not None
    return cursor.lastrowid


def _of_type[T](value: Any, kind: type[T]) -> T | None:
    return value if isinstance(value, kind) else None


def _rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def _not_found(conversation_id: str) -> ConversationNotFoundError:
    return ConversationNotFoundError(f"No conversation {conversation_id}.")


conversation_store = ConversationStore()
