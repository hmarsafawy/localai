# Conversations

`POST /chat` chats with a running model in a conversation the app keeps, so a
client sends only the new message. `/v1` stays OpenAI's API as it is, where the
client sends the whole history every time and nothing is kept.

`routes/chat_router.py` serves `/chat`, `routes/conversation_router.py` serves
`/conversations`, and `services/conversations.py` keeps them in the database
(see [database.md](database.md)).

## Chatting

A message without `conversation_id` starts a conversation:

```http
POST /chat
{"content": "My name is Sam.", "system": "You are a helpful assistant."}
```

The reply is llama-server's chat completion, as `/v1/chat/completions` would
return it, with `conversation_id` added. The id is also in the
`Conversation-Id` header. A message with that id goes on from the
conversation's history:

```http
POST /chat
{"conversation_id": "3f2a9c…", "content": "What is my name?"}
```

| Field | What it does |
|---|---|
| `content` | The new message. Required, and not blank. |
| `conversation_id` | The conversation to go on with. Left out, a new one starts. |
| `model` | The model to reply. By default the one that replied last in the conversation, and for a new conversation the only one running. A model named once becomes the conversation's. |
| `system` | The system prompt. New conversations only: one that's going on keeps the one it began with. |
| Anything else | Passed on to llama-server as it is, such as `temperature`, `max_tokens` or `seed`. |
| `messages`, `prompt` | Refused: the conversation supplies the messages. |
| `tools`, `functions` | Refused: the history has no place for a tool's result, so a conversation that called one couldn't go on. Use `/v1`. |
| `stream` | True streams the reply as server-sent events, as `/v1` does (see [Streamed replies](#streamed-replies)). |

What llama-server is sent, every turn:
1. the system prompt, if there is one;
2. every earlier message, in order, with its role and text;
3. the new message.

A thinking model's reasoning is kept with its reply but not sent again. The
chat templates of thinking models such as Qwen3 and DeepSeek-R1 leave earlier
turns' thinking out anyway.

For now the whole history goes every time. A conversation that grows past the
model's context gets llama-server's error that the request exceeds it.

### When it fails

Nothing is saved when a message fails, so it can be sent again as it is. The
one exception is a streamed reply that's cut short once it has begun (see
[Streamed replies](#streamed-replies)). Errors are in OpenAI's format, `{"error": {"message", "type", "code"}}`, as at
`/v1`, except that a body that isn't valid gets FastAPI's 422.

| Status, `code` | When |
|---|---|
| 404 `conversation_not_found` | There's no conversation with that id. |
| 404 `model_not_found` | The model isn't running. The message names those that are. With no `model` and a conversation whose model was stopped, send one of them as `model`. |
| 503 `model_loading` | The model is still loading. `Retry-After` says to wait 5 seconds. |
| 409 `conversation_busy` | A reply to the conversation is still being written (see below). |
| 502 `model_unavailable` | llama-server couldn't be reached, or stopped before it finished replying. |
| 502 | llama-server's reply wasn't a chat completion. |
| llama-server's own | Passed on as they are, such as 400 for a request longer than the context. |

### One reply at a time

A conversation answers one message at a time, and another sent while a reply
is being written gets 409. If both were answered, each would be answered from
the same history, without the other. They'd then be saved one after the other
as if the second had seen the first, and the model would be sent that history
from then on.

A new conversation is held too, from the moment its id is made, since a
streamed reply's headers give the id out before the turn is saved.

A client that leaves before a reply that isn't streamed comes doesn't stop it.
The reply is written and saved, and is in `GET /conversations/{id}`.

### Streamed replies

With `"stream": true`, llama-server's events are passed on as they come,
unchanged. The conversation's id is only in the `Conversation-Id` header,
since an extra event in the stream would trip OpenAI's client libraries. The
reply is saved when the stream ends, and the conversation is let go before the
client sees the end, so the next message can follow at once.

How it's saved depends on how the stream ended:

| How it ended | What's saved | `finish_reason` |
|---|---|---|
| The model finished | The whole reply | The model's: `stop` or `length` |
| The client left | What had come. Closing the connection to llama-server also stops it generating, as the Stop button does in a chat app. | `stopped` |
| llama-server stopped partway, as in a crash | What had come | `interrupted` |
| It ended before any of the reply came | Nothing, not even the message, so it can be sent again | |

A reply cut short is kept because the client has seen that much. A turn with
no reply at all isn't, since a history with two user messages in a row breaks
some chat templates.

The token counts come from llama-server's last chunks. It sends `usage` only
when the request asks for it, with `"stream_options": {"include_usage": true}`.
Otherwise the counts come from the `timings` in its last chunk, which b12359
sends by default:
- **`completion_tokens`** is `predicted_n`.
- **`prompt_tokens`** is `cache_n + prompt_n`. llama-server reuses the part of a prompt it has seen before from its cache (`cache_n`) and reads only the rest (`prompt_n`), so neither alone is the whole prompt.

Measured on b12359 with SmolLM2-135M, asking the same question twice:
- the first time, `cache_n` 0 + `prompt_n` 32 = 32;
- the second time, `cache_n` 31 + `prompt_n` 1 = 32, which is the 32 that `usage.prompt_tokens` reported.

A build whose timings lack `cache_n` leaves `prompt_tokens` empty rather than
count only part of the prompt.

## What's kept

Each conversation has:
- **an id:** 32 hex digits (a random UUID);
- **a title:** its first message, with runs of whitespace made one space, cut to at most 80 characters;
- **the model that replied last;**
- **when it began and when it was last replied to.**

How a title is cut, when the message is longer than 80 characters:
- it's cut at 79 characters, leaving room for the "…" that ends it;
- if that's inside a word, it goes back to the space before the word, unless that would drop more than half the title (40 characters), as with a long link, which is then cut where it is.

Each message has:
- **its role:** `system`, `user` or `assistant`;
- **its text,** and a thinking model's **`reasoning`**;
- **when it was sent:** a user's message when the app got it, a reply when it was saved;
- and on replies, as llama-server reported them:
  - **`model`:** the model that wrote it;
  - **`finish_reason`:** `stop` when the model ended the reply, `length` when it hit `max_tokens` or the end of the context. A streamed reply cut short is `stopped` or `interrupted` (see above);
  - **`prompt_tokens`:** the whole prompt the model read: the system prompt, the history and the new message, laid out by the model's chat template;
  - **`completion_tokens`:** the reply's length in tokens.

A turn saves both messages in one transaction, so a conversation never has a
question without its reply. Times are UTC, in ISO 8601 with microseconds.

## Listing and deleting

| Request | What it does |
|---|---|
| `GET /conversations?limit=50&offset=0` | Newest first, by when each was last replied to, without the messages. `limit` is 1–500, 50 by default. `message_count` includes the system prompt. |
| `GET /conversations/{id}` | The conversation with every message, in order. |
| `DELETE /conversations/{id}` | Deletes it with its messages, and gives the space back to the disk. 204, or 409 while a reply to it is being written. |

`/chat` and `/conversations` need `LOCALAI_API_KEY` when it's set, as `/v1`
does, since they hold what was said.
