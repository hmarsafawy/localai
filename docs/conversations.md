# Conversations

`POST /chat` chats with a running model in a conversation the app keeps, so a
client sends only the new message. `/v1` stays OpenAI's API as it is, where the
client sends the whole history every time and nothing is kept.

`routes/chat_router.py` serves `/chat`, `routes/conversation_router.py` serves
`/conversations`, `routes/saved_image_router.py` serves `/images`, and `services/conversations.py` keeps them in the database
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
| `tools` | The names of the tools the model may use (see [Tools](#tools)). By default all of them, and none with `[]`. |
| `image_model` | The image model for the tool that makes images: a downloaded one's repo, with `:quantization` when several of it are downloaded. By default the only one there is. |
| `functions`, `tool_choice` | Refused. For tools of your own, use `/v1`. |
| `stream` | True streams the reply as server-sent events, as `/v1` does (see [Streamed replies](#streamed-replies)). |

The reply's headers:

| Header | What it says |
|---|---|
| `Conversation-Id` | The conversation's id. |
| `Conversation-Omitted-Messages` | How many of the oldest messages were left out of what the model was sent, to fit its context. 0 when the whole history went. |

What llama-server is sent, every turn:
1. the system prompt, if there is one;
2. every earlier message, in order, with its role and text, and any tools it
   used with their results, less the oldest once they no longer fit (see below);
3. the new message.

A thinking model's reasoning is kept with its reply but not sent again. The
chat templates of thinking models such as Qwen3 and DeepSeek-R1 leave earlier
turns' thinking out anyway.

Once the history no longer leaves room for the reply in the model's context,
its oldest turns are left out of what's sent. The conversation keeps them. See
[When the history outgrows the context](#when-the-history-outgrows-the-context).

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

A client that leaves stops the reply, streamed or not, and the conversation can
go on. What had come of a streamed reply is kept (see below). One that isn't
streamed comes only when it's finished, so nothing of it is kept, and the
message can be sent again. `/v1` stops the same way.

### Replies that don't end

Models now and then never end a reply but repeat themselves, small and heavily
compressed ones most of all. So `/chat` stops a reply at 16,384 tokens, about
12,000 English words, when the request sets no limit. It's saved as far as it
got, with the `finish_reason` `length`.
- **To set another limit,** send `max_tokens`. -1 is no limit.
- **When the model uses tools,** each round has the limit to itself. A round that
  reaches it ends the reply.
- **`/v1` sets none,** since requests to it are passed on as they are.
- **It isn't room kept for the reply** when the history is fitted to the
  context (see [below](#when-the-history-outgrows-the-context)). A context of
  16,384 or less ends the reply before the limit does.

Why it's needed: Qwen3.5-9B (UD-IQ2_XXS), asked "What is my name?" in a
conversation that said, wrote over 120,000 tokens in about 25 minutes before
it was stopped by hand. Only its 227,328-token context would have ended it.
Asked again 29 times with a limit of 1,500 tokens, it reached that limit 4 times,
thinking the same thought over and over. The longest reply that ended by itself
was 584 tokens. At the 115 tokens a second it began with, 16,384 tokens take
about 2 and a half minutes.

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

### When the history outgrows the context

Every turn sends the whole history, so a long conversation fills the model's
context in the end. Before it does, the oldest turns are left out of what's
sent. The conversation keeps them, and `GET /conversations/{id}` still has
every message. The `Conversation-Omitted-Messages` header says how many were
left out. `services/history_fit.py` does it.

**The budget.** The prompt can take the context, less the room kept for the
reply:

```
budget = context − reply room
```

- **The context** is what llama-server loaded, `loaded.context_size` in
  `GET /servers`. llama-server's 4 slots share one cache, so one request can
  use all of it. For a 2,048-token context, b12359 logged
  `n_ctx_slot = 2048, kv_unified = 'true'`.
- **The reply room** is the limit the request sets on the reply, if it sets
  one. That's the first of `n_predict`, `max_completion_tokens` and
  `max_tokens` that's set, which is the order llama-server reads them in.
  Measured on b12359:
  - `max_tokens` 5 with `n_predict` 7 wrote 7 tokens;
  - `max_tokens` 5 with `max_completion_tokens` 6 wrote 6;
  - -1 in the first one set means no limit.
- **When the request sets none,** the reply room is a quarter of the context, up to
  4,096 tokens:

| Context | Reply room | Budget |
|---|---|---|
| 2,048 | 2,048 / 4 = 512 | 1,536 |
| 16,384 | 16,384 / 4 = 4,096 | 12,288 |
| 262,144 | 4,096 | 258,048 |

Why it's worked out this way:
- **The room has to be kept.** llama-server doesn't drop the start of the
  context to make room: a reply stops where the context ends. Measured: a
  1,931-token prompt in a 2,048-token context, with no limit, got a 117-token
  reply that ended with `finish_reason` `length` (1,931 + 117 = 2,048).
- **A quarter** keeps three quarters of a small context for the history.
- **4,096 tokens** is about 3,000 English words, at 0.75 words a token. That's
  room for a long answer, or for a thinking model's reasoning and its answer.
- **The two meet at 16,384,** the context the app rates models for.
- **It's room kept, not a limit.** When the history is shorter, the reply
  can run on to [its limit](#replies-that-dont-end), or until the context is full.
- **A limit as big as the context** leaves no room for any of the history, so
  every earlier turn is left out. llama-server still takes it: b12359 accepted
  `max_tokens` 5,000 with a 2,048-token context, and stopped at the context's
  end.

**Counting the prompt.** The prompt is counted as llama-server will read it,
with the model's own template and tokenizer:
1. `POST /apply-template` lays the messages out with the model's chat
   template. It's sent the request's other fields too, since some of them
   change the template, such as `chat_template_kwargs`.
2. `POST /tokenize` splits that into tokens. It's sent `add_special: true`,
   because that's how llama-server splits a chat request's prompt. So the
   count includes any special tokens, such as BOS, that the model's tokenizer
   adds itself.

Checked on b12359, against the `prompt_tokens` llama-server reported for the
same messages:

| Model | Messages | Counted | `prompt_tokens` |
|---|---|---|---|
| SmolLM2-135M | 2 | 24 | 24 |
| SmolLM2-135M | 4 | 55 | 55 |
| LFM3-1.7B | 1 | 11 | 11 |
| LFM3-1.7B | 4 | 44 | 44 |

Counting a 122-message chat of 3,122 tokens took about 13 ms, on the CPU.

If the count fails, as on a llama-server without these endpoints, the whole
history is sent, and llama-server's reply says if it's too long.

**What's left out.** Whole turns, oldest first. A turn is a user message and
the reply after it, with any tools it used, so the roles still take turns: some chat templates, such
as Mistral's and Gemma's, refuse a history where they don't. The system prompt
and the new message are always sent.
- **The fewest turns** that make the prompt fit the budget are left out.
- **The prompt is counted whole each time,** because the template adds tokens
  around every message. With SmolLM2, a system prompt and a new message
  counted 22 tokens, and one turn more added 50.
- **Leaving out more turns never makes the prompt longer,** so the fewest are
  found by halving: 1 count when it all fits, and 1 + ⌈log₂(turns)⌉ when it
  doesn't. For 60 turns that's 7 counts, about 90 ms at 13 ms each.
- **When the system prompt and the new message don't fit even alone,** every
  earlier turn is left out and they're sent anyway:
  - if they fit the context, the model replies, with less room than the reply
    would have been kept;
  - if they don't, llama-server refuses with 400 `exceed_context_size_error`,
    which is passed on, and nothing is saved.

**Worked example,** measured through the app with SmolLM2-135M launched with
`context_size` 2,048. Every message was a note of about 220 words, with
`max_tokens` 100:
- **The budget** is 2,048 − 100 = 1,948.
- **A turn** took 324 tokens: the note, laid out by the template, and a
  100-token reply. The first was 304, since its reply ended at 81 tokens.
- **The first message's prompt** was 243 tokens. That's the note, plus the
  system prompt SmolLM2's template adds when there's none.

| Turn | Earlier turns sent | Messages left out | `prompt_tokens` |
|---|---|---|---|
| 1 | — | 0 | 243 |
| 2 | 1 | 0 | 243 + 304 = 547 |
| 6 | 5 | 0 | 243 + 304 + 4 × 324 = 1,843 |
| 7 | 5 of 6 | 2 | 243 + 5 × 324 = 1,863 |
| 8 | 5 of 7 | 4 | 1,863 |
| 9 | 5 of 8 | 6 | 1,863 |

How the left-out turns were decided:
- **At turn 7,** all 6 turns would have made 1,843 + 324 = 2,167, which is
  over 1,948. Leaving out the first (304) made 1,863, which fits.
- **From then on,** 6 turns make 243 + 6 × 324 = 2,187, which doesn't fit,
  and 5 do. So each new turn pushes the oldest one out.
- **The conversation still had all 18 messages** after turn 9.

Counting cost about 20 ms a count here, through the app:
- turns 2–6 took 233–248 ms, with one count each;
- turns 7–9 took 306–309 ms, with 4 counts each: the first, then 3 to halve
  over 6 to 8 turns (⌈log₂ 6⌉ = ⌈log₂ 8⌉ = 3).

A message of 2,455 tokens on its own got llama-server's 400 ("request (2455
tokens) exceeds the available context size (2048 tokens)"). Nothing was
saved.

## Tools

The model can use tools while it replies. It asks for one, the app runs it, and
the model goes on with the result. `GET /tools` lists them:

| Tool | What it does |
|---|---|
| `current_time` | The date, weekday and time, in the time zone of the computer the app runs on or in up to 5 others the model names. |
| `generate_image` | Makes 1 to 4 images from prompts the model writes, and ends the reply with them (see [Images the model makes](#images-the-model-makes)). |

`services/chat_tools.py` holds them. A tool is a name, a description, its
arguments as a pydantic model, and an async function that returns text. To add
one, put it in `TOOLS`.

**Which models can.** Those whose chat template has a place for tools, which
llama-server reports and `GET /servers` shows as `loaded.tools`. Other models
chat without them, whatever `tools` says, and are sent the history with earlier
tool calls left out. A request that sets the reply's format
(`response_format`, `json_schema` or `grammar`) gets no tools either, since
llama-server refuses the two together.

**The rounds.** Each time the model asks for tools is a round: they're run one
after the other, and the model is asked again. It gets 5 rounds a reply, and is
then sent no tools, so it has to answer. A tool gets 30 seconds, except the one
that makes images, which gets as long as it takes. Whatever goes
wrong with one, the model is told as its result, and the reply goes on.

**What the client gets.**
- **Not streamed:** the last completion, with every call in `tool_calls` at its
  top level. Its `usage` is the last round's. `GET /conversations/{id}` has each
  round's token counts.
- **Streamed:** one stream, with one end. A chunk with a `tool_call` comes when a
  tool starts, with a null `result`, and again when it's done:

  ```json
  {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": null}],
   "tool_call": {"id": "…", "name": "current_time", "arguments": "{\"timezones\":[\"Asia/Tokyo\"]}", "result": null, "failed": false}}
  ```

  llama-server's own chunks about the calls are left out, because a client of
  OpenAI's API would take them for calls it has to run. Text from before a tool
  and after it comes with nothing in between, so start a new paragraph at a
  `tool_call`.

**What's saved.** Each round is a message, with what the model said and its
`tool_calls` with their results, and the answer is the next message. All of it
is one turn, saved together at the end. If a streamed reply ends early:

| It ended | What's saved |
|---|---|
| While a tool ran | The rounds before it, and what the model said in this one |
| After a tool, before any answer | The rounds, and an empty reply that's `stopped` or `interrupted` |

An error after the tools have run comes as an event with an `error`, as
llama-server's own do, and the stream ends without `[DONE]`.

**What they cost.** The tools are described to the model in every prompt. On
llama.cpp b12977, `current_time` added 127 tokens for LFM3-1.7B and 330 for
Qwen3.5-9B, most of which is the template's own instructions for tools.
`generate_image` added 204 and 218 more, when there's an image model.
It counts towards the context when the history is fitted.

**How well models use `current_time`.** There were 4 questions about other places
("What time is it in London and in Dubai?"), 4 about the user's own time ("What
day of the week is it today?") and 4 that don't need it ("Thanks, you're
great!"). Each was asked 5 times, or 3 with thinking: once at temperature 0, the
rest at 0.7. A call is right if it names the places asked about, or none for the
user's own time:

| Model | Thinking | Right, other places | Right, own time | Used when not needed |
|---|---|---|---|---|
| LFM3-1.7B (Q8_0) | on | 12 of 12 | 12 of 12 | 0 of 12 |
| LFM3-1.7B (Q8_0) | off | 20 of 20 | 20 of 20 | 10 of 20 |
| Qwen3.5-9B (UD-IQ2_XXS) | on | 11 of 12 | 10 of 12 | 0 of 12 |
| Qwen3.5-9B (UD-IQ2_XXS) | off | 16 of 20 | 14 of 20 | 0 of 20 |

When Qwen3.5, here squeezed to about 2 bits a weight, doesn't use it, it can make
up a date, or go on until the limit on the reply.

Descriptions and argument types matter, so try a new tool on real models:
- **Not plain text for an argument.** Qwen3.5's template writes it without quotes,
  ending with a tag on a line of its own. When the model misses that, it goes on
  writing inside the argument. A list, a number or a yes or no is written as JSON.
- **Say when to leave an argument out first.** With "IANA name, such as
  Asia/Tokyo. Leave it out for the user's own time zone.", Qwen3.5 without
  thinking asked for Tokyo's time in 9 of its 10 calls about the user's own.

### Images the model makes

With an image model downloaded and a stable-diffusion.cpp build installed, the
chat model can make images itself. "Draw me a red fox in the snow" is then a
message like any other. When several image models are downloaded, the request
names one as `image_model`, and without it the tool isn't offered. A name that
isn't there is an error, as at `/chat/images`.

The model writes the `prompts`, one for each of 1 to 4 images, and can say that
they're `wide` or `tall`:

| Arguments | Size |
|---|---|
| Neither, or both | 1024×1024 |
| `wide` | 1216×832 |
| `tall` | 832×1216 |

Each is about a megapixel, which is what image models are made for, with sides
that are multiples of 16, as they need. Images with the same prompt are made
together. For each different one, the image model is loaded again.

**The images end the reply.** A chat model that's in the way on the GPU is
paused while they're made. Asking it to go on would mean waiting for it to load
again, only for it to say that the image is there. It's loaded for the next
message instead. So:
- **Used along with other tools,** the images have to wait: the model is told to
  use the others first, as it would never get to use their results.
- **If no image can be made,** the model is told why and goes on, loaded again
  if it was paused. If only some can, the reply ends with those, and the call's
  `result` says what went wrong.

**What the client gets.** What the model said, `tool_calls` as for any tool, and
`images`, each with its size, seed and `url`:
- **Not streamed:** `images` is at the completion's top level, and empty when none
  were made.
- **Streamed:** it's in the last chunk, the one with the `finish_reason` `stop`:

  ```json
  {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
   "images": [{"id": "b81c…", "width": 1024, "height": 1024, "seed": 7, "url": "/images/b81c…"}]}
  ```

  They're saved by then, so the `url` works at once.

**What's saved** is the model's message with its tool call, then a reply with the
`images`, the same as `/chat/images` saves. If the client leaves while an image
is being made, it's stopped. If they can't be written, nothing is saved, and the
error is `image_not_saved`.

**How well models use it,** on llama.cpp b12977 at temperature 0, with thinking on
and off. There were 6 messages that ask for a picture ("I need a logo for my
coffee shop, a simple one"), 8 that don't ("Write a prompt I can paste into an
image generator, about a dragon."), and 3 that ask for another after one was made
("Make it night time instead"):

| Model | Used when asked | Used when not | Used for another, after the tool's | After `/chat/images` |
|---|---|---|---|---|
| LFM3-1.7B (Q8_0) | 12 of 12 | 0 of 16 | 6 of 6 | 6 of 6 |
| Qwen3.5-9B (UD-IQ2_XXS) | 12 of 12 | 0 of 16 | 6 of 6 | 5 of 6 |

In the one that was missed, Qwen3.5 said it had made an image without making one.
Neither copied the note about earlier images instead of using the tool.

**Why the prompts are a list,** even for one image. Qwen3.5's template writes an
argument that's plain text without quotes, and llama-server takes everything as
part of it up to a `</parameter>` on a line of its own. The 2-bit Qwen3.5 often
wrote that on the same line, and then went on for good. A list is written as
JSON, where a prompt ends with its quote. The two on the same 3 requests, without
thinking, cut off at 500 tokens:

| Model | The prompt as text | As a list |
|---|---|---|
| Qwen3.5-9B (UD-IQ2_XXS) | 9 of 20 never ended | 0 of 20 |
| LFM3-1.7B (Q8_0) | 0 of 36 | 0 of 36 |

`wide` and `tall` are yes or no for the same reason. With a word for the shape
instead, Qwen3.5 never ended 3 of 52 calls, and got the shape right in 35. With
these it ended them all, and got 43 right. LFM3 got all 115 right both ways.

## Images

`POST /chat/images` makes images in a conversation, for a button or a command
in a chat app. Like `/chat`, it starts a conversation without
`conversation_id`, and goes on with one with it:

```http
POST /chat/images
{"conversation_id": "3f2a9c…", "prompt": "A red fox in the snow", "size": "1024x1024"}
```

```json
{
  "conversation_id": "3f2a9c…",
  "message": {
    "id": 12,
    "role": "assistant",
    "content": "[Generated an image: \"A red fox in the snow\"]",
    "images": [{"id": "b81c…", "width": 1024, "height": 1024, "seed": 7, "url": "/images/b81c…"}],
    "model": "leejet/Z-Image-Turbo-GGUF:Q4_K",
    "…": "…"
  }
}
```

It takes `system` for a new conversation, and `prompt`, `model`, `n`, `size`,
`negative_prompt`, `steps`, `cfg_scale` and `seed` as `/v1/images/generations`
does. The images are made the same way, so a chat model that's in the way on
the GPU is paused, and the next message loads it again. `/v1` keeps nothing.

**What's saved** is a turn: the prompt as the user's message, and a reply with
the `images`. The reply's `model` is the image model. The conversation's
`model` stays the chat model it had, so the next message still goes there. It's
`null` in a conversation with only images, and the next message then goes to
the only chat model running, or to the one it names.

**What the chat model is told.** Most chat models can't see pictures, so the
history it's sent has the note in `content` instead. It can write a caption
from the prompt, but doesn't know how the picture came out. The note cuts the
prompt to 80 characters, as a title is, since the message before it has it in
full. A chat app shows the `images` rather than the note.

Tried on llama.cpp b12977 with LFM3-1.7B (Q8_0) and Qwen3.5-9B (UD-IQ2_XXS),
at temperature 0, asking 4 different things after an image. Both wrote a fitting
caption, and neither copied the note into a later reply. Asked "What did you
just make for me?", Qwen3.5 said an image, while LFM3 said it had only written
a description.

**Getting a picture.** `GET /images/{id}` gives the PNG for as long as the
conversation is there. With `LOCALAI_API_KEY` set it needs the key, which a
plain `<img src>` can't send: a web page has to fetch the picture with the
header and show what it gets.

**When it fails,** nothing is saved. The errors are those of
`/v1/images/generations`, and:

| Status, `code` | When |
|---|---|
| 404 `conversation_not_found` | There's no conversation with that id. Nothing is made. |
| 409 `conversation_busy` | A reply or images are still being made for the conversation. It takes one message at a time, images too. |
| 500 `image_not_saved` | The images were made but couldn't be written, as when the disk is full. |

A client that leaves stops the images.

## What's kept

Each conversation has:
- **an id:** 32 hex digits (a random UUID);
- **a title:** its first message, with runs of whitespace made one space, cut to at most 80 characters;
- **the chat model that replied last;**
- **when it began and when it was last replied to.**

How a title is cut, when the message is longer than 80 characters:
- it's cut at 79 characters, leaving room for the "…" that ends it;
- if that's inside a word, it goes back to the space before the word, unless that would drop more than half the title (40 characters), as with a long link, which is then cut where it is.

Each message has:
- **its role:** `system`, `user` or `assistant`;
- **its text,** and a thinking model's **`reasoning`**;
- **its `tool_calls`,** each with its `name`, `arguments`, `result` and whether it `failed` (see [Tools](#tools));
- **its `images`,** each with its size, seed and `url`. The files are in `images` in the data folder (see [database.md](database.md));
- **when it was sent:** a user's message when the app got it, a reply when it was saved;
- and on replies, as llama-server reported them:
  - **`model`:** the model that wrote it;
  - **`finish_reason`:** `stop` when the model ended the reply, `tool_calls` when it stopped to use tools, `length` when it hit `max_tokens` or the end of the context. A streamed reply cut short is `stopped` or `interrupted` (see above);
  - **`prompt_tokens`:** the whole prompt the model read: the system prompt, the history and the new message, laid out by the model's chat template;
  - **`completion_tokens`:** the reply's length in tokens.

A turn saves both messages in one transaction, so a conversation never has a
question without its reply. Times are UTC, in ISO 8601 with microseconds.

## Listing and deleting

| Request | What it does |
|---|---|
| `GET /conversations?limit=50&offset=0` | Newest first, by when each was last replied to, without the messages. `limit` is 1–500, 50 by default. `message_count` includes the system prompt. |
| `GET /conversations/{id}` | The conversation with every message, in order. |
| `DELETE /conversations/{id}` | Deletes it with its messages and images, and gives the space back to the disk. 204, or 409 while a reply to it is being written. |

`/chat`, `/tools`, `/conversations` and `/images` need `LOCALAI_API_KEY` when it's set, as `/v1`
does, since they hold what was said.
