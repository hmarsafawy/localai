"""The database's schema, built up one step at a time.

Each entry is a SQL script that `services/database.py` runs once, in order,
inside a transaction of its own. A database counts the steps it has run in
`PRAGMA user_version`, so a step that has shipped must never be edited or moved:
databases that already ran it wouldn't run it again. Add a new step instead.

A step mustn't begin or end a transaction itself: it already runs in one.
"""

# 1: conversations and their messages (services/conversations.py).
# - Ids are uuid4 hex, and times are ISO 8601 in UTC with microseconds, so they
#   sort as text.
# - A conversation's system prompt is its first message, with the role `system`.
# - `model` on a conversation is the last one that replied, which the next
#   message goes to unless it names another. On a message, it's the one that
#   wrote it.
# - `content` is the last column: SQLite reads a large value only when a query
#   asks for its column, so listing never touches the text.
CONVERSATIONS = """
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    model TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX conversations_by_updated ON conversations (updated_at);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant')),
    model TEXT,
    finish_reason TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    created_at TEXT NOT NULL,
    reasoning TEXT,
    content TEXT NOT NULL
);
CREATE INDEX messages_by_conversation ON messages (conversation_id, id);
"""

# 2: the pictures made in conversations. Each belongs to the reply it's in, and
# its file is named after its id (services/saved_images.py). `position` is its
# place among the pictures of that reply, from 0.
IMAGES = """
CREATE TABLE images (
    id TEXT PRIMARY KEY,
    message_id INTEGER NOT NULL REFERENCES messages (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    seed INTEGER NOT NULL
);
CREATE UNIQUE INDEX images_by_message ON images (message_id, position);
"""

# 3: the tools a chat model used (services/chat_tools.py). Each belongs to the
# reply that asked for it, together with its result, so that neither is ever
# without the other. `position` is its place among that reply's calls, from 0.
TOOL_CALLS = """
CREATE TABLE tool_calls (
    message_id INTEGER NOT NULL REFERENCES messages (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    call_id TEXT NOT NULL,
    name TEXT NOT NULL,
    failed INTEGER NOT NULL,
    arguments TEXT NOT NULL,
    result TEXT NOT NULL,
    PRIMARY KEY (message_id, position)
);
"""

MIGRATIONS: tuple[str, ...] = (CONVERSATIONS, IMAGES, TOOL_CALLS)
