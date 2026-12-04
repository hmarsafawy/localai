"""The database's schema, built up one step at a time.

Each entry is a SQL script that `services/database.py` runs once, in order,
inside a transaction of its own. A database counts the steps it has run in
`PRAGMA user_version`, so a step that has shipped must never be edited or moved:
databases that already ran it wouldn't run it again. Add a new step instead.

A step mustn't begin or end a transaction itself: it already runs in one.
"""

MIGRATIONS: tuple[str, ...] = ()
