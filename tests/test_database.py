from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from services import database as database_module, settings
from services.conversations import ConversationStore, now
from services.database import Database, DatabaseError, DatabaseVersionError, NetworkDriveError
from services.inference_proxy import InferenceProxy
from services.migrations import MIGRATIONS

FIRST = "CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT NOT NULL);"
SECOND = "CREATE TABLE tags (note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE, tag TEXT NOT NULL);"


def pragma(db: Database, name: str) -> object:
    with db.transaction() as connection:
        return connection.execute(f"PRAGMA {name}").fetchone()[0]


def tables(db: Database) -> list[str]:
    with db.transaction() as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall()
    return [row[0] for row in rows]


def test_a_new_database_is_set_up_for_the_app(tmp_path: Path) -> None:
    path = tmp_path / "not" / "there" / "yet.db"
    db = Database(path, [FIRST])
    db.open()
    assert path.is_file()
    assert pragma(db, "journal_mode") == "wal"
    assert pragma(db, "synchronous") == 1  # NORMAL
    assert pragma(db, "foreign_keys") == 1
    # Set before the first table, which is the only time it can be.
    assert pragma(db, "auto_vacuum") == 2  # INCREMENTAL
    assert pragma(db, "user_version") == 1
    assert tables(db) == ["notes"]
    db.close()


def test_deleting_gives_the_space_back(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db", [FIRST])
    with db.transaction() as connection:
        connection.executemany("INSERT INTO notes (text) VALUES (?)", [("x" * 100_000,)] * 50)
    full = pragma(db, "page_count")
    with db.transaction() as connection:
        connection.execute("DELETE FROM notes")
    # 50 rows of 100 KB in 4 KiB pages: about 1,220 pages, now free but still in the file.
    assert pragma(db, "freelist_count") > 1000
    assert pragma(db, "page_count") == full
    db.reclaim_space()
    assert pragma(db, "freelist_count") == 0
    assert pragma(db, "page_count") < full - 1000
    db.close()


def test_each_migration_runs_once_in_order(tmp_path: Path) -> None:
    path = tmp_path / "app.db"
    db = Database(path, [FIRST])
    db.open()
    db.close()
    # FIRST would fail if it ran again, since its table is there.
    db = Database(path, [FIRST, SECOND])
    db.open()
    assert pragma(db, "user_version") == 2
    assert tables(db) == ["notes", "tags"]
    db.close()
    Database(path, [FIRST, SECOND]).open()


def test_a_migration_that_fails_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "app.db"
    broken = "CREATE TABLE tags (tag TEXT); INSERT INTO nowhere VALUES (1);"
    with pytest.raises(
        DatabaseError, match="to database version 2 failed, so it was left at 1: no such table: nowhere"
    ):
        Database(path, [FIRST, broken]).open()
    db = Database(path, [FIRST])
    assert pragma(db, "user_version") == 1
    assert tables(db) == ["notes"]
    db.close()
    fixed = Database(path, [FIRST, SECOND])
    assert pragma(fixed, "user_version") == 2
    fixed.close()


def test_a_database_from_a_newer_app_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "app.db"
    db = Database(path, [FIRST, SECOND])
    db.open()
    db.close()
    older = Database(path, [FIRST])
    with pytest.raises(
        DatabaseVersionError,
        match="newer version of LocalAI: it's at database version 2, and this version knows up to 1",
    ):
        older.open()
    assert not older.is_open


def test_a_file_that_isnt_a_database_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "app.db"
    path.write_bytes(b"these are not the pages you are looking for" * 100)
    db = Database(path, [FIRST])
    with pytest.raises(DatabaseError, match="can't be used as LocalAI's database: file is not a database"):
        db.open()
    assert not db.is_open


def test_a_database_on_a_network_drive_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Path] = []

    def on_a_share(path: Path) -> str:
        asked.append(path)
        return "an NFS share"

    monkeypatch.setattr(database_module, "network_drive", on_a_share)
    path = tmp_path / "share" / "app.db"
    db = Database(path, [FIRST])
    with pytest.raises(NetworkDriveError) as refused:
        db.open()
    assert str(refused.value) == (
        f"{path} is on an NFS share, where SQLite can't lock a file reliably, so conversations could be lost. "
        f"Set LOCALAI_DATA_DIR to a folder on a local disk. The models can stay where they are: "
        f"set LOCALAI_MODELS_DIR to {settings.models_dir()}."
    )
    # Asked about the file itself, which could be a link to somewhere else.
    assert asked == [path]
    # Nothing was made there.
    assert not (tmp_path / "share").exists()
    assert not db.is_open


def test_the_app_wont_start_with_its_database_on_a_network_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(database_module.database, "_path", None)
    monkeypatch.setenv("LOCALAI_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(database_module, "network_drive", lambda path: "a network drive")
    monkeypatch.setattr(main, "inference_proxy", InferenceProxy())
    monkeypatch.setattr(main.hardware_service, "preload", lambda: None)
    with pytest.raises(NetworkDriveError, match="localai.db is on a network drive"), TestClient(main.app):
        pass
    assert not (tmp_path / "localai.db").exists()


def test_a_transaction_commits_or_rolls_back(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db", [FIRST, SECOND])
    with db.transaction() as connection:
        connection.execute("INSERT INTO notes (id, text) VALUES (1, 'kept')")
    with pytest.raises(ZeroDivisionError), db.transaction() as connection:
        connection.execute("INSERT INTO notes (id, text) VALUES (2, 'lost')")
        _ = 1 / 0
    # A failed statement rolls back the rest of its transaction too.
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY constraint failed"), db.transaction() as connection:
        connection.execute("INSERT INTO notes (id, text) VALUES (3, 'lost too')")
        connection.execute("INSERT INTO tags (note_id, tag) VALUES (99, 'no such note')")
    with db.transaction() as connection:
        assert connection.execute("SELECT id, text FROM notes").fetchall() == [(1, "kept")]
    db.close()


def test_deleting_a_row_deletes_what_belongs_to_it(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db", [FIRST, SECOND])
    with db.transaction() as connection:
        connection.execute("INSERT INTO notes (id, text) VALUES (1, 'a note')")
        connection.execute("INSERT INTO tags (note_id, tag) VALUES (1, 'a tag')")
    with db.transaction() as connection:
        connection.execute("DELETE FROM notes WHERE id = 1")
        assert connection.execute("SELECT count(*) FROM tags").fetchone()[0] == 0
    db.close()


def test_threads_take_turns(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db", ["CREATE TABLE counter (n INTEGER NOT NULL); INSERT INTO counter VALUES (0);"])

    def add() -> None:
        for _ in range(100):
            with db.transaction() as connection:
                n = connection.execute("SELECT n FROM counter").fetchone()[0]
                connection.execute("UPDATE counter SET n = ?", (n + 1,))

    threads = [threading.Thread(target=add) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with db.transaction() as connection:
        assert connection.execute("SELECT n FROM counter").fetchone()[0] == 800
    db.close()


def test_it_opens_on_first_use_and_only_once(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db", [FIRST])
    assert not db.is_open
    with db.transaction() as connection:
        connection.execute("INSERT INTO notes (text) VALUES ('first use')")
    assert db.is_open
    db.open()
    assert pragma(db, "user_version") == 1
    db.close()
    assert not db.is_open
    db.close()


def test_the_app_opens_its_database_in_the_data_folder_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = database_module.database
    monkeypatch.setattr(database, "_path", None)
    monkeypatch.setenv("LOCALAI_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(main, "inference_proxy", InferenceProxy())
    monkeypatch.setattr(main.hardware_service, "preload", lambda: None)
    with TestClient(main.app):
        assert database.is_open
        assert (tmp_path / "localai.db").is_file()
        assert pragma(database, "user_version") == len(MIGRATIONS)
    assert not database.is_open


@pytest.mark.parametrize("version", range(1, len(MIGRATIONS)))
def test_a_database_from_an_older_app_keeps_its_conversations(tmp_path: Path, version: int) -> None:
    old = Database(tmp_path / "app.db", MIGRATIONS[:version])
    with old.transaction() as connection:
        connection.execute("INSERT INTO conversations VALUES ('a', 'Hi', 'm', ?, ?)", (now(), now()))
        connection.executemany(
            "INSERT INTO messages (conversation_id, role, created_at, content) VALUES ('a', ?, ?, ?)",
            [("user", now(), "I'm Sam"), ("assistant", now(), "Hello Sam")],
        )
    old.close()
    updated = Database(tmp_path / "app.db")
    messages = ConversationStore(updated).get("a").messages
    assert [(message.content, message.images, message.tool_calls) for message in messages] == [
        ("I'm Sam", [], []),
        ("Hello Sam", [], []),
    ]
    updated.close()
