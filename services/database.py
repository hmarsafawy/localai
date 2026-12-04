"""The app's SQLite database: one file, `localai.db`, in the data folder.

Why SQLite, the settings below and where its limits are, with the measurements,
are in docs/database.md.

- It's opened when the app starts, so a database the app can't use stops it
  there, and on first use by anything that runs without the app's startup.
- Opening it brings its schema up to date (`services/migrations.py`).
- It isn't opened on a network drive, where SQLite's locking can't be trusted
  (`services/network_drives.py`).
- There's one connection. Every use goes through `transaction()`, which holds a
  lock for its duration, so threads take turns. Each turn is a fraction of a
  millisecond, and replies come from the GPU far more slowly than that.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from services import settings
from services.migrations import MIGRATIONS
from services.network_drives import network_drive

# How long to wait for the file when another program, such as a backup tool,
# has it locked, before giving up with "database is locked".
BUSY_TIMEOUT_SECONDS = 5.0


class DatabaseError(Exception):
    """The database file can't be used by this app."""


class DatabaseVersionError(DatabaseError):
    """The database was made by a newer version of the app."""


class NetworkDriveError(DatabaseError):
    """The database would be on a network drive."""


class Database:
    def __init__(self, path: Path | None = None, migrations: Sequence[str] = MIGRATIONS) -> None:
        self._path = path
        self._migrations = tuple(migrations)
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path or settings.database_path()

    @property
    def is_open(self) -> bool:
        return self._connection is not None

    def open(self) -> None:
        """Opens the database, creating it if it isn't there, and runs the
        migrations it hasn't had. Opening it again does nothing."""
        with self._lock:
            self._open()

    def _open(self) -> sqlite3.Connection:
        if self._connection is not None:
            return self._connection
        path = self.path
        self._refuse_network_drive(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: no transactions behind the code's back. Each one
        # is begun and ended by `transaction()`.
        connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None, check_same_thread=False)
        try:
            try:
                self._configure(connection)
            except sqlite3.DatabaseError as error:
                # Such as a file that isn't a database, or one another program
                # has kept locked for longer than BUSY_TIMEOUT_SECONDS.
                raise DatabaseError(f"{path} can't be used as LocalAI's database: {error}") from error
            self._migrate(connection)
        except BaseException:
            connection.close()
            raise
        self._connection = connection
        return connection

    @staticmethod
    def _refuse_network_drive(path: Path) -> None:
        """Before anything is made there. Another computer, or Windows and WSL
        on one, can write to the file while the app holds SQLite's lock on it,
        and what one of them wrote is lost without an error (docs/database.md)."""
        where = network_drive(path)
        if where is None:
            return
        raise NetworkDriveError(
            f"{path} is on {where}, where SQLite can't lock a file reliably, so conversations could "
            f"be lost. Set LOCALAI_DATA_DIR to a folder on a local disk. The models can stay where "
            f"they are: set LOCALAI_MODELS_DIR to {settings.models_dir()}."
        )

    @staticmethod
    def _configure(connection: sqlite3.Connection) -> None:
        # Before any table exists, or it can't be turned on without rewriting the
        # whole file. Deleting data then frees pages that `PRAGMA incremental_vacuum`
        # gives back to the disk; without it the file never shrinks.
        connection.execute("PRAGMA auto_vacuum = INCREMENTAL")
        # Writes go to a log beside the file, so a reader, such as a backup, sees
        # the last commit instead of waiting for a write. Stored in the file, so
        # it stays set.
        connection.execute("PRAGMA journal_mode = WAL")
        # In WAL mode, flush to disk at checkpoints rather than at every commit:
        # 0.03 ms per commit instead of 0.29 ms (docs/database.md). A crash of
        # the app loses nothing; a power cut can lose the last commits before it.
        connection.execute("PRAGMA synchronous = NORMAL")
        # Off by default in SQLite. On, deleting a row deletes the rows that
        # belong to it, and nothing can point at a row that isn't there.
        connection.execute("PRAGMA foreign_keys = ON")

    def _migrate(self, connection: sqlite3.Connection) -> None:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        known = len(self._migrations)
        if version > known:
            raise DatabaseVersionError(
                f"{self.path} was made by a newer version of LocalAI: it's at database version {version}, "
                f"and this version knows up to {known}. Update LocalAI, or set LOCALAI_DATA_DIR to another folder."
            )
        for number, script in enumerate(self._migrations[version:], start=version + 1):
            try:
                # One transaction for the step and its new version, so a step that
                # fails leaves the database as it was before it.
                connection.executescript(f"BEGIN IMMEDIATE;\n{script}\n;PRAGMA user_version = {number};\nCOMMIT;")
            except BaseException as error:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                if isinstance(error, sqlite3.Error):
                    raise DatabaseError(
                        f"Updating {self.path} to database version {number} failed, so it was left at "
                        f"{number - 1}: {error}"
                    ) from error
                raise

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """The connection, inside a transaction that's committed if the block
        finishes and rolled back if it raises. Transactions don't nest.

        BEGIN IMMEDIATE takes SQLite's write lock at the start, so a transaction
        that reads and then writes can't fail halfway because another wrote first."""
        with self._lock:
            connection = self._open()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                # A COMMIT that failed can leave the transaction open, or not.
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def reclaim_space(self) -> None:
        """Gives the pages that deleting freed back to the disk, so the file shrinks."""
        with self.transaction() as connection:
            # It frees pages as its result is read, so it has to be read to the end.
            connection.execute("PRAGMA incremental_vacuum").fetchall()

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None


database = Database()
