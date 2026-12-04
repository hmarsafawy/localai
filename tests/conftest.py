from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from services.database import database


@pytest.fixture(autouse=True)
def database_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test that starts the app, or uses the database, gets a new one
    rather than the real `localai.db`."""
    monkeypatch.setattr(database, "_path", tmp_path / "localai.db")
    yield
    database.close()
