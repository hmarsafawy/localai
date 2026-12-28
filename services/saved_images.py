"""The pictures made in conversations, as files: `<data folder>/images/<id>.png`.

Only the files are here. Which message a picture belongs to is in the database
(services/conversations.py), and docs/database.md says why they're kept apart.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from pathlib import Path

from services import settings

logger = logging.getLogger(__name__)

# Windows won't delete a file while something reads it. The app reads one in
# milliseconds, but a virus scanner can hold a new one for longer.
DELETE_ATTEMPTS = 5
DELETE_RETRY_SECONDS = 0.1


class SavedImages:
    def __init__(self, folder: Path | None = None) -> None:
        self._folder = folder

    @property
    def folder(self) -> Path:
        return self._folder or settings.saved_images_dir()

    def path(self, image_id: str) -> Path:
        return self.folder / f"{image_id}.png"

    def write(self, pngs: dict[str, bytes]) -> None:
        """Writes them all, by id, or none if one can't be written."""
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            for image_id, png in pngs.items():
                self.path(image_id).write_bytes(png)
        except OSError:
            self.delete(pngs)
            raise

    def read(self, image_id: str) -> bytes:
        return self.path(image_id).read_bytes()

    def delete(self, image_ids: Iterable[str]) -> None:
        """Deletes those there are. One that can't be deleted is logged, since
        nothing refers to it any more."""
        for image_id in image_ids:
            path = self.path(image_id)
            for attempt in range(1, DELETE_ATTEMPTS + 1):
                try:
                    path.unlink(missing_ok=True)
                    break
                except OSError as error:
                    if attempt == DELETE_ATTEMPTS:
                        logger.warning("Couldn't delete %s, so it has to be deleted by hand: %s", path, error)
                    else:
                        time.sleep(DELETE_RETRY_SECONDS)


saved_images = SavedImages()
