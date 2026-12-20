"""Saving what the model returned: which parts are files, and under what names."""

import logging
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path

from google.genai import types

from .formats import file_for, media_type

__all__ = ["OutputFiles"]

log = logging.getLogger(__name__)

_SVG_MIME_TYPE = "image/svg+xml"


def _returned_images(parts: Iterable[types.Part] | None) -> Iterator[tuple[bytes, str]]:
    """(data, MIME type) of each image among a response's parts, the model's thoughts aside."""
    for part in parts or ():
        if not part.thought and part.inline_data is not None and part.inline_data.data is not None:
            yield part.inline_data.data, part.inline_data.mime_type or ""


class OutputFiles:
    """The files one run writes: it names them, numbers them and never overwrites one.

    Building one creates directory and makes sure a file can be written into
    it, so that an image is not generated only to have nowhere to go; it
    raises OSError if that fails.

    Files are named gemini_<run>_<number>.<extension>, where <run> is the
    time the run started: started, or now if that is left out. saved holds
    each path as soon as it is written, so it stays accurate if a later
    response fails.

    output_format is one of OUTPUT_FORMATS to convert every image to, or None
    to save each one as the model returned it; metadata is what a format that
    records the request's options is given to record.
    """

    def __init__(
        self,
        directory: Path,
        output_format: str | None,
        metadata: Mapping[str, str],
        *,
        started: datetime | None = None,
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory):
            pass
        self._saved: list[Path] = []
        self._directory = directory
        self._format = output_format
        self._metadata = metadata
        self._timestamp = (started or datetime.now()).strftime("%Y%m%d_%H%M%S")
        self._attempt = 1
        self._count = 0

    @property
    def saved(self) -> tuple[Path, ...]:
        """Every file written so far, in order."""
        return tuple(self._saved)

    def save_parts(self, parts: Iterable[types.Part] | None) -> tuple[Path, ...]:
        """Save every image in one response's parts; returns the files that made.

        A response asked for as SVG holds the SVG followed by a flattened
        raster preview, and the pair shares one file number.
        """
        saved_before = len(self._saved)
        # A raster that follows an SVG is its preview. That order is the only
        # one the API has been seen to use (December 2026); a raster that came
        # first would be saved as an image of its own.
        previous_was_svg = False
        for data, mime_type in _returned_images(parts):
            is_svg = media_type(mime_type) == _SVG_MIME_TYPE
            is_preview = previous_was_svg and not is_svg
            previous_was_svg = is_svg
            if is_svg:
                file: tuple[str, bytes] | None = ("svg", data)
            else:
                file = file_for(data, mime_type, self._format, self._metadata)
            if file is None:
                continue
            if not is_preview:
                self._count += 1
            self._write(*file, note=" (SVG preview)" if is_preview else "")
        return tuple(self._saved[saved_before:])

    def _run(self) -> str:
        return self._timestamp if self._attempt == 1 else f"{self._timestamp}-{self._attempt}"

    def _write(self, extension: str, data: bytes, note: str = "") -> None:
        """Write the current number's file with this extension, and record it.

        Before its first file, the run settles on a name no earlier run has
        used: if one started in the same second, <run> gains a suffix, -2,
        -3 and so on. Every file is then created exclusively, so a run that
        takes the same name at the same moment still cannot overwrite this
        one's files; the loser of that race moves on to the next suffix.

        A file that cannot be written in full is removed again, so that
        every file a run leaves behind is a whole image.
        """
        if not self._saved:
            while any(self._directory.glob(f"gemini_{self._run()}_*")):
                self._attempt += 1
        while True:
            path = self._directory / f"gemini_{self._run()}_{self._count}.{extension}"
            try:
                new_file = path.open("xb")
            except FileExistsError:
                self._attempt += 1
                continue
            break
        try:
            with new_file:
                new_file.write(data)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        self._saved.append(path)
        log.info("Saved: %s%s", path, note)
