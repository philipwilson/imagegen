"""Saving what the model returned: which parts are files, and under what names."""

import glob
import io
import logging
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path

from google.genai import types
from PIL import Image

from ._images import UNREADABLE_IMAGE
from .formats import FALLBACK_FORMAT, Format, format_named, format_of, media_type
from .records import SIDECAR_SUFFIX, sidecar_bytes

__all__ = ["SAVED_FILE", "SVG_SUFFIX", "OutputFiles", "timed_name"]

log = logging.getLogger(__name__)

_SVG_MIME_TYPE = "image/svg+xml"
# The log record that announces a saved image has its path as this attribute,
# for a handler that wants the path and not the sentence.
SAVED_FILE = "saved_file"
# What an SVG is saved under, by which a saved file is known to be one.
SVG_SUFFIX = ".svg"


def _returned_images(parts: Iterable[types.Part] | None) -> Iterator[tuple[bytes, str]]:
    """(data, MIME type) of each image among a response's parts, the model's thoughts aside."""
    for part in parts or ():
        if not part.thought and part.inline_data is not None and part.inline_data.data is not None:
            yield part.inline_data.data, part.inline_data.mime_type or ""


def _file_for(
    data: bytes, mime_type: str, output_format: str | None, metadata: Mapping[str, str]
) -> tuple[str, bytes] | None:
    """One returned raster image as it is to be saved: (file suffix, bytes).

    output_format is one of OUTPUT_FORMATS, or None for the image as it came.
    The bytes are kept as they came if no format was asked for, or if the
    one asked for is the one they are in and has nothing to add to them.
    Otherwise they are converted, to the format asked for or, for an image
    in a format not in the table, to the fallback format; a format that
    records the request's options is given metadata to record.

    Nothing the model returned is lost to a conversion: an image that
    cannot be converted is kept as it came, with a warning. Only data that
    is neither in a format in the table nor readable as an image is
    dropped, also with a warning; the result is then None.
    """
    returned = format_of(mime_type)
    asked = None if output_format is None else format_named(output_format)
    if returned is not None and (
        asked is None or (asked is returned and not asked.embeds_metadata)
    ):
        return f".{returned.extension}", data
    try:
        return _converted(data, asked or FALLBACK_FORMAT, metadata)
    except UNREADABLE_IMAGE as e:
        if returned is None:
            log.warning(
                "Skipped a returned part of type '%s' that is not a readable image.", mime_type
            )
            return None
        log.warning("A returned image could not be converted (%s); saving it as it came.", e)
        return f".{returned.extension}", data


def _converted(data: bytes, target: Format, metadata: Mapping[str, str]) -> tuple[str, bytes]:
    """data re-encoded as target, or as the fallback format if target cannot hold it.

    Raises what Pillow does for data it cannot read.
    """
    with Image.open(io.BytesIO(data)) as image:
        if target.max_side is not None and max(image.size) > target.max_side:
            # Never lose a generated image to an encoder limit.
            log.warning(
                "%dx%d exceeds the %d-pixel limit of %s; saving as %s instead.",
                *image.size,
                target.max_side,
                target.name.upper(),
                FALLBACK_FORMAT.name.upper(),
            )
            target = FALLBACK_FORMAT
        return f".{target.extension}", target.encode(image, metadata)


def timed_name(started: datetime | None = None) -> str:
    """What a run's files are named if no name is given: for the time started, or now."""
    return f"gemini_{(started or datetime.now()).strftime('%Y%m%d_%H%M%S')}"


class OutputFiles:
    """The files one run writes: it names them, numbers them and never overwrites one.

    Building one creates directory and makes sure a file can be written into
    it, so that an image is not generated only to have nowhere to go; it
    raises OSError if that fails.

    Files are named <name>_<number>.<extension>. Left out, name is
    timed_name(started). saved holds each path as soon as it is written, so
    it stays accurate if a later response fails.

    output_format is one of OUTPUT_FORMATS to convert every image to, or None
    to save each one as the model returned it; metadata is what a format that
    records the request's options is given to record.

    record, if given, is written beside each image as a sidecar file,
    <name>_<number>.json; an SVG and its preview share one. Sidecars are not
    among saved, which holds the images.
    """

    def __init__(
        self,
        directory: Path,
        output_format: str | None,
        metadata: Mapping[str, str],
        *,
        name: str | None = None,
        record: Mapping[str, object] | None = None,
        started: datetime | None = None,
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory):
            pass
        self._saved: list[Path] = []
        self._directory = directory
        self._format = output_format
        self._metadata = metadata
        self._name = timed_name(started) if name is None else name
        self._record = record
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
                file: tuple[str, bytes] | None = (SVG_SUFFIX, data)
            else:
                file = _file_for(data, mime_type, self._format, self._metadata)
            if file is None:
                continue
            if not is_preview:
                self._count += 1
            self._write(*file, note=" (SVG preview)" if is_preview else "")
            if self._record is not None and not is_preview:
                sidecar = self._create(SIDECAR_SUFFIX, sidecar_bytes(self._record))
                log.info("Recorded: %s", sidecar)
        return tuple(self._saved[saved_before:])

    def _run(self) -> str:
        """What this run's files are named, before their numbers."""
        return self._name if self._attempt == 1 else f"{self._name}-{self._attempt}"

    def _write(self, suffix: str, data: bytes, note: str = "") -> None:
        """Write the current number's image with this suffix, and count it as saved."""
        path = self._create(suffix, data)
        self._saved.append(path)
        log.info("Saved: %s%s", path, note, extra={SAVED_FILE: path})

    def _create(self, suffix: str, data: bytes) -> Path:
        """Write the current number's file with this suffix; returns its path.

        Before its first file, the run settles on a name no earlier run has
        used: if one has the name already, having started in the same second
        or been given the same name, this one's gains a suffix, -2, -3 and so
        on. Every file is then created exclusively, so a run that takes the
        same name at the same moment still cannot overwrite this one's files;
        the loser of that race moves on to the next suffix.

        A file that is not written in full is removed again, whether the
        write failed or was interrupted, so that every file a run leaves
        behind is a whole image.
        """
        if not self._saved:
            while any(self._directory.glob(f"{glob.escape(self._run())}_*")):
                self._attempt += 1
        while True:
            path = self._directory / f"{self._run()}_{self._count}{suffix}"
            try:
                new_file = path.open("xb")
            except FileExistsError:
                self._attempt += 1
                continue
            break
        try:
            with new_file:
                new_file.write(data)
        except BaseException:  # an interrupt too; it is raised again
            path.unlink(missing_ok=True)
            raise
        return path
