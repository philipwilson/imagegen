"""Saves the images of a response as files."""

import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from PIL import Image

from ._images import UNREADABLE_IMAGE, in_png_mode, open_image, upright
from .answer import ReturnedImage
from .formats import (
    FALLBACK_FORMAT,
    OUTPUT_FORMATS,
    Format,
    format_holding,
    format_named,
    media_type,
)
from .naming import SIDECAR_SUFFIX, SVG_SUFFIX
from .record_files import png_text, sidecar_bytes
from .records import RecordedFile, RecordedImage, with_image
from .reservation import Reservation
from .result import SavedImage, UnsavedImage

__all__ = ["OutputFiles", "WriteError", "longest_expected_end"]

log = logging.getLogger(__name__)

_SVG_MIME_TYPE = "image/svg+xml"
_SVG_NAMESPACE = "http://www.w3.org/2000/svg"
# How much data to give the XML parser at a time while looking for the root element.
_XML_CHUNK_BYTES = 64 * 1024
# The longest suffix of any file, for which a name must leave room.
_LONGEST_SUFFIX = max(
    (SVG_SUFFIX, SIDECAR_SUFFIX, *(f".{format_named(name).extension}" for name in OUTPUT_FORMATS)),
    key=len,
)


class _Kind(Enum):
    """What an image part holds, judged by its data as well as its MIME type."""

    SVG = "svg"  # declared as SVG, and its root element is svg
    NOT_SVG = "not svg"  # declared as SVG, but not an image of any kind
    RASTER = "raster"  # anything else, not necessarily readable


def _kind(returned: ReturnedImage) -> _Kind:
    """Classify a part. The API's MIME type is not trusted on its own."""
    if media_type(returned.mime_type) != _SVG_MIME_TYPE or format_holding(returned.data):
        return _Kind.RASTER
    if _root_is_svg(returned.data):
        return _Kind.SVG
    # It may still be a raster that Pillow can read, such as a TIFF.
    try:
        open_image(returned.data).close()
    except UNREADABLE_IMAGE:
        return _Kind.NOT_SVG
    return _Kind.RASTER


def _root_is_svg(data: bytes) -> bool:
    """Return whether data is an XML document with an svg root element.

    Parsing stops at the root element, so errors after it do not matter. External
    entities are never fetched, because the parser has no handler for them.
    """
    reader: Any = ElementTree.XMLPullParser(events=("start",))
    try:
        for start in range(0, len(data), _XML_CHUNK_BYTES):
            reader.feed(data[start : start + _XML_CHUNK_BYTES])
            for _, root in reader.read_events():
                return bool(root.tag in ("svg", f"{{{_SVG_NAMESPACE}}}svg"))
    except (ElementTree.ParseError, LookupError, ValueError):
        # Not XML, or in an encoding that is unknown (LookupError) or multi-byte and
        # unsupported (ValueError). All seen with Python 3.13, December 2026.
        pass
    return False


@dataclass(frozen=True)
class _Group:
    """One returned image: its position, its data and, for an SVG, its preview."""

    position: int
    main: ReturnedImage
    is_svg: bool = False
    preview: ReturnedImage | None = None


def _grouped(returned: Iterable[ReturnedImage]) -> tuple[_Group, ...]:
    """Group the parts of a response into images, with positions from 1.

    A raster that directly follows an SVG in the same candidate is its preview,
    even if it is unreadable. The API has only been seen to use that order
    (December 2026). Any other raster is an image of its own.
    """
    images: list[_Group] = []
    for part in returned:
        kind = _kind(part)
        last = images[-1] if images else None
        if (
            kind is _Kind.RASTER
            and last is not None
            and last.is_svg
            and last.preview is None
            and last.main.candidate == part.candidate
        ):
            images[-1] = replace(last, preview=part)
        else:
            images.append(_Group(len(images) + 1, part, is_svg=kind is _Kind.SVG))
    return tuple(images)


class WriteError(Exception):
    """A file could not be written. The message says which, and reason says why."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"Cannot write {path}: {reason}")
        self.reason = reason


class _NotAnImageError(Exception):
    """Returned data cannot be saved as an image. The message says why."""


@dataclass(frozen=True)
class _File:
    """A returned image, ready to be written."""

    suffix: str
    data: bytes
    converted: bool = False  # whether it was re-encoded locally


def _file_for(data: bytes, output_format: str | None, text: Mapping[str, str]) -> _File:
    """Prepare a returned raster image for saving.

    The bytes are kept unchanged if they are in a known format, and output_format
    either is None or is that format and stores no text. Otherwise the image is
    converted to output_format, or to the fallback format if that is None. A
    fallback never stores text, because the user did not ask for a file that contains
    the prompt.

    An image that cannot be converted is saved unchanged, with a warning. Raises
    _NotAnImageError if the data is neither in a known format nor readable as an
    image.
    """
    returned = format_holding(data)
    target_format = None if output_format is None else format_named(output_format)
    if returned is not None and (
        target_format is None or (target_format is returned and not target_format.stores_text)
    ):
        return _File(f".{returned.extension}", data)
    stored = text if target_format is not None and target_format.stores_text else {}
    try:
        with _decoded(data) as (image, read_as):
            try:
                return _File(
                    *_encoded(image, target_format or FALLBACK_FORMAT, stored), converted=True
                )
            except UNREADABLE_IMAGE as e:
                # It is a readable image, so save it even though it cannot be converted.
                log.warning(
                    "A returned image could not be converted (%s); saving it as it came.", e
                )
                return _File(f".{returned.extension if returned else read_as}", data)
    except _NotAnImageError as e:
        if returned is None:
            raise
        log.warning("A returned image could not be converted (%s); saving it as it came.", e)
        return _File(f".{returned.extension}", data)


@contextmanager
def _decoded(data: bytes) -> Iterator[tuple[Image.Image, str]]:
    """Decode data, and yield the image and Pillow's name for its format.

    The image is upright, and in a mode that every encoder accepts. Raises
    _NotAnImageError if Pillow cannot read the data.
    """
    try:
        stored = open_image(data)
    except UNREADABLE_IMAGE as e:
        raise _NotAnImageError("it is not an image that can be read") from e
    with stored:
        try:
            stored.load()
            # A converted copy has no EXIF data, so rotate the pixels instead.
            image = in_png_mode(upright(stored))
        except UNREADABLE_IMAGE as e:
            raise _NotAnImageError(f"it could not be read as an image ({e})") from e
        yield image, (stored.format or "bin").lower()


def _encoded(image: Image.Image, target: Format, text: Mapping[str, str]) -> tuple[str, bytes]:
    """Encode image as target, and return its suffix and bytes.

    Uses the fallback format if the image is too large for target. Raises
    Pillow's errors if the image cannot be encoded.
    """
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
    return f".{target.extension}", target.encode(image, text)


def longest_expected_end(images: int) -> str:
    """Return the longest end that a job of this many images adds to its name: '_12.json'."""
    return f"_{images}{_LONGEST_SUFFIX}"


class OutputFiles:
    """Writes the files of one job, named <name>_<number>.<extension>.

    The paths it reports start with the output directory as it was given.

    Args:
        reservation: The claim on the name and directory, which must be held until the
            last file is written.
        output_format: One of OUTPUT_FORMATS to convert images to, or None to save
            them as returned.
        record: The record of the request, for formats that can store it.
        sidecar: Whether to write the record beside each image too, as
            <name>_<number>.json, with details of that image. An SVG and its preview
            share one. Raises UnicodeEncodeError if the record cannot be written.

    Attributes:
        written: Every image file written so far.
        failure: The first error that kept a file from being written, if any.
    """

    def __init__(
        self,
        reservation: Reservation,
        output_format: str | None,
        record: Mapping[str, object],
        *,
        sidecar: bool = False,
    ) -> None:
        self.written: list[Path] = []
        self.failure: WriteError | None = None
        self._reservation = reservation
        self._format = output_format
        self._record = record
        self._text = png_text(record)
        self._sidecar = sidecar
        if sidecar:
            # Check that the record can be written before anything is paid for. A sidecar
            # contains its image's file name, so include the job's name.
            sample = RecordedImage(RecordedFile.of(reservation.name, b""))
            sidecar_bytes(with_image(record, sample))
        self._count = 0

    def save(
        self, returned: Sequence[ReturnedImage], upscaled: Sequence[Path] = ()
    ) -> tuple[tuple[SavedImage, ...], tuple[UnsavedImage, ...]]:
        """Save the images of a response. Returns those that were saved, and the others.

        upscaled are the inputs that they were enlarged from. Each image and its sidecar
        name their input, if it is known which is of which.

        An image that is invalid is logged and left out. If a file cannot be written, the
        others still are, and failure is set.
        """
        groups = _grouped(returned)
        sources = _sources(groups, upscaled)
        saved, unsaved = [], []
        for group in groups:
            try:
                image = self._save(group, len(groups), has_source=bool(sources))
            except _NotAnImageError as e:
                log.warning("Skipped returned image %d: %s.", group.position, e)
                unsaved.append(UnsavedImage(group.position, str(e), sources.get(group.position)))
            except WriteError as e:
                unsaved.append(
                    UnsavedImage(group.position, _unwritten(e), sources.get(group.position))
                )
            else:
                saved.append(replace(image, source=sources.get(group.position)))
        return tuple(saved), tuple(unsaved)

    def _save(self, group: _Group, returned: int, *, has_source: bool) -> SavedImage:
        """Save one image of a response that held this many, with its sidecar and preview.

        Raises _NotAnImageError or WriteError if the image itself cannot be saved.
        """
        file = self._file_of(group.main, is_svg=group.is_svg)
        # Prepare the preview before writing anything, because the sidecar describes it.
        preview, no_preview_reason = None, None
        if group.preview is not None:
            try:
                preview = self._file_of(group.preview, is_svg=False)
            except _NotAnImageError as e:
                no_preview_reason = str(e)
                log.warning("Skipped the preview of an SVG: %s.", e)
        self._count += 1
        path = self._write(file.suffix, file.data)
        self.written.append(path)
        sidecar, preview_path = None, None
        if self._sidecar:
            described = RecordedImage(
                RecordedFile.of(path.name, file.data),
                None
                if preview is None
                else RecordedFile.of(self._file_name(preview.suffix), preview.data),
                group.position,
                returned,
                group.position if has_source else None,
                file.converted,
            )
            with suppress(WriteError):  # which is kept in failure
                sidecar = self._write(
                    SIDECAR_SUFFIX, sidecar_bytes(with_image(self._record, described))
                )
        if preview is not None:
            try:
                preview_path = self._write(preview.suffix, preview.data)
                self.written.append(preview_path)
            except WriteError as e:
                no_preview_reason = _unwritten(e)
        return SavedImage(
            path,
            preview_path,
            sidecar,
            group.position,
            converted=file.converted,
            no_preview_reason=no_preview_reason,
        )

    def _file_of(self, returned: ReturnedImage, *, is_svg: bool) -> _File:
        if not returned.data:
            raise _NotAnImageError("it came empty")
        if is_svg:
            return _File(SVG_SUFFIX, returned.data)
        return _file_for(returned.data, self._format, self._text)

    def _file_name(self, suffix: str) -> str:
        """Return the current image's file name with this suffix."""
        return f"{self._reservation.name}_{self._count}{suffix}"

    def _write(self, suffix: str, data: bytes) -> Path:
        """Write the current image's file with this suffix, and return its path.

        Never overwrites an existing file, and removes a file that was not written in
        full. Raises WriteError, and keeps the first in failure.
        """
        file_name = self._file_name(suffix)
        shown = self._reservation.display_directory / file_name
        try:
            _write_new(self._reservation.directory / file_name, data)
        except OSError as e:
            error = WriteError(shown, e.strerror or str(e))
            self.failure = self.failure or error
            raise error from e
        return shown


def _sources(groups: Sequence[_Group], upscaled: Sequence[Path]) -> dict[int, Path]:
    """Return the input that each image was enlarged from, by the image's position.

    The API returns one image for each input, in order (seen December 2026). Nothing is
    returned if there are more or fewer images than inputs, or if the images come from
    more than one candidate, because it is then not known which is of which.
    """
    if len(groups) != len(upscaled) or len({group.main.candidate for group in groups}) != 1:
        return {}
    return dict(enumerate(upscaled, start=1))


def _write_new(path: Path, data: bytes) -> None:
    """Write data to a file that does not exist yet, or leave no file behind."""
    new_file = path.open("xb")  # not in the try below, which would remove an existing file
    try:
        # Closing the file can fail too, because it writes the last of the data.
        with new_file:
            new_file.write(data)
    except BaseException:  # including interrupts; raised again
        # Report the original failure, even if the file cannot be removed.
        with suppress(OSError):
            path.unlink(missing_ok=True)
        raise


def _unwritten(error: WriteError) -> str:
    """Return the reason why an image is unsaved, for a file that could not be written."""
    return f"it could not be written ({error.reason})"
