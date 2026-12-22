"""Saves the images of a response as files."""

import io
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from PIL import Image

from ._images import UNREADABLE_IMAGE, in_png_mode, upright
from ._signals import signals_held
from .formats import (
    FALLBACK_FORMAT,
    OUTPUT_FORMATS,
    Format,
    format_holding,
    format_named,
    media_type,
)
from .records import SIDECAR_SUFFIX, SVG_SUFFIX, image_entry, sidecar_bytes, source_at, with_image
from .reservation import Reservation
from .result import SavedImage, UnsavedImage

__all__ = [
    "SVG_SUFFIX",
    "OutputFiles",
    "ResponseImages",
    "ReturnedGroup",
    "ReturnedImage",
    "WriteError",
    "group_images",
    "longest_expected_suffix",
]

log = logging.getLogger(__name__)

_SVG_MIME_TYPE = "image/svg+xml"
_SVG_NAMESPACE = "http://www.w3.org/2000/svg"
# How much data to give the XML parser at a time while looking for the root element.
_XML_CHUNK_BYTES = 64 * 1024
# Why an image is unsaved when the run stopped, rather than the image being invalid.
_STOPPED_BEFORE_SAVED = "the run stopped before it was saved"
_STOPPED_BEFORE_REACHED = "the run stopped before it was reached"
# The longest suffix of any file of a run, for which its name must leave room.
_LONGEST_SUFFIX = max(
    (SVG_SUFFIX, SIDECAR_SUFFIX, *(f".{format_named(name).extension}" for name in OUTPUT_FORMATS)),
    key=len,
)


@dataclass(frozen=True)
class ReturnedImage:
    """An image part of a response, with the MIME type that the API gave it.

    candidate is the index of the candidate that it came from.
    """

    data: bytes
    mime_type: str
    candidate: int = 0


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
        Image.open(io.BytesIO(returned.data)).close()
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
class ReturnedGroup:
    """One returned image: its position, its data and, for an SVG, its preview."""

    position: int
    main: ReturnedImage
    is_svg: bool = False
    preview: ReturnedImage | None = None


def group_images(returned: Iterable[ReturnedImage]) -> tuple[ReturnedGroup, ...]:
    """Group the parts of a response into images, with positions from 1.

    A raster that directly follows an SVG in the same candidate is its preview,
    even if it is unreadable. The API has only been seen to use that order
    (December 2026). Any other raster is an image of its own.
    """
    images: list[ReturnedGroup] = []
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
            images.append(ReturnedGroup(len(images) + 1, part, is_svg=kind is _Kind.SVG))
    return tuple(images)


@dataclass
class ResponseImages:
    """The progress of saving one response's images.

    It holds no image data, so that it can outlive the response.

    Attributes:
        parts: The number of image parts in the response.
        returned: The number of images. An SVG and its preview count as one. None
            until the parts are grouped.
        saved: The images saved so far.
        unsaved: The images that could not be saved so far.
    """

    parts: int = 0
    returned: int | None = None
    saved: list[SavedImage] = field(default_factory=list)
    unsaved: list[UnsavedImage] = field(default_factory=list)

    def all_unsaved(self) -> tuple[UnsavedImage, ...]:
        """Return the unsaved images, including those not reached before the run stopped.

        If the parts are not grouped yet, each counts as an image.
        """
        count = self.parts if self.returned is None else self.returned
        known = {image.position for image in self.saved}
        known.update(image.position for image in self.unsaved)
        unprocessed = [
            UnsavedImage(position, _STOPPED_BEFORE_REACHED)
            for position in range(1, count + 1)
            if position not in known
        ]
        return (*self.unsaved, *unprocessed)


class WriteError(OSError):
    """A file could not be written. It carries the path and the original error's details."""


class _NotAnImageError(Exception):
    """Returned data cannot be saved as an image. The message says why."""


@dataclass(frozen=True)
class _File:
    """A returned image, ready to be written."""

    suffix: str
    data: bytes
    converted: bool = False  # whether it was re-encoded locally


def _file_for(data: bytes, output_format: str | None, metadata: Mapping[str, str]) -> _File:
    """Prepare a returned raster image for saving.

    The bytes are kept unchanged if they are in a known format, and output_format
    either is None or is that format and stores no metadata. Otherwise the image is
    converted to output_format, or to the fallback format if that is None. A
    fallback never stores metadata, because the user did not ask for a file that
    contains the prompt.

    An image that cannot be converted is saved unchanged, with a warning. Raises
    _NotAnImageError if the data is neither in a known format nor readable as an
    image.
    """
    returned = format_holding(data)
    target_format = None if output_format is None else format_named(output_format)
    if returned is not None and (
        target_format is None or (target_format is returned and not target_format.embeds_metadata)
    ):
        return _File(f".{returned.extension}", data)
    recorded = metadata if target_format is not None and target_format.embeds_metadata else {}
    try:
        with _decoded(data) as (image, read_as):
            try:
                return _File(
                    *_encoded(image, target_format or FALLBACK_FORMAT, recorded), converted=True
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
        stored = Image.open(io.BytesIO(data))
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


def _encoded(image: Image.Image, target: Format, metadata: Mapping[str, str]) -> tuple[str, bytes]:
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
    return f".{target.extension}", target.encode(image, metadata)


def longest_expected_suffix(expected: int) -> str:
    """Return the longest suffix that a run saving expected images adds to its name."""
    return f"_{expected}{_LONGEST_SUFFIX}"


class OutputFiles:
    """Writes the files of one run, named <name>_<number>.<extension>.

    The paths it reports start with the output directory as it was given.

    Args:
        reservation: The claim on the name and directory. Nothing can be written
            once it is released.
        output_format: One of OUTPUT_FORMATS to convert images to, or None to save
            them as returned.
        metadata: The request's options, for formats that can store them.
        record: If given, it is written beside each image as a sidecar,
            <name>_<number>.json, with details of that image. An SVG and its
            preview share one.
        on_saved: Called with the absolute path of each image file, including
            previews, once the file and its sidecar are written. Its exceptions are
            not caught.
    """

    def __init__(
        self,
        reservation: Reservation,
        output_format: str | None,
        metadata: Mapping[str, str],
        *,
        record: Mapping[str, object] | None = None,
        on_saved: Callable[[Path], None] | None = None,
    ) -> None:
        self._reservation = reservation
        self._format = output_format
        self._metadata = metadata
        self._record = record
        if record is not None:
            # Check that the record can be stored as JSON before anything is paid for.
            # A sidecar contains its image's file name, so include the run's name.
            sample = image_entry(name=reservation.name, data=b"", position=1, returned=1)
            sidecar_bytes(with_image(record, sample))
        self._on_saved = on_saved
        self._count = 0

    def save_groups(
        self,
        images: tuple[ReturnedGroup, ...],
        progress: ResponseImages,
        *,
        images_match_inputs: bool = False,
    ) -> None:
        """Save the images of a response, and record the outcome of each in progress.

        An image that is invalid or cannot be written is recorded as unsaved. If this
        raises, the images after the failed one are not recorded (see
        ResponseImages.all_unsaved).

        images_match_inputs says that each image was enlarged from the input at the
        same position, which its sidecar then names.

        Raises WriteError if a file cannot be written.
        """
        for image in images:
            try:
                self._save(image, progress, len(images), has_source=images_match_inputs)
            except BaseException as e:  # including interrupts; raised again
                # Record the image as unsaved, unless it was recorded before the failure.
                just_recorded = [known.position for known in progress.saved[-1:]]
                just_recorded += [known.position for known in progress.unsaved[-1:]]
                if image.position not in just_recorded:
                    reason = _unwritten(e) if isinstance(e, WriteError) else _STOPPED_BEFORE_SAVED
                    progress.unsaved.append(UnsavedImage(image.position, reason))
                raise

    def _save(
        self, image: ReturnedGroup, progress: ResponseImages, returned: int, *, has_source: bool
    ) -> None:
        """Save one image and its preview.

        Logs a warning if either is invalid. An invalid image is recorded as unsaved. If
        the preview is not saved, the image is recorded with the reason.
        """
        try:
            file = self._file_of(image.main, is_svg=image.is_svg)
        except _NotAnImageError as e:
            # Record it before logging, which an interrupt could cut short.
            progress.unsaved.append(UnsavedImage(image.position, str(e)))
            log.warning("Skipped returned image %d: %s.", image.position, e)
            return
        # Prepare the preview before writing anything, because the sidecar describes it.
        preview, no_preview = None, None
        if image.preview is not None:
            no_preview = _STOPPED_BEFORE_SAVED  # until it is saved
            try:
                preview = self._file_of(image.preview, is_svg=False)
            except _NotAnImageError as e:
                no_preview = str(e)
        self._count += 1
        # Each file is written and recorded with signals held, so that what a run reports
        # is what it saved.
        with signals_held():
            path = self._create(file.suffix, file.data)
            progress.saved.append(
                SavedImage(
                    path,
                    position=image.position,
                    converted=file.converted,
                    no_preview_reason=no_preview,
                )
            )
        if self._record is not None:
            entry = image_entry(
                name=self._file_name(file.suffix),
                data=file.data,
                position=image.position,
                returned=returned,
                source=source_at(self._record, image.position) if has_source else None,
                converted=file.converted,
                preview=None
                if preview is None
                else (self._file_name(preview.suffix), preview.data),
            )
            record = sidecar_bytes(with_image(self._record, entry))
            with signals_held():
                sidecar = self._create(SIDECAR_SUFFIX, record)
                progress.saved[-1] = replace(progress.saved[-1], sidecar=sidecar)
        self._announce(file.suffix)
        if progress.saved[-1].sidecar is not None:
            log.info("Recorded: %s", progress.saved[-1].sidecar)
        if preview is None:
            if no_preview is not None:
                log.warning("Skipped the preview of an SVG: %s.", no_preview)
            return
        with signals_held():
            try:
                written = self._create(preview.suffix, preview.data)
            except WriteError as e:
                progress.saved[-1] = replace(progress.saved[-1], no_preview_reason=_unwritten(e))
                raise
            progress.saved[-1] = replace(
                progress.saved[-1], preview=written, no_preview_reason=None
            )
        self._announce(preview.suffix, " (SVG preview)")

    def _file_name(self, suffix: str) -> str:
        """Return the current image's file name with this suffix."""
        return f"{self._reservation.name}_{self._count}{suffix}"

    def _file_of(self, returned: ReturnedImage, *, is_svg: bool) -> _File:
        if not returned.data:
            raise _NotAnImageError("it came empty")
        if is_svg:
            return _File(SVG_SUFFIX, returned.data)
        return _file_for(returned.data, self._format, self._metadata)

    def _announce(self, suffix: str, note: str = "") -> None:
        """Log that the current image's file with this suffix is saved, and call on_saved."""
        file_name = self._file_name(suffix)
        log.info("Saved: %s%s", self._reservation.display_directory / file_name, note)
        if self._on_saved is not None:
            # Absolute, because the working directory may have changed.
            self._on_saved(self._reservation.directory / file_name)

    def _create(self, suffix: str, data: bytes) -> Path:
        """Write the current image's file with this suffix, and return its path.

        Never overwrites an existing file, and removes a file that was not written in
        full. Raises WriteError if writing fails.
        """
        self._reservation.check_active()
        file_name = self._file_name(suffix)
        path = self._reservation.directory / file_name
        shown = self._reservation.display_directory / file_name
        try:
            new_file = path.open("xb")  # not in the try below, which would remove an existing file
        except OSError as e:
            raise _write_error(e, shown) from e
        try:
            # Closing the file can fail too, because it writes the last of the data.
            with new_file:
                new_file.write(data)
        except BaseException as e:  # including interrupts; raised again
            # Report the original failure, even if the file cannot be removed.
            with suppress(OSError):
                path.unlink(missing_ok=True)
            if isinstance(e, OSError):
                raise _write_error(e, shown) from e
            raise
        return shown


def _write_error(e: OSError, path: Path) -> WriteError:
    return WriteError(e.errno, e.strerror or str(e), str(path))


def _unwritten(error: WriteError) -> str:
    """Return the reason why an image is unsaved, for a file that could not be written."""
    return f"it could not be written ({error.strerror})"
