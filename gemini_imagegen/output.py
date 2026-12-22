"""Saving what the model returned: which images become files, and under what names."""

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
# How much of a document is given to the XML reader at a time, as its root element is looked for.
_XML_CHUNK_BYTES = 64 * 1024
# Why an image is unsaved that a failure or an interrupt, not the image, kept from its file.
_STOPPED_BEFORE_SAVED = "the run stopped before it was saved"
_STOPPED_BEFORE_REACHED = "the run stopped before it was reached"
# What an SVG is saved under, by which a saved file is known to be one.
# The longest ending a run's file can have: the room a name must leave.
_LONGEST_SUFFIX = max(
    (SVG_SUFFIX, SIDECAR_SUFFIX, *(f".{format_named(name).extension}" for name in OUTPUT_FORMATS)),
    key=len,
)


@dataclass(frozen=True)
class ReturnedImage:
    """An image as the model returned it: its bytes and what the API calls them.

    candidate is the place among a response's candidates, from 0, of the one it is in.
    """

    data: bytes
    mime_type: str
    candidate: int = 0


class _Kind(Enum):
    """What a returned part is, going by its data as much as by what it is called."""

    SVG = "svg"  # called an SVG, and a document whose root element is svg
    NOT_SVG = "not svg"  # called an SVG, and neither that nor any image that can be read
    RASTER = "raster"  # anything else: a raster image, if it is an image at all


def _kind(returned: ReturnedImage) -> _Kind:
    """What returned is. A PNG called an SVG is a raster; an error page called one is not an SVG."""
    if media_type(returned.mime_type) != _SVG_MIME_TYPE or format_holding(returned.data):
        return _Kind.RASTER
    if _root_is_svg(returned.data):
        return _Kind.SVG
    # A raster in a format that is only saved converted (a TIFF, say) is one
    # here too, as it will be when it is saved.
    try:
        Image.open(io.BytesIO(returned.data)).close()
    except UNREADABLE_IMAGE:
        return _Kind.NOT_SVG
    return _Kind.RASTER


def _root_is_svg(data: bytes) -> bool:
    """Whether data is an XML document whose root element is svg.

    Read as far as the start of its first element and no further, so what
    comes after need not be well formed. The reader fetches nothing: it has
    no handler for an external entity or document type, and without one
    expat leaves them unread.
    """
    reader: Any = ElementTree.XMLPullParser(events=("start",))
    try:
        for start in range(0, len(data), _XML_CHUNK_BYTES):
            reader.feed(data[start : start + _XML_CHUNK_BYTES])
            for _, root in reader.read_events():
                return bool(root.tag in ("svg", f"{{{_SVG_NAMESPACE}}}svg"))
    except (ElementTree.ParseError, LookupError, ValueError):
        # Not XML, or XML in an encoding the reader does not know (a
        # LookupError) or cannot read a byte at a time (a ValueError): each
        # seen with Python 3.13, December 2026.
        pass
    return False


@dataclass(frozen=True)
class ReturnedGroup:
    """One image a response returned, in its place: an SVG has the raster that came after it."""

    position: int
    main: ReturnedImage
    is_svg: bool = False
    preview: ReturnedImage | None = None


def group_images(returned: Iterable[ReturnedImage]) -> tuple[ReturnedGroup, ...]:
    """The images a response returned, each with its position, from 1.

    A raster that follows an SVG is its preview, readable or not, and
    shares its position. That order is the only one the API has been seen
    to use (December 2026); a raster that came first is an image of its
    own, and so is one in another candidate. What each part is is decided
    once, here (see _kind).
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
    """What has become of the images one response returned, so far.

    parts is how many parts of the response may each be an image. returned
    is how many images those come to, an SVG and its preview being one; it
    is None until they have been put in order, which reads them. saved and
    unsaved are filled as they are gone through; all_unsaved() adds the
    ones that never were. It holds no image itself, only what was made of
    each, so that it can outlive them.
    """

    parts: int = 0
    returned: int | None = None
    saved: list[SavedImage] = field(default_factory=list)
    unsaved: list[UnsavedImage] = field(default_factory=list)

    def all_unsaved(self) -> tuple[UnsavedImage, ...]:
        """unsaved, and every image that is in neither list because the run stopped before it.

        Before the images are put in order, each part is taken for one:
        that says what was lost, though not which image is which.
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
    """A file of a run's could not be written; it is the OSError that said so, with the file."""


class _NotAnImageError(Exception):
    """What a response returned as an image cannot be saved as one; the message says why."""


@dataclass(frozen=True)
class _File:
    """One returned image as it is to be saved."""

    suffix: str
    data: bytes
    converted: bool = False  # re-encoded here, not the bytes that came


def _file_for(data: bytes, output_format: str | None, metadata: Mapping[str, str]) -> _File:
    """One returned raster image as it is to be saved.

    output_format is one of OUTPUT_FORMATS, or None for the image as it came.
    What format the data is in is read from the data, not from what the API
    calls it (see format_holding). The bytes are kept as they came if no
    format was asked for, or if the one asked for is the one they are in and
    has nothing to add to them. Otherwise they are converted, to the format
    asked for or, for an image in a format not in the table, to the fallback
    format. metadata is recorded only in a format that was asked for and
    records it: an image that falls back to such a format was not asked to
    carry the prompt.

    Nothing the model returned is lost to a conversion: an image that
    cannot be converted is kept as it came, with a warning. Only data that
    is neither in a format in the table nor readable as an image is not
    saved: _NotAnImageError.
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
                # It was read, so it is an image, and is kept though no copy could be made.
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
    """data read in full as an image, for the block, and what Pillow calls its format.

    The image is turned the way it is displayed and is in a mode every
    encoder here takes. Raises _NotAnImageError for data Pillow cannot read.
    """
    try:
        stored = Image.open(io.BytesIO(data))
    except UNREADABLE_IMAGE as e:
        raise _NotAnImageError("it is not an image that can be read") from e
    with stored:
        try:
            stored.load()
            # A copy has no EXIF data, so it is turned the way the original is displayed.
            image = in_png_mode(upright(stored))
        except UNREADABLE_IMAGE as e:
            raise _NotAnImageError(f"it could not be read as an image ({e})") from e
        yield image, (stored.format or "bin").lower()


def _encoded(image: Image.Image, target: Format, metadata: Mapping[str, str]) -> tuple[str, bytes]:
    """(suffix, bytes) of image as target, or as the fallback format if target cannot hold it.

    Raises what Pillow does for an image it cannot write.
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
    """How the longest file name of a run that saves expected images ends, after the run's name."""
    return f"_{expected}{_LONGEST_SUFFIX}"


class OutputFiles:
    """The files one run writes, under the name reserved for it.

    Files are named <name>_<number>.<extension> in the reservation's
    directory, and nothing is written once the reservation is given up.

    output_format is one of OUTPUT_FORMATS to convert every image to, or None
    to save each one as the model returned it; metadata is what a format that
    records the request's options is given to record. record, if given, is
    written beside each image as a sidecar, <name>_<number>.json, with what
    is known of that image added to it; an SVG and its preview share one.
    on_saved is called with the path of each image file, previews included,
    once it and its sidecar are written: a caller told of an image finds the
    whole of it there. What it raises is raised here: what a failure to tell
    someone should cost is for the caller to say, by what it passes.

    The paths reported are under the directory as it was given; on_saved is
    given absolute ones, since by then the working directory may have moved.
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
            # Now, while nothing is paid for: a record that cannot be written
            # (see sidecar_bytes) is the request's fault, or the name's, and
            # not any image's. A sidecar names its file, so the name is in it.
            a_file = image_entry(name=reservation.name, data=b"", position=1, returned=1)
            sidecar_bytes(with_image(record, a_file))
        self._on_saved = on_saved
        self._count = 0

    def save_groups(
        self,
        images: tuple[ReturnedGroup, ...],
        progress: ResponseImages,
        *,
        each_is_of_its_input: bool = False,
    ) -> None:
        """Save what group_images() made of a response, noting in progress what became of each.

        Every image has its position, and one that is not saved is
        unsaved: one that is not an image, and one that could not be
        written. If this raises, those after it are in neither list (see
        ResponseImages.all_unsaved). An SVG and its preview are one image,
        with one file number.

        each_is_of_its_input says that the images are an upscale's, one
        for each input and in their order: a sidecar then says which input
        its image is of, by the path the record gives it.

        Raises WriteError if a file cannot be written.
        """
        for image in images:
            try:
                self._save(image, progress, len(images), has_source=each_is_of_its_input)
            except BaseException as e:  # an interrupt too; it is raised again
                # Unless it was saved, or set down as unsaved, before the stop.
                last = [known.position for known in progress.saved[-1:]]
                last += [known.position for known in progress.unsaved[-1:]]
                if image.position not in last:
                    why = (
                        f"it could not be written ({e.strerror})"
                        if isinstance(e, WriteError)
                        else _STOPPED_BEFORE_SAVED
                    )
                    progress.unsaved.append(UnsavedImage(image.position, why))
                raise

    def _save(
        self, image: ReturnedGroup, progress: ResponseImages, returned: int, *, has_source: bool
    ) -> None:
        """Write one returned image and its preview, or note it as unsaved with a warning."""
        try:
            file = self._file_of(image.main, is_svg=image.is_svg)
        except _NotAnImageError as e:
            # Kept before it is warned about: a stop during the warning does not lose it.
            progress.unsaved.append(UnsavedImage(image.position, str(e)))
            log.warning("Skipped returned image %d: %s.", image.position, e)
            return
        # Made ready before anything is written, since the sidecar says what it is.
        preview, no_preview = None, None
        if image.preview is not None:
            try:
                preview = self._file_of(image.preview, is_svg=False)
            except _NotAnImageError as e:
                no_preview = e
        self._count += 1
        path = self._create(file.suffix, file.data)
        progress.saved.append(SavedImage(path, position=image.position, converted=file.converted))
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
            sidecar = self._create(SIDECAR_SUFFIX, sidecar_bytes(with_image(self._record, entry)))
            progress.saved[-1] = replace(progress.saved[-1], sidecar=sidecar)
        self._announce(file.suffix)
        if progress.saved[-1].sidecar is not None:
            log.info("Recorded: %s", progress.saved[-1].sidecar)
        if no_preview is not None:
            log.warning("Skipped the preview of an SVG: %s.", no_preview)
        if preview is None:
            return
        written = self._create(preview.suffix, preview.data)
        progress.saved[-1] = replace(progress.saved[-1], preview=written)
        self._announce(preview.suffix, " (SVG preview)")

    def _file_name(self, suffix: str) -> str:
        """The name of the current number's file with this suffix."""
        return f"{self._reservation.name}_{self._count}{suffix}"

    def _file_of(self, returned: ReturnedImage, *, is_svg: bool) -> _File:
        if not returned.data:
            raise _NotAnImageError("it came empty")
        if is_svg:
            return _File(SVG_SUFFIX, returned.data)
        return _file_for(returned.data, self._format, self._metadata)

    def _announce(self, suffix: str, note: str = "") -> None:
        """Say that the current number's file with this suffix is saved."""
        file_name = self._file_name(suffix)
        log.info("Saved: %s%s", self._reservation.display_directory / file_name, note)
        if self._on_saved is not None:
            # Where the file is, whatever the working directory is by now.
            self._on_saved(self._reservation.directory / file_name)

    def _create(self, suffix: str, data: bytes) -> Path:
        """Write the current number's file with this suffix; returns its path.

        The file is created exclusively: the run's name is its own, so one
        that is there already was put there by something else, and is left
        alone. A file that is not written in full is removed again, whether
        the write failed or was interrupted, so that every file a run leaves
        behind is whole. Raises WriteError if it cannot be written.
        """
        self._reservation.check_active()
        file_name = self._file_name(suffix)
        path = self._reservation.directory / file_name
        shown = self._reservation.display_directory / file_name
        try:
            new_file = path.open("xb")  # by itself: a file in the way is not ours to remove
        except OSError as e:
            raise _write_error(e, shown) from e
        try:
            # Closing is part of writing: it is when the last of the data goes to disk.
            with new_file:
                new_file.write(data)
        except BaseException as e:  # an interrupt too; it is raised again
            # Whatever comes of removing it, the failure reported is the write's.
            with suppress(OSError):
                path.unlink(missing_ok=True)
            if isinstance(e, OSError):
                raise _write_error(e, shown) from e
            raise
        return shown


def _write_error(e: OSError, path: Path) -> WriteError:
    return WriteError(e.errno, e.strerror or str(e), str(path))
