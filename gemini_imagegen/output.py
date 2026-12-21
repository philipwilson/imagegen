"""Saving what the model returned: which images become files, and under what names."""

import io
import logging
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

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
from .naming import timed_name
from .records import SIDECAR_SUFFIX, sidecar_bytes
from .result import SavedImage, UnsavedImage

__all__ = ["SVG_SUFFIX", "OutputFiles", "ReturnedImage", "WriteError"]

log = logging.getLogger(__name__)

_SVG_MIME_TYPE = "image/svg+xml"
# What any SVG has in it, and an error page called one does not.
_SVG_ELEMENT = b"<svg"
# What an SVG is saved under, by which a saved file is known to be one.
SVG_SUFFIX = ".svg"
# The longest ending a run's file can have: the room a name must leave.
_LONGEST_SUFFIX = max(
    (SVG_SUFFIX, SIDECAR_SUFFIX, *(f".{format_named(name).extension}" for name in OUTPUT_FORMATS)),
    key=len,
)


@dataclass(frozen=True)
class ReturnedImage:
    """An image as the model returned it: its bytes and what the API calls them."""

    data: bytes
    mime_type: str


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
    asked = None if output_format is None else format_named(output_format)
    if returned is not None and (
        asked is None or (asked is returned and not asked.embeds_metadata)
    ):
        return _File(f".{returned.extension}", data)
    recorded = metadata if asked is not None and asked.embeds_metadata else {}
    try:
        with _decoded(data) as (image, read_as):
            try:
                return _File(*_encoded(image, asked or FALLBACK_FORMAT, recorded), converted=True)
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


def _normalised_name(name: str) -> str:
    """name as a disk that ignores case and Unicode composition compares it.

    'Sun' and 'sun' come out the same, and so do the two ways of writing
    'Café', with one code point for the é or with two. The files themselves
    keep the spelling they were given.
    """
    decomposed = unicodedata.normalize("NFD", name).casefold()
    # Again: folding the case of some letters gives ones that decompose.
    return unicodedata.normalize("NFD", decomposed)


class OutputFiles:
    """The files one run writes, under a name that is the run's alone.

    Files are named <name>_<number>.<extension>; left out, name is
    timed_name(started). Building one creates directory and claims the name
    there, so that an image is not generated only to have nowhere to go; it
    raises OSError if that fails. If the name is taken, by files already
    there or by a run in progress, the run takes <name>-2, <name>-3 and so
    on. From then on every file it writes has that name, so an image, its
    preview and its sidecar always belong together, and no run writes over
    another's files.

    The claim is an empty file, .<name>.claimed, that close() removes; use
    the object in a with statement. A run that is killed leaves it behind,
    which costs later runs of that name a suffix and nothing else.

    expected is how many images the run is likely to save. The directory is
    asked, as the name is claimed, whether it takes a file name as long as
    the last of that many would have; OSError if it does not. A run can
    still save more than expected, since one response can hold several
    images, and a name that only just fits can fail then.

    output_format is one of OUTPUT_FORMATS to convert every image to, or None
    to save each one as the model returned it; metadata is what a format that
    records the request's options is given to record. record, if given, is
    written beside each image as a sidecar, <name>_<number>.json; an SVG and
    its preview share one. on_saved is called with the path of each image
    file, previews included, once it and its sidecar are written: a caller
    told of an image finds the whole of it there. It is told and no more:
    an Exception it raises is warned about, and the run goes on.

    Where directory is, if it is a relative path, is settled as the object
    is built: every file is written and removed there, wherever the working
    directory is by then. The paths reported are still directory's own, as
    it was given.
    """

    def __init__(
        self,
        directory: Path,
        output_format: str | None,
        metadata: Mapping[str, str],
        *,
        name: str | None = None,
        expected: int = 1,
        record: Mapping[str, object] | None = None,
        started: datetime | None = None,
        on_saved: Callable[[Path], None] | None = None,
    ) -> None:
        self._shown = directory
        self._directory = directory.absolute()
        self._directory.mkdir(parents=True, exist_ok=True)
        self._format = output_format
        self._metadata = metadata
        self._sidecar = None if record is None else sidecar_bytes(record)
        self._on_saved = on_saved
        self._images: list[SavedImage] = []
        self._unsaved: list[UnsavedImage] = []
        self._count = 0
        self._claim: Path | None
        self._name, self._claim = self._claimed(
            timed_name(started) if name is None else name, expected
        )

    def __enter__(self) -> "OutputFiles":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Give up the claim on the run's name; its files keep the name taken.

        A claim that cannot be removed is warned about and left: it costs a
        later run a suffix, which is no reason to lose what this run came to.
        Closing again does nothing, and nothing more can be written: by
        then the name may be another run's.
        """
        claim, self._claim = self._claim, None
        if claim is None:
            return
        try:
            claim.unlink(missing_ok=True)
        except OSError as e:
            log.warning("Could not remove %s: %s.", claim, e.strerror or e)

    def _claimed(self, name: str, expected: int) -> tuple[str, Path]:
        """The first of name, name-2, name-3... that is free, and the file that claims it.

        Raises OSError if the directory has no room for the names of
        expected images under the one claimed.

        The claim is created exclusively, so of two runs that want a name at
        the same moment only one gets it. A name with files under it is
        taken too, by a run that has finished.
        """
        # Once one name has turned out to have files, the others that do are
        # passed over without being claimed and looked for one at a time,
        # which took a listing of the directory for each. A name that is free
        # the first time costs no such listing, and the one made under a
        # claim still decides.
        had_files: set[str] | None = None
        attempt = 1
        while True:
            run = name if attempt == 1 else f"{name}-{attempt}"
            if had_files is not None and _normalised_name(f"{run}_") in had_files:
                attempt += 1
                continue
            # Under the name as a disk may compare it, so that Sun and sun
            # cannot both be claimed where the disk tells them apart.
            claim = self._directory / f".{_normalised_name(run)}.claimed"
            attempt += 1
            try:
                claim.open("x").close()
            except FileExistsError:
                continue
            # On a volume that takes two spellings for one name, Sun_1.json is
            # the sidecar of sun_1.png too. Where it does not, this costs a
            # suffix that was not needed, and nothing else.
            prefix = _normalised_name(f"{run}_")
            try:
                taken = any(
                    _normalised_name(file.name).startswith(prefix)
                    for file in self._directory.iterdir()
                )
                if not taken:
                    self._check_room_for(f"{run}_{expected}{_LONGEST_SUFFIX}")
            except BaseException:  # an interrupt too; it is raised again
                # Nothing holds the claim yet, so nothing else would give it up.
                with suppress(OSError):
                    claim.unlink(missing_ok=True)
                raise
            if taken:
                claim.unlink()
                had_files = had_files or self._names_with_files()
                continue
            return run, claim

    def _names_with_files(self) -> set[str]:
        """Every beginning of a file name in the directory that ends in '_', as compared.

        A run's files are <name>_<number>.<extension>, so the name of each
        run with files here is among them, with its underscore.
        """
        beginnings = set()
        for file in self._directory.iterdir():
            compared = _normalised_name(file.name)
            end = compared.find("_")
            while end != -1:
                beginnings.add(compared[: end + 1])
                end = compared.find("_", end + 1)
        return beginnings

    def _check_room_for(self, file_name: str) -> None:
        """Raise OSError unless the directory takes a file name as long as file_name.

        How long a name may be, and whether in bytes or in characters, is
        the disk's to say, so it is asked: with a hidden file whose name is
        file_name's, a dot in place of its last character.
        """
        probe = self._directory / f".{file_name[:-1]}"
        try:
            probe.open("x").close()
        except FileExistsError:
            return  # left by a run that was killed; it fits
        probe.unlink()

    @property
    def images(self) -> tuple[SavedImage, ...]:
        """Every image saved so far, in order, the last of them perhaps in part.

        Each has the files that were written for it: after a failure or an
        interrupt, an image can be without the preview or the sidecar it
        would have had.
        """
        return tuple(self._images)

    @property
    def unsaved(self) -> tuple[UnsavedImage, ...]:
        """Every returned image so far that could not be saved, in order."""
        return tuple(self._unsaved)

    def save_images(self, returned: Iterable[ReturnedImage]) -> None:
        """Save the images one response returned, adding them to images.

        Each has its position among them, and one that cannot be saved is
        warned about and added to unsaved with the same. A response asked
        for as SVG holds the SVG followed by a flattened raster preview,
        and the pair shares one position and one file number.

        Raises WriteError if a file cannot be written.
        """
        # A raster that follows an SVG is its preview. That order is the only
        # one the API has been seen to use (December 2026); a raster that came
        # first would be saved as an image of its own.
        awaiting_preview = False
        position = 0
        for returned_image in returned:
            data = returned_image.data
            is_svg = media_type(returned_image.mime_type) == _SVG_MIME_TYPE
            # What follows an SVG that was saved was its preview, readable or not.
            is_preview, awaiting_preview = awaiting_preview and not is_svg, False
            if not is_preview:
                position += 1
            try:
                if not data:
                    raise _NotAnImageError("it came empty")
                if is_svg:
                    # Without its null bytes, so that one in UTF-16 is found too.
                    if _SVG_ELEMENT not in data.replace(b"\0", b""):
                        raise _NotAnImageError("it was called an SVG and has no svg element")
                    file = _File(SVG_SUFFIX, data)
                else:
                    file = _file_for(data, self._format, self._metadata)
            except _NotAnImageError as e:
                if is_preview:
                    log.warning("Skipped the preview of an SVG: %s.", e)
                else:
                    log.warning("Skipped returned image %d: %s.", position, e)
                    self._unsaved.append(UnsavedImage(position, str(e)))
                continue
            if is_preview:
                self._images[-1] = replace(
                    self._images[-1], preview=self._create(file.suffix, file.data)
                )
                self._announce(self._images[-1].files[-1], " (SVG preview)")
            else:
                self._save_image(file, position)
                awaiting_preview = is_svg

    def _save_image(self, file: _File, position: int) -> None:
        """Write the next image, and its sidecar if the run keeps them.

        The image is among images as soon as it is written, and announced
        only when its sidecar is too.
        """
        self._count += 1
        path = self._create(file.suffix, file.data)
        self._images.append(SavedImage(path, position=position, converted=file.converted))
        if self._sidecar is not None:
            sidecar = self._create(SIDECAR_SUFFIX, self._sidecar)
            self._images[-1] = replace(self._images[-1], sidecar=sidecar)
        self._announce(path)
        if self._images[-1].sidecar is not None:
            log.info("Recorded: %s", self._images[-1].sidecar)

    def _announce(self, path: Path, note: str = "") -> None:
        log.info("Saved: %s%s", path, note)
        if self._on_saved is None:
            return
        try:
            self._on_saved(path)
        except Exception as e:  # the caller's own code: whatever it raises
            # The file is saved whatever became of telling someone, and the
            # rest of the run is still owed. An interrupt is not caught.
            log.warning("on_saved failed for %s: %r.", path, e, exc_info=True)

    def _create(self, suffix: str, data: bytes) -> Path:
        """Write the current number's file with this suffix; returns its path.

        The file is created exclusively: the run's name is its own, so one
        that is there already was put there by something else, and is left
        alone. A file that is not written in full is removed again, whether
        the write failed or was interrupted, so that every file a run leaves
        behind is whole. Raises WriteError if it cannot be written.
        """
        if self._claim is None:
            raise RuntimeError("These output files are closed; nothing was written")
        file_name = f"{self._name}_{self._count}{suffix}"
        path, shown = self._directory / file_name, self._shown / file_name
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
