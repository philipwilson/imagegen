"""Saving what the model returned: as it came, or converted to the format asked for."""

import io
import logging
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from google.genai import types
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ._images import UNREADABLE_IMAGE

__all__ = ["OUTPUT_FORMATS", "OutputFiles", "carries_metadata", "stores_alpha"]

log = logging.getLogger(__name__)

# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
_WEBP_MAX_SIDE = 16383
_SVG_MIME_TYPE = "image/svg+xml"
# Quality for locally converted JPEG output; Google's documented examples use 90.
_JPEG_QUALITY = 90


def _saved(image: Image.Image, image_format: str, **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()


# Each encoder keeps the image's colour profile. Pillow's PNG writer does so
# by itself; its WebP and JPEG writers have to be handed it.
def _encode_png(image: Image.Image, metadata: Mapping[str, str]) -> bytes:
    pnginfo = PngInfo()
    for key, value in metadata.items():
        pnginfo.add_text(key, value)
    return _saved(image, "PNG", pnginfo=pnginfo)


def _encode_webp(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    return _saved(image, "WEBP", icc_profile=image.info.get("icc_profile"))


def _encode_jpeg(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    icc_profile = image.info.get("icc_profile")
    if image.mode not in ("RGB", "L"):
        # JPEG has no alpha channel, so what is transparent is shown on white.
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    return _saved(image, "JPEG", icc_profile=icc_profile, quality=_JPEG_QUALITY)


class _Format(NamedTuple):
    """Everything this module knows about one output format."""

    name: str  # what the format is asked for by
    extension: str
    mime_type: str
    encode: Callable[[Image.Image, Mapping[str, str]], bytes]
    has_alpha: bool = True  # can hold a transparent image
    max_side: int | None = None  # the longest side it can encode, if limited
    embeds_metadata: bool = False  # the encoder writes the request's metadata


# The one place to add an output format. Every format is produced by
# converting the returned image locally: the SDK rejects
# ImageConfig.image_output_options (a format chosen by the API) outside Gemini
# Enterprise Agent Platform mode, so it is unavailable with an API key
# (verified December 2026).
#
# Left to itself, every model in MODEL_SPECS returns a JPEG, and nb3 a PNG for
# a transparent background, each carrying Google's Content Credentials (a C2PA
# manifest; verified December 2026). Converting an image loses them, and so
# would writing anything into the file, which is why an image is only
# converted when it has to be: see OutputFiles._raster_file().
_FORMATS = {
    known.name: known
    for known in (
        _Format("png", "png", "image/png", _encode_png, embeds_metadata=True),
        _Format("webp", "webp", "image/webp", _encode_webp, max_side=_WEBP_MAX_SIDE),
        _Format("jpeg", "jpg", "image/jpeg", _encode_jpeg, has_alpha=False),
    )
}
OUTPUT_FORMATS = tuple(_FORMATS)
_BY_MIME_TYPE = {known.mime_type: known for known in _FORMATS.values()}
# What an image is converted to when the format asked for cannot hold it, or
# when none was asked for and it came in a format not in the table: this one
# has no side limit and loses nothing.
_FALLBACK_FORMAT = _FORMATS["png"]


def _media_type(mime_type: str) -> str:
    """The type itself, without parameters and in lower case: 'image/png' of 'Image/PNG; x=1'."""
    return mime_type.partition(";")[0].strip().lower()


def stores_alpha(output_format: str) -> bool:
    """Whether output_format (one of OUTPUT_FORMATS) can hold a transparent image."""
    return _FORMATS[output_format].has_alpha


def carries_metadata(output_format: str) -> bool:
    """Whether files in output_format (one of OUTPUT_FORMATS) record the request's options."""
    return _FORMATS[output_format].embeds_metadata


def _returned_images(parts: Iterable[types.Part] | None) -> Iterator[tuple[bytes, str]]:
    """(data, MIME type) of each image among a response's parts, the model's thoughts aside."""
    for part in parts or ():
        if not part.thought and part.inline_data is not None and part.inline_data.data is not None:
            yield part.inline_data.data, part.inline_data.mime_type or ""


class OutputFiles:
    """The files one run writes: it names them, numbers them and never overwrites one.

    Files are named gemini_<run>_<number>.<extension>, where <run> is the
    time the run started. saved holds each path as soon as it is written, so
    it stays accurate if a later response fails.

    output_format is one of OUTPUT_FORMATS to convert every image to, or None
    to save each one as the model returned it.
    """

    def __init__(
        self,
        directory: Path,
        output_format: str | None,
        metadata: Mapping[str, str],
        *,
        svg: bool = False,
    ) -> None:
        self._saved: list[Path] = []
        self._directory = directory
        self._format = output_format
        self._metadata = metadata
        self._svg = svg
        self._timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._attempt = 1
        self._count = 0

    @property
    def saved(self) -> tuple[Path, ...]:
        """Every file written so far, in order."""
        return tuple(self._saved)

    def prepare(self) -> None:
        """Create the directory and make sure a file can be written into it.

        Called before anything is sent, so that an image is not generated
        only to have nowhere to go. Raises OSError if it cannot be written to.
        """
        self._directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=self._directory):
            pass

    def save_parts(self, parts: Iterable[types.Part] | None) -> tuple[Path, ...]:
        """Save every image in one response's parts; returns the files that made.

        With svg a response holds the SVG followed by a flattened raster
        preview, and the pair shares one file number.
        """
        saved_before = len(self._saved)
        # A raster that follows an SVG is its preview. That order is the only
        # one the API has been seen to use (December 2026); a raster that came
        # first would be saved as an image of its own.
        previous_was_svg = False
        for data, mime_type in _returned_images(parts):
            is_svg = _media_type(mime_type) == _SVG_MIME_TYPE
            is_preview = previous_was_svg and not is_svg
            previous_was_svg = is_svg
            file = ("svg", data) if is_svg else self._raster_file(data, mime_type)
            if file is None:
                continue
            if not is_preview:
                self._count += 1
                if self._svg and not is_svg:
                    log.warning("The model returned no SVG for this image, only a raster image.")
            self._write(*file, note=" (SVG preview)" if is_preview else "")
        return tuple(self._saved[saved_before:])

    def _raster_file(self, data: bytes, mime_type: str) -> tuple[str, bytes] | None:
        """One returned raster image as it is to be saved: (file extension, bytes).

        The bytes are kept as they came if no format was asked for, or if the
        one asked for is the one they are in and has nothing to add to them.
        Otherwise they are converted, to the format asked for or, for an
        image in a format not in the table, to the fallback format.

        Nothing the model returned is lost to a conversion: an image that
        cannot be converted is saved as it came, with a warning. Only a part
        that is neither in a format in the table nor readable as an image is
        skipped, also with a warning; the result is then None.
        """
        returned = _BY_MIME_TYPE.get(_media_type(mime_type))
        asked = None if self._format is None else _FORMATS[self._format]
        if returned is not None and (
            asked is None or (asked is returned and not asked.embeds_metadata)
        ):
            return returned.extension, data
        try:
            return self._converted(data, asked or _FALLBACK_FORMAT)
        except UNREADABLE_IMAGE as e:
            if returned is None:
                log.warning(
                    "Skipped a returned part of type '%s' that is not a readable image.", mime_type
                )
                return None
            log.warning("A returned image could not be converted (%s); saving it as it came.", e)
            return returned.extension, data

    def _converted(self, data: bytes, target: _Format) -> tuple[str, bytes]:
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
                    _FALLBACK_FORMAT.name.upper(),
                )
                target = _FALLBACK_FORMAT
            return target.extension, target.encode(image, self._metadata)

    def _run(self) -> str:
        return self._timestamp if self._attempt == 1 else f"{self._timestamp}-{self._attempt}"

    def _write(self, extension: str, data: bytes, note: str = "") -> None:
        """Write the current number's file with this extension, and record it.

        Before its first file, the run settles on a name no earlier run has
        used: if one started in the same second, <run> gains a suffix, -2,
        -3 and so on. Every file is then created exclusively, so a run that
        takes the same name at the same moment still cannot overwrite this
        one's files; the loser of that race moves on to the next suffix.
        """
        if not self._saved:
            while any(self._directory.glob(f"gemini_{self._run()}_*")):
                self._attempt += 1
        while True:
            path = self._directory / f"gemini_{self._run()}_{self._count}.{extension}"
            try:
                with path.open("xb") as new_file:
                    new_file.write(data)
            except FileExistsError:
                self._attempt += 1
                continue
            break
        self._saved.append(path)
        log.info("Saved: %s%s", path, note)
