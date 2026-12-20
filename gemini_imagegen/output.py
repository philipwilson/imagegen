"""Saving what the model returned: SVG, JPEG passthrough, and encoded rasters."""

import io
import logging
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from google.genai import types
from PIL import Image, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo

__all__ = ["DEFAULT_OUTPUT_FORMAT", "OUTPUT_FORMATS", "OutputFiles", "stores_alpha"]

log = logging.getLogger(__name__)

# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
WEBP_MAX_DIMENSION = 16383
SVG_MIME_TYPE = "image/svg+xml"
# Quality for locally converted JPEG output; Google's documented examples use 90.
JPEG_QUALITY = 90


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
    return _saved(image, "JPEG", icc_profile=icc_profile, quality=JPEG_QUALITY)


class _Format(NamedTuple):
    """Everything this module knows about one output format."""

    extension: str
    mime_type: str
    encode: Callable[[Image.Image, Mapping[str, str]], bytes]
    has_alpha: bool = True  # can hold a transparent image
    max_side: int | None = None  # the longest side it can encode, if limited
    embeds_metadata: bool = False  # the encoder writes the request's metadata


# The one place to add an output format. 'jpeg' is produced by converting the
# returned image locally: the SDK rejects ImageConfig.image_output_options
# (native JPEG output) outside Gemini Enterprise Agent Platform mode, so it is
# unavailable with an API key (verified December 2026).
_FORMATS = {
    "png": _Format("png", "image/png", _encode_png, embeds_metadata=True),
    "webp": _Format("webp", "image/webp", _encode_webp, max_side=WEBP_MAX_DIMENSION),
    "jpeg": _Format("jpg", "image/jpeg", _encode_jpeg, has_alpha=False),
}
OUTPUT_FORMATS = tuple(_FORMATS)
DEFAULT_OUTPUT_FORMAT = "png"
# What an image too large for the chosen format is saved as: it has no side limit.
_UNLIMITED_FORMAT = "png"


def stores_alpha(output_format: str) -> bool:
    """Whether output_format (one of OUTPUT_FORMATS) can hold a transparent image."""
    return _FORMATS[output_format].has_alpha


def _returned_images(parts: Iterable[types.Part] | None) -> Iterator[tuple[bytes, str]]:
    """(data, MIME type) of each image among a response's parts, the model's thoughts aside."""
    for part in parts or ():
        if not part.thought and part.inline_data is not None and part.inline_data.data is not None:
            yield part.inline_data.data, part.inline_data.mime_type or ""


class OutputFiles:
    """The files one run writes: it names them, numbers them and never overwrites one.

    Files are named gemini_<run>_<number>.<extension>, where <run> is the
    time the run started. saved lists each path as soon as it is written, so
    it stays accurate if a later response fails.
    """

    def __init__(
        self,
        directory: Path,
        output_format: str,
        metadata: Mapping[str, str],
        *,
        svg: bool = False,
    ) -> None:
        self.saved: list[Path] = []
        self._directory = directory
        self._format = output_format
        self._metadata = metadata
        self._svg = svg
        self._timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._attempt = 1
        self._count = 0

    def prepare(self) -> None:
        """Create the directory and make sure a file can be written into it.

        Called before anything is sent, so that an image is not generated
        only to have nowhere to go. Raises OSError if it cannot be written to.
        """
        self._directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=self._directory):
            pass

    def save_parts(self, parts: Iterable[types.Part] | None) -> int:
        """Save every image in one response's parts; returns how many files that made.

        With svg a response holds the SVG followed by a flattened raster
        preview, and the pair shares one file number. A part that is not a
        readable image is skipped with a warning.
        """
        saved_before = len(self.saved)
        # Whether the part before this one was an SVG, which makes a raster its
        # preview. That order is the only one the API has been seen to use
        # (December 2026); a raster that came first would be saved as an
        # image of its own.
        after_svg = False
        for data, mime_type in _returned_images(parts):
            is_svg = mime_type.startswith(SVG_MIME_TYPE)
            is_preview, after_svg = after_svg and not is_svg, is_svg
            if is_svg:
                extension, encoded = "svg", data
            else:
                try:
                    extension, encoded = self._encode(data, mime_type)
                except UnidentifiedImageError:
                    log.warning(
                        "Skipped a returned part of type '%s' that is not a readable image.",
                        mime_type,
                    )
                    continue
            if not is_preview:
                self._count += 1
                if self._svg and not is_svg:
                    log.warning("The model returned no SVG for this image, only a raster image.")
            self._write(extension, encoded, note=" (SVG preview)" if is_preview else "")
        return len(self.saved) - saved_before

    def _encode(self, data: bytes, mime_type: str) -> tuple[str, bytes]:
        """One returned raster image in the run's output format: (file extension, bytes)."""
        chosen = _FORMATS[self._format]
        if mime_type.startswith(chosen.mime_type) and not chosen.embeds_metadata:
            # Already in the format asked for: keep the bytes instead of re-encoding.
            return chosen.extension, data
        with Image.open(io.BytesIO(data)) as image:
            if chosen.max_side is not None and max(image.size) > chosen.max_side:
                # Never lose a generated image to an encoder limit.
                log.warning(
                    "%dx%d exceeds the %d-pixel limit of %s; saving as %s instead.",
                    *image.size,
                    chosen.max_side,
                    self._format.upper(),
                    _UNLIMITED_FORMAT.upper(),
                )
                chosen = _FORMATS[_UNLIMITED_FORMAT]
            return chosen.extension, chosen.encode(image, self._metadata)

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
        if not self.saved:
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
        self.saved.append(path)
        log.info("Saved: %s%s", path, note)
