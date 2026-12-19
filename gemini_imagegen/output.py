"""Saving what the model returned: SVG, JPEG passthrough, and encoded rasters."""

import io
import logging
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from pathlib import Path

from google.genai import types
from PIL import Image, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo

log = logging.getLogger(__name__)

# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
WEBP_MAX_DIMENSION = 16383
SVG_MIME_TYPE = "image/svg+xml"
JPEG_MIME_TYPE = "image/jpeg"
# Quality for locally converted JPEG output; Google's documented examples use 90.
JPEG_QUALITY = 90


def _encode_png(image: Image.Image, metadata: Mapping[str, str]) -> bytes:
    pnginfo = PngInfo()
    for key, value in metadata.items():
        pnginfo.add_text(key, value)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", pnginfo=pnginfo)
    return buffer.getvalue()


def _encode_webp(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP")
    return buffer.getvalue()


def _encode_jpeg(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    # JPEG has no alpha channel.
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


_Encoder = Callable[[Image.Image, Mapping[str, str]], bytes]

# Output format -> (file extension, encoder). The one place to add a format;
# only PNG carries the request's metadata.
# 'jpeg' is produced by converting the returned image locally: the SDK rejects
# ImageConfig.image_output_options (native JPEG output) outside Gemini
# Enterprise Agent Platform mode, so it is unavailable with an API key
# (verified December 2026).
_FORMATS: dict[str, tuple[str, _Encoder]] = {
    "png": ("png", _encode_png),
    "webp": ("webp", _encode_webp),
    "jpeg": ("jpg", _encode_jpeg),
}
OUTPUT_FORMATS = list(_FORMATS)


def encode_image(
    image: Image.Image, output_format: str, metadata: Mapping[str, str]
) -> tuple[str, bytes]:
    """Encode image as output_format (a key of OUTPUT_FORMATS): (file extension, bytes)."""
    extension, encoder = _FORMATS[output_format]
    return extension, encoder(image, metadata)


class OutputFiles:
    """The files one run writes: it names them, numbers them and never overwrites one.

    Files are named gemini_<start time>_<number>.<extension>. saved lists
    each path as soon as it is written, so it stays accurate if a later
    response fails.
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

    def save_parts(self, parts: Iterable[types.Part] | None) -> None:
        """Save every image in one response's parts.

        With svg a response holds the SVG followed by a flattened raster
        preview, and the pair shares one file number. A part that is not a
        readable image is skipped with a warning.
        """
        svg_awaiting_preview = False
        for part in parts or ():
            if part.thought:
                continue
            if part.text is not None:
                log.info("Model response: %s", part.text)
                continue
            if part.inline_data is None or part.inline_data.data is None:
                continue
            data = part.inline_data.data
            mime_type = part.inline_data.mime_type or ""
            if mime_type.startswith(SVG_MIME_TYPE):
                self._count += 1
                log.info("Saved: %s", self._write(self._count, "svg", data))
                svg_awaiting_preview = True
                continue

            try:
                extension, encoded = self._encode(data, mime_type)
            except UnidentifiedImageError:
                log.warning(
                    "Skipped a returned part of type '%s' that is not a readable image.", mime_type
                )
                continue
            if svg_awaiting_preview:
                svg_awaiting_preview = False
                log.info("Saved: %s (SVG preview)", self._write(self._count, extension, encoded))
                continue
            if self._svg:
                log.warning("The model returned no SVG for this image, only a raster image.")
            self._count += 1
            log.info("Saved: %s", self._write(self._count, extension, encoded))

    def _encode(self, data: bytes, mime_type: str) -> tuple[str, bytes]:
        """One returned raster image in the run's output format: (file extension, bytes)."""
        if self._format == "jpeg" and mime_type.startswith(JPEG_MIME_TYPE):
            # The model already returned JPEG: keep its bytes instead of re-encoding.
            return _FORMATS["jpeg"][0], data
        with Image.open(io.BytesIO(data)) as image:
            output_format = self._format
            if output_format == "webp" and max(image.size) > WEBP_MAX_DIMENSION:
                # Never lose a generated image to an encoder limit.
                log.warning(
                    "%dx%d exceeds WebP's %d-pixel limit; saving as PNG instead.",
                    *image.size,
                    WEBP_MAX_DIMENSION,
                )
                output_format = "png"
            return encode_image(image, output_format, self._metadata)

    def _write(self, number: int, extension: str, data: bytes) -> Path:
        """Write a new file and record it.

        The file is created exclusively. If the name is taken (another run
        started in the same second), this run moves on to a suffixed start
        time, gemini_<start time>-2_..., and tries again.
        """
        while True:
            run = self._timestamp if self._attempt == 1 else f"{self._timestamp}-{self._attempt}"
            path = self._directory / f"gemini_{run}_{number}.{extension}"
            try:
                with path.open("xb") as new_file:
                    new_file.write(data)
            except FileExistsError:
                self._attempt += 1
                continue
            self.saved.append(path)
            return path
