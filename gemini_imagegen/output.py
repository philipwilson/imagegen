"""Saving what the model returned: SVG, JPEG passthrough, and encoded rasters."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo

if TYPE_CHECKING:
    from .request import ImageRequest

# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
WEBP_MAX_DIMENSION = 16383
SVG_MIME_TYPE = 'image/svg+xml'
JPEG_MIME_TYPE = 'image/jpeg'
# Quality for locally converted JPEG output; Google's documented examples use 90.
JPEG_QUALITY = 90


def png_metadata(request: ImageRequest) -> PngInfo:
    """The request's options as PNG text chunks (read back by gemini-imageinfo)."""
    metadata = PngInfo()
    if request.prompt:
        metadata.add_text("prompt", request.prompt)
    metadata.add_text("model", request.model_id)
    if request.aspect_ratio is not None:
        metadata.add_text("aspect_ratio", request.aspect_ratio)
    if request.temperature is not None:
        metadata.add_text("temperature", str(request.temperature))
    if request.image_size is not None:
        metadata.add_text("image_size", request.image_size)
    if request.thinking_level is not None:
        metadata.add_text("thinking_level", request.thinking_level)
    if request.google_search:
        metadata.add_text("google_search", "true")
    if request.transparent:
        metadata.add_text("background", "transparent")
    if request.svg:
        metadata.add_text("svg_preview", "true")
    if request.mask is not None:
        metadata.add_text("mask_edit", "true")
    if request.upscale:
        metadata.add_text("upscale", "true")
    return metadata


def _encode_png(pil_image: Image.Image, filename: Path, request: ImageRequest) -> None:
    pil_image.save(filename, pnginfo=png_metadata(request))


def _encode_webp(pil_image: Image.Image, filename: Path, request: ImageRequest) -> None:
    pil_image.save(filename, format='WEBP')


def _encode_jpeg(pil_image: Image.Image, filename: Path, request: ImageRequest) -> None:
    # JPEG carries no PNG-style text metadata and no alpha channel.
    if pil_image.mode not in ('RGB', 'L'):
        pil_image = pil_image.convert('RGB')
    pil_image.save(filename, format='JPEG', quality=JPEG_QUALITY)


# Output format -> (file extension, encoder). The one place to add a format;
# only PNG carries the request's metadata.
# 'jpeg' is produced by converting the returned image locally: the SDK rejects
# ImageConfig.image_output_options (native JPEG output) outside Gemini
# Enterprise Agent Platform mode, so it is unavailable with an API key
# (verified December 2026).
_FORMATS = {
    'png': ('png', _encode_png),
    'webp': ('webp', _encode_webp),
    'jpeg': ('jpg', _encode_jpeg),
}
OUTPUT_FORMATS = list(_FORMATS)


def save_image(
    pil_image: Image.Image, filename: Path, output_format: str, request: ImageRequest
) -> None:
    """Encode a PIL image as output_format (a key of OUTPUT_FORMATS)."""
    _FORMATS[output_format][1](pil_image, filename, request)


def _save_raster(
    image_bytes: bytes, mime_type: str, stem: str, output_path: Path, request: ImageRequest
) -> Path:
    """Write one returned raster image as request.output_format; return its path."""
    if request.output_format == 'jpeg' and mime_type.startswith(JPEG_MIME_TYPE):
        # The model already returned JPEG bytes: write them unchanged
        # instead of re-encoding through Pillow.
        filename = output_path / f"{stem}.{_FORMATS['jpeg'][0]}"
        filename.write_bytes(image_bytes)
        return filename
    with Image.open(io.BytesIO(image_bytes)) as pil_image:
        # Never lose a generated image to an encoder limit.
        save_format = request.output_format
        if save_format == 'webp' and max(pil_image.size) > WEBP_MAX_DIMENSION:
            width, height = pil_image.size
            print(
                f"Warning: {width}x{height} exceeds WebP's "
                f"{WEBP_MAX_DIMENSION}-pixel limit; saving as PNG instead.",
                file=sys.stderr,
            )
            save_format = 'png'
        filename = output_path / f"{stem}.{_FORMATS[save_format][0]}"
        save_image(pil_image, filename, save_format, request)
    return filename


def save_response_parts(
    parts,
    request: ImageRequest,
    output_path: Path,
    timestamp: str,
    image_count: int,
    saved_files: list[Path],
) -> int:
    """Save every image in one response's parts, appending each path to saved_files.

    Paths are appended as they are written, so the caller still knows what
    was saved if a later part fails. image_count is the number of the last
    file written by earlier responses; the updated count is returned. With
    --svg a response holds the SVG followed by a flattened raster preview,
    and the pair shares one file number. A part that is not a readable image
    is skipped with a warning.
    """
    svg_awaiting_preview = False
    for part in parts or ():
        if getattr(part, 'thought', False):
            continue
        if part.text is not None:
            print(f"\nModel response: {part.text}")
            continue
        if part.inline_data is None:
            continue
        image_bytes = part.inline_data.data
        mime_type = part.inline_data.mime_type or ''
        if mime_type.startswith(SVG_MIME_TYPE):
            image_count += 1
            filename = output_path / f"gemini_{timestamp}_{image_count}.svg"
            filename.write_bytes(image_bytes)
            saved_files.append(filename)
            svg_awaiting_preview = True
            print(f"  Saved: {filename}")
            continue

        is_preview = svg_awaiting_preview
        number = image_count if is_preview else image_count + 1
        try:
            filename = _save_raster(
                image_bytes, mime_type, f"gemini_{timestamp}_{number}", output_path, request
            )
        except UnidentifiedImageError:
            print(
                f"Warning: skipped a returned part of type '{mime_type}' "
                "that is not a readable image.",
                file=sys.stderr,
            )
            continue

        if is_preview:
            svg_awaiting_preview = False
        else:
            image_count = number
            if request.svg:
                print(
                    "Warning: the model returned no SVG for this image, "
                    "only a raster image.",
                    file=sys.stderr,
                )
        saved_files.append(filename)
        print(f"  Saved: {filename}{' (SVG preview)' if is_preview else ''}")
    return image_count
