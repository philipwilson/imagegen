"""Saving what the model returned: SVG, JPEG passthrough, and encoded rasters."""

import io
import sys
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .request import ImageRequest

# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
WEBP_MAX_DIMENSION = 16383
SVG_MIME_TYPE = 'image/svg+xml'
JPEG_MIME_TYPE = 'image/jpeg'
# Quality for locally converted JPEG output; Google's documented examples use 90.
JPEG_QUALITY = 90
# File extension per output format.
OUTPUT_EXTENSIONS = {'png': 'png', 'webp': 'webp', 'jpeg': 'jpg'}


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


def save_image(
    pil_image: Image.Image, filename: Path, output_format: str, request: ImageRequest
) -> None:
    """Encode a PIL image as output_format; only PNG carries the request's metadata."""
    if output_format == 'png':
        pil_image.save(filename, pnginfo=png_metadata(request))
    elif output_format == 'webp':
        pil_image.save(filename, format='WEBP')
    else:
        # JPEG carries no PNG-style text metadata and no alpha channel.
        if pil_image.mode not in ('RGB', 'L'):
            pil_image = pil_image.convert('RGB')
        pil_image.save(filename, format='JPEG', quality=JPEG_QUALITY)


def _save_raster(
    image_bytes: bytes, mime_type: str, stem: str, output_path: Path, request: ImageRequest
) -> Path:
    """Write one returned raster image as request.output_format; return its path."""
    if request.output_format == 'jpeg' and mime_type.startswith(JPEG_MIME_TYPE):
        # The model already returned JPEG bytes: write them unchanged
        # instead of re-encoding through Pillow.
        filename = output_path / f"{stem}.{OUTPUT_EXTENSIONS['jpeg']}"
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
        filename = output_path / f"{stem}.{OUTPUT_EXTENSIONS[save_format]}"
        save_image(pil_image, filename, save_format, request)
    return filename


def save_response_parts(
    parts, request: ImageRequest, output_path: Path, timestamp: str, image_count: int
) -> tuple[list[Path], int]:
    """Save every image in one response's parts.

    image_count is the number of the last file written by earlier responses;
    the updated count is returned with the saved paths. With --svg a response
    holds the SVG followed by a flattened raster preview, and the pair shares
    one file number.
    """
    saved_files: list[Path] = []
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
        if is_preview:
            svg_awaiting_preview = False
        else:
            image_count += 1
            if request.svg:
                print(
                    "Warning: the model returned no SVG for this image, "
                    "only a raster image.",
                    file=sys.stderr,
                )

        filename = _save_raster(
            image_bytes, mime_type, f"gemini_{timestamp}_{image_count}", output_path, request
        )
        saved_files.append(filename)
        print(f"  Saved: {filename}{' (SVG preview)' if is_preview else ''}")
    return saved_files, image_count
