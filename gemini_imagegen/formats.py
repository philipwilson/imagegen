"""The output formats: what each can hold and how an image is encoded in it.

Nothing here decides what happens to a returned image, or reads or writes a
file: output.py does.
"""

import io
from collections.abc import Callable, Mapping
from typing import NamedTuple

from PIL import Image
from PIL.PngImagePlugin import PngInfo

__all__ = [
    "FALLBACK_FORMAT",
    "OUTPUT_FORMATS",
    "Format",
    "carries_metadata",
    "format_named",
    "format_of",
    "media_type",
    "stores_alpha",
]

# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
_WEBP_MAX_SIDE = 16383
# Quality for locally converted JPEG output; Google's documented examples use 90.
_JPEG_QUALITY = 90
# WebP output is lossy, at the quality Pillow uses when none is given.
_WEBP_QUALITY = 80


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


def _marks_a_colour_transparent(image: Image.Image) -> bool:
    """Whether image has transparency without an alpha channel.

    A PNG can mark one colour of an RGB or grey image, or entries of a
    palette, as transparent. Pillow's PNG writer keeps the mark; its WebP and
    JPEG writers drop it, and what was transparent comes out in that colour.
    """
    return "transparency" in image.info


def _encode_webp(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    icc_profile = image.info.get("icc_profile")
    if _marks_a_colour_transparent(image):
        image = image.convert("RGBA")
    return _saved(image, "WEBP", icc_profile=icc_profile, quality=_WEBP_QUALITY)


def _encode_jpeg(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    icc_profile = image.info.get("icc_profile")
    if image.mode not in ("RGB", "L") or _marks_a_colour_transparent(image):
        # JPEG has no alpha channel, so what is transparent is shown on white.
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    return _saved(image, "JPEG", icc_profile=icc_profile, quality=_JPEG_QUALITY)


class Format(NamedTuple):
    """Everything this package knows about one output format."""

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
# converted when it has to be: see output.py.
_FORMATS = {
    known.name: known
    for known in (
        Format("png", "png", "image/png", _encode_png, embeds_metadata=True),
        Format("webp", "webp", "image/webp", _encode_webp, max_side=_WEBP_MAX_SIDE),
        Format("jpeg", "jpg", "image/jpeg", _encode_jpeg, has_alpha=False),
    )
}
OUTPUT_FORMATS = tuple(_FORMATS)
_BY_MIME_TYPE = {known.mime_type: known for known in _FORMATS.values()}
# What an image is converted to when the format asked for cannot hold it, or
# when none was asked for and it came in a format not in the table: this one
# has no side limit and loses nothing.
FALLBACK_FORMAT = _FORMATS["png"]


def media_type(mime_type: str) -> str:
    """The type itself, without parameters and in lower case: 'image/png' of 'Image/PNG; x=1'."""
    return mime_type.partition(";")[0].strip().lower()


def stores_alpha(output_format: str) -> bool:
    """Whether output_format (one of OUTPUT_FORMATS) can hold a transparent image."""
    return _FORMATS[output_format].has_alpha


def carries_metadata(output_format: str) -> bool:
    """Whether files in output_format (one of OUTPUT_FORMATS) record the request's options."""
    return _FORMATS[output_format].embeds_metadata


def format_named(output_format: str) -> Format:
    """The format asked for as output_format (one of OUTPUT_FORMATS)."""
    return _FORMATS[output_format]


def format_of(mime_type: str) -> Format | None:
    """The format of data the API calls mime_type, or None if it is not in the table."""
    return _BY_MIME_TYPE.get(media_type(mime_type))
