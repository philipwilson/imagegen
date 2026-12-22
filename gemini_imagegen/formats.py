"""The output formats: their properties and encoders. output.py chooses between them."""

import io
from collections.abc import Callable, Mapping
from typing import NamedTuple

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ._images import in_eight_bits

__all__ = [
    "FALLBACK_FORMAT",
    "OUTPUT_FORMATS",
    "Format",
    "carries_metadata",
    "format_holding",
    "format_named",
    "media_type",
    "stores_alpha",
]

# The longest side WebP can encode. 8K panoramic output from nb3 exceeds it (8:1
# at 8K is about 23000 px wide).
_WEBP_MAX_SIDE = 16383
# The quality used in Google's documented examples.
_JPEG_QUALITY = 90
# Pillow's default quality for WebP.
_WEBP_QUALITY = 80


def _saved(image: Image.Image, image_format: str, **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()


# Every encoder keeps the colour profile. Pillow's PNG writer does so by itself,
# but its WebP and JPEG writers need it as an argument.
def _encode_png(image: Image.Image, metadata: Mapping[str, str]) -> bytes:
    pnginfo = PngInfo()
    for key, value in metadata.items():
        pnginfo.add_text(key, value)
    return _saved(image, "PNG", pnginfo=pnginfo)


def _marks_a_colour_transparent(image: Image.Image) -> bool:
    """Return whether image has transparency but no alpha channel.

    A PNG can mark one colour, or some palette entries, as transparent. Pillow's
    PNG writer keeps that. Its WebP and JPEG writers drop it, which would make
    those pixels opaque.
    """
    return "transparency" in image.info


def _encode_webp(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    icc_profile = image.info.get("icc_profile")
    image = in_eight_bits(image)
    if _marks_a_colour_transparent(image):
        image = image.convert("RGBA")
    return _saved(image, "WEBP", icc_profile=icc_profile, quality=_WEBP_QUALITY)


def _encode_jpeg(image: Image.Image, _metadata: Mapping[str, str]) -> bytes:
    icc_profile = image.info.get("icc_profile")
    image = in_eight_bits(image)
    if image.mode not in ("RGB", "L") or _marks_a_colour_transparent(image):
        # JPEG has no alpha channel, so put the image on a white background.
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    return _saved(image, "JPEG", icc_profile=icc_profile, quality=_JPEG_QUALITY)


def _starts(signature: bytes) -> Callable[[bytes], bool]:
    return lambda data: data.startswith(signature)


def _is_webp(data: bytes) -> bool:
    return data[:4] == b"RIFF" and data[8:12] == b"WEBP"


class Format(NamedTuple):
    """Everything this package knows about one output format."""

    name: str  # the name users choose it by
    extension: str
    encode: Callable[[Image.Image, Mapping[str, str]], bytes]
    holds: Callable[[bytes], bool]  # whether data has its signature
    # The MIME type for sending an input in this format unchanged, or None to convert
    # it to PNG first. It is set for each format, so that adding an output format does
    # not start sending files in it.
    input_mime_type: str | None = None
    has_alpha: bool = True  # can store transparency
    max_side: int | None = None  # in pixels; None if unlimited
    embeds_metadata: bool = False  # the encoder stores the request's options


# The only place that lists the output formats.
#
# Images are converted locally because the API cannot do it with an API key: the
# SDK rejects ImageConfig.image_output_options outside Gemini Enterprise Agent
# Platform mode (verified December 2026).
#
# By default every model returns a JPEG, except that nb3 returns a PNG for a
# transparent background. Both carry Google's Content Credentials, a C2PA
# manifest (verified December 2026). Any change to the file loses them, so
# output.py converts an image only when it has to.
_FORMATS = {
    known.name: known
    for known in (
        Format(
            "png",
            "png",
            _encode_png,
            _starts(b"\x89PNG\r\n\x1a\n"),
            "image/png",
            embeds_metadata=True,
        ),
        Format("webp", "webp", _encode_webp, _is_webp, "image/webp", max_side=_WEBP_MAX_SIDE),
        Format(
            "jpeg", "jpg", _encode_jpeg, _starts(b"\xff\xd8\xff"), "image/jpeg", has_alpha=False
        ),
    )
}
OUTPUT_FORMATS = tuple(_FORMATS)
# Used when the requested format cannot hold the image, or when none was requested
# and the image came in a format not listed above. PNG is lossless and has no
# size limit.
FALLBACK_FORMAT = _FORMATS["png"]


def media_type(mime_type: str) -> str:
    """Return mime_type in lower case without parameters: 'Image/PNG; x=1' -> 'image/png'."""
    return mime_type.partition(";")[0].strip().lower()


def stores_alpha(output_format: str) -> bool:
    """Return whether output_format can store transparency."""
    return _FORMATS[output_format].has_alpha


def carries_metadata(output_format: str) -> bool:
    """Return whether files in output_format record the request's options."""
    return _FORMATS[output_format].embeds_metadata


def format_named(output_format: str) -> Format:
    """Return the Format named output_format, one of OUTPUT_FORMATS."""
    return _FORMATS[output_format]


def format_holding(data: bytes) -> Format | None:
    """Return the format of data according to its signature, or None if unknown.

    The API's MIME type is not used, so a file's extension always matches its
    contents. Only the first bytes are checked: the rest can still be damaged.
    """
    return next((known for known in _FORMATS.values() if known.holds(data)), None)
