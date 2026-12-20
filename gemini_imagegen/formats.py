"""The output formats: what each can hold, and a returned image as a file in one."""

import io
import logging
from collections.abc import Callable, Mapping
from typing import NamedTuple

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ._images import UNREADABLE_IMAGE

__all__ = ["OUTPUT_FORMATS", "carries_metadata", "file_for", "media_type", "stores_alpha"]

log = logging.getLogger(__name__)

# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
_WEBP_MAX_SIDE = 16383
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
# converted when it has to be: see file_for().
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


def media_type(mime_type: str) -> str:
    """The type itself, without parameters and in lower case: 'image/png' of 'Image/PNG; x=1'."""
    return mime_type.partition(";")[0].strip().lower()


def stores_alpha(output_format: str) -> bool:
    """Whether output_format (one of OUTPUT_FORMATS) can hold a transparent image."""
    return _FORMATS[output_format].has_alpha


def carries_metadata(output_format: str) -> bool:
    """Whether files in output_format (one of OUTPUT_FORMATS) record the request's options."""
    return _FORMATS[output_format].embeds_metadata


def file_for(
    data: bytes, mime_type: str, output_format: str | None, metadata: Mapping[str, str]
) -> tuple[str, bytes] | None:
    """One returned raster image as it is to be saved: (file extension, bytes).

    output_format is one of OUTPUT_FORMATS, or None for the image as it came.
    The bytes are kept as they came if no format was asked for, or if the
    one asked for is the one they are in and has nothing to add to them.
    Otherwise they are converted, to the format asked for or, for an image
    in a format not in the table, to the fallback format; a format that
    records the request's options is given metadata to record.

    Nothing the model returned is lost to a conversion: an image that
    cannot be converted is kept as it came, with a warning. Only data that
    is neither in a format in the table nor readable as an image is
    dropped, also with a warning; the result is then None.
    """
    returned = _BY_MIME_TYPE.get(media_type(mime_type))
    asked = None if output_format is None else _FORMATS[output_format]
    if returned is not None and (
        asked is None or (asked is returned and not asked.embeds_metadata)
    ):
        return returned.extension, data
    try:
        return _converted(data, asked or _FALLBACK_FORMAT, metadata)
    except UNREADABLE_IMAGE as e:
        if returned is None:
            log.warning(
                "Skipped a returned part of type '%s' that is not a readable image.", mime_type
            )
            return None
        log.warning("A returned image could not be converted (%s); saving it as it came.", e)
        return returned.extension, data


def _converted(data: bytes, target: _Format, metadata: Mapping[str, str]) -> tuple[str, bytes]:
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
        return target.extension, target.encode(image, metadata)
