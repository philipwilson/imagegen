"""Reads the input files and converts them to request parts."""

import io
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from google.genai import types
from PIL import Image, UnidentifiedImageError

from ._images import UNREADABLE_IMAGE, in_eight_bits, in_png_mode, upright
from .errors import RequestError
from .formats import format_holding
from .inputs import PDF_SUFFIX, VIDEO_MIME_TYPES, ImageFile, Input, PdfFile, VideoFile, YouTubeVideo

__all__ = ["Reader", "input_part", "mask_edit_parts", "reading_once"]

# Returns a file's bytes. The second argument describes the file in the RequestError
# raised if it cannot be read.
Reader = Callable[[Path, str], bytes]

_YOUTUBE_MIME_TYPE = "video/mp4"
_PDF_MIME_TYPE = "application/pdf"
# PNG, JPEG and WebP files are sent unchanged, because re-encoding would lose the
# EXIF orientation and the original compression. The Gemini API accepted all three,
# and showed the model a rotated JPEG the right way up. A camera's MPO file, a JPEG
# holding several pictures, is sent as a JPEG; the API read the first picture (all
# verified December 2026). The format is detected from the first bytes, without
# opening the image. So Pillow's size limits do not apply, and a damaged file is left
# for the API to reject.
#
# HEIF photos, the iPhone's format, are sent unchanged too: the Gemini API reads
# them (image/heic verified December 2026) and Pillow does not. They are recognised
# by the brand in the file's header.
#
# Any other image that Pillow can read is converted to PNG.
_HEIF_MIME_TYPES = {
    b"heic": "image/heic",
    b"heix": "image/heic",
    b"mif1": "image/heif",
    b"msf1": "image/heif",
}
# The EXIF orientation tag, and its values that swap width and height.
_EXIF_ORIENTATION = 0x0112
_ORIENTATIONS_ON_THE_SIDE = frozenset({5, 6, 7, 8})
# The brightest value, of 255, that does not count as white in a mask. The API refuses a
# mask without white, and reads 16-bit masks: it refused one that was 1000 of 65535
# throughout, and edited only the white part of another (verified December 2026).
_MASK_WHITE_ABOVE = 127
# Added to the error for a file that was assumed to be an image but is not one.
_ACCEPTED_INPUTS = (
    f" Inputs are images, PDFs ({PDF_SUFFIX}) and videos ({', '.join(VIDEO_MIME_TYPES)})"
)


def reading_once() -> Reader:
    """Return a reader that reads each file only once.

    Requests that share it send the same bytes for a file, however they use it.
    """
    held: dict[Path, bytes] = {}

    def read(path: Path, noun: str) -> bytes:
        if path not in held:
            held[path] = _read(path, noun)
        return held[path]

    return read


def input_part(item: Input, read: Reader | None = None) -> types.Part:
    """Return item as a request part. Raises RequestError if it cannot be used.

    read defaults to reading the file directly.
    """
    read = read or _read
    match item:
        case YouTubeVideo(url):
            file_data = types.FileData(file_uri=url, mime_type=_YOUTUBE_MIME_TYPE)
            return types.Part(file_data=file_data)
        case ImageFile(path):
            data, mime_type = _sent_image(path, read)
        case PdfFile(path):
            data, mime_type = read(path, "PDF"), _PDF_MIME_TYPE
        case VideoFile(path, mime_type):
            data = read(path, "video")
    return types.Part(inline_data=types.Blob(data=data, mime_type=mime_type))


def mask_edit_parts(
    base_path: Path, mask_path: Path, read: Reader | None = None
) -> tuple[types.Part, types.Part]:
    """Return the base image and mask of a mask edit, each labelled with its role.

    Raises RequestError if the pair breaks a rule that the API enforces: the base
    image must be opaque, and the mask must be a PNG with the same pixel
    dimensions and some white in it. Pillow cannot read a HEIC or HEIF base
    image, so the API has to check its opacity and size. read is as for
    input_part().
    """
    read = read or _read
    base, base_size = _base_image_part(base_path, read)
    return base, _mask_part(mask_path, base_size, read)


def _base_image_part(path: Path, read: Reader) -> tuple[types.Part, tuple[int, int] | None]:
    """Return the base image as a part, with its displayed size.

    The size is None for HEIC and HEIF files, which Pillow does not read. The
    Gemini API accepted one as the base image (verified December 2026).
    """
    data, mime_type = _sent_image(path, read)
    size = None
    if mime_type not in _HEIF_MIME_TYPES.values():
        with _decoded(data, path, "image") as image:
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            # The API refused a 16-bit grey PNG that only marks a colour as transparent
            # (verified December 2026).
            if (
                has_alpha
                and _extrema(in_eight_bits(image).convert("RGBA").getchannel("A"))[0] < 255
            ):
                raise RequestError(
                    "The base image has transparent pixels, which mask editing does not "
                    f"accept: {path}"
                )
            size = _displayed_size(image)
    blob = types.Blob(data=data, mime_type=mime_type)
    return _labelled(blob, types.ImageReferenceType.BASE_IMAGE), size


def _mask_part(path: Path, base_size: tuple[int, int] | None, read: Reader) -> types.Part:
    """Return the mask as a part, after checking its size against base_size, if known."""
    data = read(path, "mask")
    with _decoded(data, path, "mask") as mask:
        if mask.format != "PNG":
            raise RequestError(f"The mask must be a PNG file, got {mask.format}: {path}")
        if base_size is not None and mask.size != base_size:
            raise RequestError(
                f"The mask is {mask.width}x{mask.height} but the base image is "
                f"{base_size[0]}x{base_size[1]}; they must match exactly"
            )
        if _brightest(mask) <= _MASK_WHITE_ABOVE:
            raise RequestError("The mask has no white pixels; white marks the area to edit")
    blob = types.Blob(data=data, mime_type="image/png")
    return _labelled(blob, types.ImageReferenceType.MASK)


def _brightest(mask: Image.Image) -> int:
    """Return the brightest shade in mask, as a value of 255."""
    if mask.mode == "I;16":
        # The upper 8 bits. Converting the whole mask first would take several times the
        # memory.
        _, highest = cast("tuple[int, int]", mask.getextrema())
        return highest >> 8
    return _extrema(mask.convert("L"))[1]


def _labelled(blob: types.Blob, role: types.ImageReferenceType) -> types.Part:
    return types.Part(inline_data=blob, image_metadata=types.ImageMetadata(reference_type=role))


def _read(path: Path, noun: str) -> bytes:
    """Return the file's bytes. noun describes the file in the error if that fails."""
    try:
        return path.read_bytes()
    except FileNotFoundError as e:
        raise RequestError(f"{noun[0].upper()}{noun[1:]} not found: {path}") from e
    except OSError as e:
        raise RequestError(f"Cannot read {noun} {path}: {e.strerror or e}") from e
    except ValueError as e:  # an impossible path, such as one with a null character
        raise RequestError(f"Cannot read {noun} {path!r}: {e}") from e


@contextmanager
def _decoded(data: bytes, path: Path, noun: str, hint: str = "") -> Iterator[Image.Image]:
    """Open data as an image, and turn Pillow's errors into RequestErrors.

    This includes errors raised inside the block. hint is added to the message if
    data is not an image.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            yield image
    except RequestError:
        # Raised inside the block, and already in its final form.
        raise
    except UnidentifiedImageError as e:
        raise RequestError(f"Cannot read {noun} {path}: it is not an image.{hint}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {noun} {path}: {e}") from e


def _sent_image(path: Path, read: Reader) -> tuple[bytes, str]:
    """Return the (bytes, MIME type) to send for an image, converted to PNG if necessary."""
    data = read(path, "image")
    mime_type = _passthrough_mime_type(data)
    if mime_type is not None:
        return data, mime_type
    with _decoded(data, path, "image", hint=_ACCEPTED_INPUTS) as image:
        return _png_copy(image), "image/png"


def _passthrough_mime_type(data: bytes) -> str | None:
    """Return the MIME type of data if it can be sent unchanged, else None."""
    known = format_holding(data)
    if known is not None:
        return known.input_mime_type
    if data[4:8] == b"ftyp":
        return _HEIF_MIME_TYPES.get(data[8:12])
    return None


def _displayed_size(image: Image.Image) -> tuple[int, int]:
    """Return (width, height) as displayed, which is how the API sees the image."""
    if image.getexif().get(_EXIF_ORIENTATION) in _ORIENTATIONS_ON_THE_SIDE:
        return image.height, image.width
    return image.size


def _png_copy(image: Image.Image) -> bytes:
    # The copy has no EXIF data, so rotate the pixels instead.
    copy = in_png_mode(upright(image))
    buffer = io.BytesIO()
    copy.save(buffer, format="PNG")
    return buffer.getvalue()


def _extrema(band: Image.Image) -> tuple[int, int]:
    """Return the (lowest, highest) pixel value of an 8-bit single-band image."""
    present = [value for value, count in enumerate(band.histogram()) if count]
    return present[0], present[-1]
