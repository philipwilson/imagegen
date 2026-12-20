"""The inputs as they are sent: each file read once, into the part the request carries."""

import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from google.genai import types
from PIL import Image, ImageOps, UnidentifiedImageError

from ._images import UNREADABLE_IMAGE
from .errors import RequestError
from .inputs import PDF_SUFFIX, VIDEO_MIME_TYPES, ImageFile, Input, PdfFile, VideoFile, YouTubeVideo

__all__ = ["input_part", "mask_edit_parts"]

_YOUTUBE_MIME_TYPE = "video/mp4"
_PDF_MIME_TYPE = "application/pdf"
# PNG, JPEG and WebP images are sent as the file's own bytes, which keeps what
# re-encoding loses: the EXIF orientation of a phone photo, and the
# compression. The Gemini API accepted them and showed the model a rotated
# JPEG the way it is displayed. A camera's MPO file, a JPEG holding several
# pictures, starts as a JPEG does and is sent as one; the API read the first
# picture (all verified December 2026). Any other image Pillow can read is
# converted to PNG.
#
# Each is known by how the file starts and is not opened, so no limit of
# Pillow's is put on a file that is sent untouched; what is wrong with one is
# for the API to say.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"
# HEIF photos, the iPhone's format, are also sent as they are: the Gemini API
# reads them (image/heic verified December 2026) and Pillow does not. They are
# known by the brand in the file's header.
_HEIF_MIME_TYPES = {
    b"heic": "image/heic",
    b"heix": "image/heic",
    b"mif1": "image/heif",
    b"msf1": "image/heif",
}
# The modes Pillow can write to a PNG file.
_PNG_MODES = frozenset({"1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA"})
# The EXIF tag saying how a photo is to be turned for display, and its values
# that turn it on its side, swapping width and height.
_EXIF_ORIENTATION = 0x0112
_ORIENTATIONS_ON_THE_SIDE = frozenset({5, 6, 7, 8})
# A mask pixel brighter than this counts as white.
_MASK_WHITE_ABOVE = 127
# Said of a file taken for an image, by its name, that turns out not to be one.
_ACCEPTED_INPUTS = (
    f" Inputs are images, PDFs ({PDF_SUFFIX}) and videos ({', '.join(VIDEO_MIME_TYPES)})"
)


def input_part(item: Input) -> types.Part:
    """item as it is sent, its file read once. Raises RequestError if it cannot be used."""
    match item:
        case YouTubeVideo(url):
            file_data = types.FileData(file_uri=url, mime_type=_YOUTUBE_MIME_TYPE)
            return types.Part(file_data=file_data)
        case ImageFile(path):
            data, mime_type = _sent_image(path)
        case PdfFile(path):
            data, mime_type = _read(path, "PDF"), _PDF_MIME_TYPE
        case VideoFile(path, mime_type):
            data = _read(path, "video")
    return types.Part(inline_data=types.Blob(data=data, mime_type=mime_type))


def mask_edit_parts(base_path: Path, mask_path: Path) -> tuple[types.Part, types.Part]:
    """The base image and the mask of a mask edit, each labelled with its role.

    Raises RequestError if the pair breaks a rule the API enforces: the base
    image is opaque, and the mask is a PNG with the base image's pixel
    dimensions and some white in it. A HEIC or HEIF base image cannot be
    opened here, so what the mask is checked against is left to the API.
    """
    base, base_size = _base_image_part(base_path)
    return base, _mask_part(mask_path, base_size)


def _base_image_part(path: Path) -> tuple[types.Part, tuple[int, int] | None]:
    """The image a mask edit changes, and its size as displayed, which its mask must have.

    The size is None for a HEIC or HEIF photo, which Pillow does not read: the
    Gemini API took one as the base image (verified December 2026) and makes
    the checks itself.
    """
    data, mime_type = _sent_image(path)
    size = None
    if mime_type not in _HEIF_MIME_TYPES.values():
        with _decoded(data, path, "image") as image:
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            if has_alpha and _extrema(image.convert("RGBA").getchannel("A"))[0] < 255:
                raise RequestError(
                    "The base image has transparent pixels, which mask editing does not "
                    f"accept: {path}"
                )
            size = _displayed_size(image)
    blob = types.Blob(data=data, mime_type=mime_type)
    return _labelled(blob, types.ImageReferenceType.BASE_IMAGE), size


def _mask_part(path: Path, base_size: tuple[int, int] | None) -> types.Part:
    """The mask of a mask edit on an image of base_size, if that is known."""
    data = _read(path, "mask")
    with _decoded(data, path, "mask") as mask:
        if mask.format != "PNG":
            raise RequestError(f"The mask must be a PNG file, got {mask.format}: {path}")
        if base_size is not None and mask.size != base_size:
            raise RequestError(
                f"The mask is {mask.width}x{mask.height} but the base image is "
                f"{base_size[0]}x{base_size[1]}; they must match exactly"
            )
        _, brightest = _extrema(mask.convert("L"))
        if brightest <= _MASK_WHITE_ABOVE:
            raise RequestError("The mask has no white pixels; white marks the area to edit")
    blob = types.Blob(data=data, mime_type="image/png")
    return _labelled(blob, types.ImageReferenceType.MASK)


def _labelled(blob: types.Blob, role: types.ImageReferenceType) -> types.Part:
    return types.Part(inline_data=blob, image_metadata=types.ImageMetadata(reference_type=role))


def _read(path: Path, noun: str) -> bytes:
    """The file's bytes; noun says what the file is in the error if there are none."""
    try:
        return path.read_bytes()
    except FileNotFoundError as e:
        raise RequestError(f"{noun[0].upper()}{noun[1:]} not found: {path}") from e
    except OSError as e:
        raise RequestError(f"Cannot read {noun} {path}: {e.strerror or e}") from e
    except ValueError as e:  # a path no file can have, such as one with a null in it
        raise RequestError(f"Cannot read {noun} {path!r}: {e}") from e


@contextmanager
def _decoded(data: bytes, path: Path, noun: str, hint: str = "") -> Iterator[Image.Image]:
    """data opened as an image for the block.

    What Pillow raises, on opening it or inside the block, becomes a
    RequestError naming path; hint is added if data is no image at all.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            yield image
    except RequestError:
        # Raised by the block itself, about an image that was read.
        raise
    except UnidentifiedImageError as e:
        raise RequestError(f"Cannot read {noun} {path}: it is not an image.{hint}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {noun} {path}: {e}") from e


def _sent_image(path: Path) -> tuple[bytes, str]:
    """(bytes, MIME type) an image file is sent as: its own, or a PNG copy's.

    The copy is for a format that is not sent as it is.
    """
    data = _read(path, "image")
    mime_type = _own_mime_type(data)
    if mime_type is not None:
        return data, mime_type
    with _decoded(data, path, "image", hint=_ACCEPTED_INPUTS) as image:
        return _png_copy(image), "image/png"


def _own_mime_type(data: bytes) -> str | None:
    """The MIME type of a file that is sent as it is, going by how it starts; else None."""
    if data.startswith(_PNG_SIGNATURE):
        return "image/png"
    if data.startswith(_JPEG_SIGNATURE):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:8] == b"ftyp":
        return _HEIF_MIME_TYPES.get(data[8:12])
    return None


def _displayed_size(image: Image.Image) -> tuple[int, int]:
    """(width, height) of image as it is displayed, which is how the API sees it."""
    if image.getexif().get(_EXIF_ORIENTATION) in _ORIENTATIONS_ON_THE_SIDE:
        return image.height, image.width
    return image.size


def _png_copy(image: Image.Image) -> bytes:
    """image re-encoded as a PNG, for a format that is not sent as it is."""
    # The copy has no EXIF data, so it is turned the way the original is displayed.
    copy = ImageOps.exif_transpose(image) or image  # older Pillow declares it may give None
    if copy.mode not in _PNG_MODES:
        copy = copy.convert("RGBA" if "A" in copy.getbands() else "RGB")
    buffer = io.BytesIO()
    copy.save(buffer, format="PNG")
    return buffer.getvalue()


def _extrema(band: Image.Image) -> tuple[int, int]:
    """(lowest, highest) pixel value of an 8-bit single-band image."""
    present = [value for value, count in enumerate(band.histogram()) if count]
    return present[0], present[-1]
