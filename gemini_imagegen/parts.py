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
            return types.Part(inline_data=_image_blob(path))
        case PdfFile(path):
            blob = types.Blob(data=_read(path, "PDF"), mime_type=_PDF_MIME_TYPE)
            return types.Part(inline_data=blob)
        case VideoFile(path, mime_type):
            blob = types.Blob(data=_read(path, "video"), mime_type=mime_type)
            return types.Part(inline_data=blob)


def mask_edit_parts(base_path: Path, mask_path: Path) -> tuple[types.Part, types.Part]:
    """The base image and the mask of a mask edit, each labelled with its role.

    Raises RequestError if the pair breaks a rule the API enforces: the base
    image is opaque, and the mask is a PNG with the base image's pixel
    dimensions and some white in it.
    """
    base, base_size = _base_image_part(base_path)
    return base, _mask_part(mask_path, base_size)


def _base_image_part(path: Path) -> tuple[types.Part, tuple[int, int]]:
    """The image a mask edit changes, and its size as displayed, which its mask must have."""
    data = _read(path, "image")
    mime_type = _own_mime_type(data)
    if mime_type in _HEIF_MIME_TYPES.values():
        raise RequestError(
            f"The base image of a mask edit cannot be a HEIC or HEIF file: {path}. Its size "
            "cannot be read here to check the mask against; convert it to JPEG or PNG"
        )
    with _decoded(data, path, "image", hint=_ACCEPTED_INPUTS) as image:
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        if has_alpha and _extrema(image.convert("RGBA").getchannel("A"))[0] < 255:
            raise RequestError(
                f"The base image has transparent pixels, which mask editing does not accept: {path}"
            )
        size = _displayed_size(image)
        blob = types.Blob(data=data, mime_type=mime_type) if mime_type else _png_copy(image)
    return _labelled(blob, types.ImageReferenceType.BASE_IMAGE), size


def _mask_part(path: Path, base_size: tuple[int, int]) -> types.Part:
    """The mask of a mask edit on an image of base_size."""
    data = _read(path, "mask")
    with _decoded(data, path, "mask") as mask:
        if mask.format != "PNG":
            raise RequestError(f"The mask must be a PNG file, got {mask.format}: {path}")
        if mask.size != base_size:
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


@contextmanager
def _decoded(data: bytes, path: Path, noun: str, hint: str = "") -> Iterator[Image.Image]:
    """data opened as an image for the block.

    What Pillow raises, on opening it or inside the block, becomes a
    RequestError naming path; hint is added if data is no image at all.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            yield image
    except UnidentifiedImageError as e:
        raise RequestError(f"Cannot read {noun} {path}: it is not an image.{hint}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {noun} {path}: {e}") from e


def _image_blob(path: Path) -> types.Blob:
    """The file's own bytes, or a PNG copy if its format is not one sent as it is."""
    data = _read(path, "image")
    mime_type = _own_mime_type(data)
    if mime_type is not None:
        return types.Blob(data=data, mime_type=mime_type)
    with _decoded(data, path, "image", hint=_ACCEPTED_INPUTS) as image:
        return _png_copy(image)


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


def _png_copy(image: Image.Image) -> types.Blob:
    """image re-encoded as a PNG, for a format that is not sent as it is."""
    # The copy has no EXIF data, so it is turned the way the original is displayed.
    copy = ImageOps.exif_transpose(image)
    if copy.mode not in _PNG_MODES:
        copy = copy.convert("RGBA" if "A" in copy.getbands() else "RGB")
    buffer = io.BytesIO()
    copy.save(buffer, format="PNG")
    return types.Blob(data=buffer.getvalue(), mime_type="image/png")


def _extrema(band: Image.Image) -> tuple[float, float]:
    """(lowest, highest) pixel value of a single-band image."""
    lowest, highest = band.getextrema()
    # Pillow returns a pair per band; with one band, the pair itself.
    assert isinstance(lowest, (int, float))
    assert isinstance(highest, (int, float))
    return lowest, highest
