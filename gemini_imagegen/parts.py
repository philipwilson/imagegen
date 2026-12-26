"""Reads the input files of requests, and prepares them for sending."""

import io
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import cast

from PIL import Image, UnidentifiedImageError

from ._images import (
    EXIF_ORIENTATION,
    UNREADABLE_IMAGE,
    in_eight_bits,
    in_png_mode,
    open_image,
    upright,
)
from .errors import RequestError
from .formats import format_holding
from .inputs import PDF_SUFFIX, VIDEO_MIME_TYPES, ImageFile, Input, PdfFile, VideoFile, YouTubeVideo
from .request import ImageRequest, Request

__all__ = ["InputPart", "Role", "read_inputs"]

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
# The values of the EXIF orientation that swap width and height.
_ORIENTATIONS_ON_THE_SIDE = frozenset({5, 6, 7, 8})
# The brightest value, of 255, that does not count as white in a mask. The API refuses a
# mask without white, and reads 16-bit masks: it refused one that was 1000 of 65535
# throughout, and edited only the white part of another (verified December 2026).
_MASK_WHITE_ABOVE = 127
# Added to the error for a file that was assumed to be an image but is not one.
_ACCEPTED_INPUTS = (
    f" Inputs are images, PDFs ({PDF_SUFFIX}) and videos ({', '.join(VIDEO_MIME_TYPES)})"
)


class Role(Enum):
    """What an image is for in a mask edit."""

    BASE = "base"
    MASK = "mask"


@dataclass(frozen=True)
class InputPart:
    """An input as it is sent: either data, or the uri of a video that is not a file.

    role is None unless the part belongs to a mask edit.
    """

    mime_type: str
    data: bytes | None = None
    uri: str | None = None
    role: Role | None = None


def read_inputs(requests: Iterable[Request]) -> list[tuple[InputPart, ...]]:
    """Return the parts of each request, in the order they are sent.

    A file is read only once, so every request that uses it sends the same bytes.

    Raises RequestError if a file cannot be used, or if the images of a mask edit
    break a rule that the API enforces: the base image must be opaque, and the mask
    must be a PNG with the same pixel dimensions and some white in it. Pillow cannot
    read a HEIC or HEIF base image, so the API has to check its opacity and size.
    """
    files = _Files()
    return [tuple(_parts_of(request, files)) for request in requests]


def _parts_of(request: Request, files: "_Files") -> Iterator[InputPart]:
    inputs: tuple[Input, ...] = request.inputs
    if isinstance(request, ImageRequest) and request.mask_edit is not None:
        base, mask = request.mask_edit
        yield from files.mask_edit(base, mask)
        inputs = inputs[1:]
    for item in inputs:
        yield files.part(item)


class _Files:
    """Reads files, and keeps what it has read and prepared."""

    def __init__(self) -> None:
        self._bytes: dict[Path, bytes] = {}
        self._parts: dict[Input, InputPart] = {}
        self._mask_edits: dict[tuple[Path, Path], tuple[InputPart, InputPart]] = {}

    def part(self, item: Input) -> InputPart:
        if item not in self._parts:
            self._parts[item] = self._prepared(item)
        return self._parts[item]

    def mask_edit(self, base: Path, mask: Path) -> tuple[InputPart, InputPart]:
        """Return the base image and the mask of a mask edit."""
        if (base, mask) not in self._mask_edits:
            edited = replace(self.part(ImageFile(base)), role=Role.BASE)
            size = _checked_base_size(edited, base)
            data = self._read(mask, "mask")
            _check_mask(data, mask, size)
            self._mask_edits[base, mask] = edited, InputPart("image/png", data, role=Role.MASK)
        return self._mask_edits[base, mask]

    def _prepared(self, item: Input) -> InputPart:
        match item:
            case YouTubeVideo(url):
                return InputPart(_YOUTUBE_MIME_TYPE, uri=url)
            case PdfFile(path):
                return InputPart(_PDF_MIME_TYPE, self._read(path, "PDF"))
            case VideoFile(path, mime_type):
                return InputPart(mime_type, self._read(path, "video"))
            case ImageFile(path):
                return _image_part(self._read(path, "image"), path)

    def _read(self, path: Path, noun: str) -> bytes:
        """Return the file's bytes. noun describes the file in the error if that fails."""
        if path not in self._bytes:
            self._bytes[path] = _read(path, noun)
        return self._bytes[path]


def _image_part(data: bytes, path: Path) -> InputPart:
    """Return the part for an image, converted to PNG if the API cannot take it as it is."""
    mime_type = _passthrough_mime_type(data)
    if mime_type is not None:
        return InputPart(mime_type, data)
    with _decoded(data, path, "image", hint=_ACCEPTED_INPUTS) as image:
        return InputPart("image/png", _png_copy(image))


def _checked_base_size(base: InputPart, path: Path) -> tuple[int, int] | None:
    """Return the displayed size of a base image, after checking that it is opaque.

    The size is None for HEIC and HEIF files, which Pillow does not read. The
    Gemini API accepted one as the base image (verified December 2026).
    """
    if base.data is None or base.mime_type in _HEIF_MIME_TYPES.values():
        return None
    with _decoded(base.data, path, "image") as image:
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        # The API refused a 16-bit grey PNG that only marks a colour as transparent
        # (verified December 2026).
        if has_alpha and _extrema(in_eight_bits(image).convert("RGBA").getchannel("A"))[0] < 255:
            raise RequestError(
                f"The base image has transparent pixels, which mask editing does not accept: {path}"
            )
        return _displayed_size(image)


def _check_mask(data: bytes, path: Path, base_size: tuple[int, int] | None) -> None:
    """Raise RequestError if data cannot be the mask of a base image of this size, if known."""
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


def _brightest(mask: Image.Image) -> int:
    """Return the brightest shade in mask, as a value of 255."""
    if mask.mode == "I;16":
        # The upper 8 bits. Converting the whole mask first would take several times the
        # memory.
        _, highest = cast("tuple[int, int]", mask.getextrema())
        return highest >> 8
    return _extrema(mask.convert("L"))[1]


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
        with open_image(data) as image:
            yield image
    except RequestError:
        # Raised inside the block, and already in its final form.
        raise
    except UnidentifiedImageError as e:
        raise RequestError(f"Cannot read {noun} {path}: it is not an image.{hint}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {noun} {path}: {e}") from e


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
    if image.getexif().get(EXIF_ORIENTATION) in _ORIENTATIONS_ON_THE_SIDE:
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
