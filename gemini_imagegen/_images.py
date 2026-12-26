"""Pillow helpers shared by the modules that read and write images."""

import io
import struct

from PIL import Image, ImageMath, ImageOps

__all__ = [
    "EXIF_ORIENTATION",
    "UNREADABLE_IMAGE",
    "in_eight_bits",
    "in_png_mode",
    "open_image",
    "upright",
]

# Modes a PNG can hold. Images in any other mode are converted first. Pillow 13 no
# longer writes mode I to a PNG.
_PNG_MODES = frozenset({"1", "L", "LA", "I;16", "P", "RGB", "RGBA"})

# How a PNG starts, and the kinds of chunk that hold a text entry.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_TEXT = (b"tEXt", b"zTXt", b"iTXt")

# EXIF tag for the display orientation; 1 means as stored.
EXIF_ORIENTATION = 0x0112

# What Pillow raises for data it cannot open or decode. Its decoders do not
# limit themselves to OSError: a broken PNG chunk raises SyntaxError, and a bad
# PPM header ValueError (Pillow 12, December 2026). The rest are raised for data
# that ends early or does not unpack, and for unsupported variants of a format.
# Rare formats can raise yet others (KeyError from IM, ZeroDivisionError from DDS).
# Those are bugs in Pillow and are not caught.
UNREADABLE_IMAGE = (
    OSError,
    SyntaxError,
    ValueError,
    EOFError,
    struct.error,
    NotImplementedError,
    Image.DecompressionBombError,
)


def open_image(data: bytes) -> Image.Image:
    """Open data as an image. Raises one of UNREADABLE_IMAGE if Pillow cannot."""
    return Image.open(io.BytesIO(_without_transparency_text(data)))


def _without_transparency_text(data: bytes) -> bytes:
    """Return a PNG without its text entries called transparency, and other data as it is.

    Pillow keeps text entries among an image's properties, where it would take this one for
    the colour that is transparent. It reads those after the pixels only once it decodes
    them, so they cannot be dropped from the opened image (Pillow 12, December 2026).
    """
    if not data.startswith(_PNG_SIGNATURE) or b"transparency" not in data:
        return data
    start = len(_PNG_SIGNATURE)
    kept = [data[:start]]
    while start + 8 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, start)
        end = start + 12 + length  # with the length, the kind and the checksum
        # Pillow accepts an entry that is a name alone, without the null after it.
        name = data[start + 8 : end - 4].split(b"\0", 1)[0] if kind in _PNG_TEXT else b""
        if name != b"transparency":
            kept.append(data[start:end])
        start = end
    return b"".join([*kept, data[start:]])


def upright(image: Image.Image) -> Image.Image:
    """Return image rotated as its EXIF orientation says, or image itself if upright."""
    if image.getexif().get(EXIF_ORIENTATION, 1) == 1:
        return image
    return ImageOps.exif_transpose(image) or image  # older Pillow versions' type hints allow None


def _is_deep_grey(image: Image.Image) -> bool:
    """Return whether image is grey with 16 bits for each pixel.

    Pillow has a mode for each byte order (I;16, I;16B), and opens some files, such as
    PGM, in the 32-bit mode I. A file with true 32-bit values has that mode too. Its
    values are taken as 16-bit ones, as Pillow 12 does when it writes them to a PNG.
    """
    return image.mode.startswith("I")


def in_png_mode(image: Image.Image) -> Image.Image:
    """Return image in a mode a PNG can hold, converting it only if needed.

    Other colour spaces (CMYK, YCbCr, Lab) become RGB by Pillow's arithmetic,
    so their colours are approximate. The colour profile is dropped, because
    it describes the original colour space.
    """
    if image.mode in _PNG_MODES:
        return image
    if _is_deep_grey(image):
        return image.convert("I").convert("I;16")
    copy = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    copy.info.pop("icc_profile", None)
    return copy


def in_eight_bits(image: Image.Image) -> Image.Image:
    """Return 16-bit grey as 8-bit grey, and any other image as it is.

    A colour marked as transparent becomes an alpha channel. Pillow's own conversion
    makes every value above 255 white, and ignores that mark (Pillow 11.0 to 13.0,
    December 2026).
    """
    if not _is_deep_grey(image):
        return image
    deep = image.convert("I")
    # Adding a half rounds to the nearest value.
    grey = deep.point(lambda value: value * (1 / 257) + 0.5).convert("L")
    marked = grey.info.pop("transparency", None)
    if isinstance(marked, int):
        opaque = ImageMath.lambda_eval(
            lambda images: images["convert"]((images["deep"] != marked) * 255, "L"), deep=deep
        )
        grey.putalpha(opaque)
    return grey
