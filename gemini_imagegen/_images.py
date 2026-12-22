"""Pillow helpers shared by the modules that read and write images."""

import struct

from PIL import Image, ImageOps

__all__ = ["UNREADABLE_IMAGE", "in_png_mode", "upright"]

# Modes a PNG can hold. Images in any other mode are converted first.
_PNG_MODES = frozenset({"1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA"})

# EXIF tag for the display orientation; 1 means as stored.
_EXIF_ORIENTATION = 0x0112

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


def upright(image: Image.Image) -> Image.Image:
    """Return image rotated as its EXIF orientation says, or image itself if upright."""
    if image.getexif().get(_EXIF_ORIENTATION, 1) == 1:
        return image
    return ImageOps.exif_transpose(image) or image  # older Pillow versions' type hints allow None


def in_png_mode(image: Image.Image) -> Image.Image:
    """Return image in a mode a PNG can hold, converting it only if needed.

    Other colour spaces (CMYK, YCbCr, Lab) become RGB by Pillow's arithmetic,
    so their colours are approximate. The colour profile is dropped, because
    it describes the original colour space.
    """
    if image.mode in _PNG_MODES:
        return image
    copy = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    copy.info.pop("icc_profile", None)
    return copy
