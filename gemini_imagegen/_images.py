"""What this package knows about Pillow that more than one module needs."""

import struct

from PIL import Image, ImageOps

__all__ = ["UNREADABLE_IMAGE", "upright"]

# The EXIF tag saying how a photo is to be turned for display; 1 is as stored.
_EXIF_ORIENTATION = 0x0112

# What Pillow raises for data it cannot open or decode as an image. Its
# decoders report a damaged file in more ways than OSError: a broken PNG chunk
# is a SyntaxError and a bad PPM header a ValueError (both seen with Pillow 12,
# December 2026); the other two are what its readers raise for data that ends
# early or does not unpack, and for a variant of a format they do not support.
# Damage to a file in one of its rarer formats can still surface as something
# else (a KeyError from IM, a ZeroDivisionError from DDS); those are left to
# show as the bugs in Pillow they are.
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
    """image turned the way its EXIF orientation says to display it.

    For a copy that is to carry no EXIF data. An image stored the way it is
    displayed is returned as it is, not copied.
    """
    if image.getexif().get(_EXIF_ORIENTATION, 1) == 1:
        return image
    return ImageOps.exif_transpose(image) or image  # older Pillow declares it may give None
