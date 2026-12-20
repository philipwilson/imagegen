"""What this package knows about Pillow that more than one module needs."""

import struct

from PIL import Image

__all__ = ["UNREADABLE_IMAGE"]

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
