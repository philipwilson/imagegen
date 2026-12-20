"""What this package knows about Pillow that more than one module needs."""

from PIL import Image

__all__ = ["UNREADABLE_IMAGE"]

# What Pillow raises for data it cannot open or decode as an image.
UNREADABLE_IMAGE = (OSError, Image.DecompressionBombError)
