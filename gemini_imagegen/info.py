"""Display the options gemini-imagegen records in the PNG files it converts to.

Exit status: 0 if the file was read, 2 if it is missing or not an image.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from . import __version__
from ._images import UNREADABLE_IMAGE
from .request import METADATA_KEYS

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="gemini-imageinfo",
        description=(
            "Display the prompt and options gemini-imagegen recorded in a PNG file "
            "(one saved with --format png)"
        ),
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("image", type=Path, help="Path to a PNG image file")
    args = parser.parse_args(argv)

    try:
        with Image.open(args.image) as img:
            # Only what gemini-imagegen writes: a file can hold other text
            # (the program that made it, a comment) and Pillow adds facts
            # about the file itself (DPI, ICC profile).
            metadata = {key: img.info[key] for key in METADATA_KEYS if key in img.info}
    except FileNotFoundError:
        return _unusable(f"File not found: {args.image}")
    except UNREADABLE_IMAGE as e:
        return _unusable(f"Cannot read {args.image} as an image: {e}")

    if not metadata:
        print("No recorded options found.")
    for key, value in metadata.items():
        print(f"{key}: {value}")
    return 0


def _unusable(message: str) -> int:
    """Report a file that cannot be shown the way gemini-imagegen reports a mistake."""
    print(f"Error: {message}", file=sys.stderr)
    return 2
