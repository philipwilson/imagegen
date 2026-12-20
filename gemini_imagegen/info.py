"""Display the metadata gemini-imagegen embeds in the PNG files it saves.

Exit status: 0 if the file was read, 2 if it is missing or not an image.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from . import __version__

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="gemini-imageinfo", description="Display metadata from Gemini-generated images"
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("image", type=Path, help="Path to a PNG image file")
    args = parser.parse_args(argv)

    try:
        with Image.open(args.image) as img:
            # The embedded options are text; this leaves out what Pillow adds
            # about the file itself (DPI, ICC profile, JFIF fields).
            metadata = {key: value for key, value in img.info.items() if isinstance(value, str)}
    except FileNotFoundError:
        return _unusable(f"File not found: {args.image}")
    except (OSError, Image.DecompressionBombError) as e:
        return _unusable(f"Cannot read {args.image} as an image: {e}")

    if not metadata:
        print("No metadata found.")
    for key, value in metadata.items():
        print(f"{key}: {value}")
    return 0


def _unusable(message: str) -> int:
    """Report a file that cannot be shown the way gemini-imagegen reports a mistake."""
    print(f"Error: {message}", file=sys.stderr)
    return 2
