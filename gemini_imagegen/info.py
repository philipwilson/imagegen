"""Display the metadata gemini-imagegen embeds in the PNG files it saves."""

import argparse
import sys
from collections.abc import Sequence

from PIL import Image

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="gemini-imageinfo", description="Display metadata from Gemini-generated images"
    )
    parser.add_argument("image", help="Path to a PNG image file")
    args = parser.parse_args(argv)

    try:
        with Image.open(args.image) as img:
            # The embedded options are text; this leaves out what Pillow adds
            # about the file itself (DPI, ICC profile, JFIF fields).
            metadata = {key: value for key, value in img.info.items() if isinstance(value, str)}
    except FileNotFoundError:
        print(f"Error: File not found: {args.image}", file=sys.stderr)
        return 1
    except (OSError, Image.DecompressionBombError) as e:
        print(f"Error opening image: {e}", file=sys.stderr)
        return 1

    if not metadata:
        print("No metadata found.")
    for key, value in metadata.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
