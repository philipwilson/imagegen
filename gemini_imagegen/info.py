"""Display the options gemini-imagegen recorded with an image.

They are in the PNG files it converts to, and in the sidecar file beside an
image saved with one.

Exit status: 0 if the file was read, 2 if it is missing or cannot be read.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .errors import RequestError
from .records import read_record

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="gemini-imageinfo",
        description=(
            "Display the prompt and options gemini-imagegen recorded with an image: in a "
            "PNG file (one saved with --format png), or in the sidecar beside an image "
            "saved with --sidecar"
        ),
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("image", type=Path, help="Path to an image file, or to its sidecar")
    args = parser.parse_args(argv)

    try:
        record = read_record(args.image)
    except RequestError as e:
        return _unusable(str(e))

    if not record.entries:
        print("No recorded options found.")
    for key, value in record.entries.items():
        # A sidecar names every option; the ones not in use say nothing here.
        # By identity: a temperature of 0.0 equals False, and is worth showing.
        if key == "image" and isinstance(value, dict):
            _print_image(value)
        elif key != "format" and value is not None and value is not False and value != []:
            print(f"{key}: {_format_value(value)}")
    return 0


def _print_image(image: dict[str, object]) -> None:
    """What a sidecar says of the file it was written for."""
    preview = image.get("preview")
    shown = {
        "file": image.get("file"),
        "preview": preview.get("file") if isinstance(preview, dict) else None,
        "position": f"{image.get('position')} of {image.get('returned')}",
        "source": image.get("source"),
        "converted": image.get("converted"),
    }
    for key, value in shown.items():
        if value is not None and value is not False:
            print(f"image {key}: {_format_value(value)}")


def _format_value(value: object) -> str:
    """A recorded value on one line: a list's items side by side, a flag as JSON spells it."""
    if isinstance(value, list):
        return ", ".join(map(_format_value, value))
    if isinstance(value, dict):  # an input: its file or its address says which
        return str(value.get("path", value.get("url", value)))
    return str(value).lower() if isinstance(value, bool) else str(value)


def _unusable(message: str) -> int:
    """Report a file that cannot be shown the way gemini-imagegen reports a mistake."""
    print(f"Error: {message}", file=sys.stderr)
    return 2
