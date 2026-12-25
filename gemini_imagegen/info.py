"""The gemini-imageinfo command, which shows the options recorded with an image.

Exit status: 0 if the file was read, 2 if it is missing or cannot be read.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from . import __version__
from .errors import RequestError
from .inputs import Input, location_of
from .record_files import read_record
from .records import RecordedImage
from .reporting import write_stderr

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
        _print_line("No recorded options found.")
    for key, value in record.entries.items():
        # Skip options that are not in use. Compare with False by identity, because a
        # temperature of 0.0 is equal to it.
        if (
            key not in ("format", "image")
            and value is not None
            and value is not False
            and value != []
        ):
            _print_line(f"{key}: {_format_value(value)}")
    if record.image is not None:
        _print_image(record.image, cast("tuple[Input, ...]", record.options["inputs"]))
    return 0


def _print_image(image: RecordedImage, inputs: tuple[Input, ...]) -> None:
    shown: dict[str, object] = {
        "file": image.file.name,
        "preview": None if image.preview is None else image.preview.name,
        "position": f"{image.position} of {image.returned}",
        "source": None if image.source is None else location_of(inputs[image.source - 1]),
        "converted": image.converted,
    }
    for key, value in shown.items():
        if value is not None:
            _print_line(f"image {key}: {_format_value(value)}")


def _print_line(line: str) -> None:
    """Print line, with escapes for the characters that the output's encoding lacks."""
    # There is no encoding if there is no standard output. print() then does nothing.
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(line.encode(encoding, "backslashreplace").decode(encoding))


def _format_value(value: object) -> str:
    """Return a recorded value on one line, with booleans as in JSON."""
    if isinstance(value, list):
        return ", ".join(map(_format_value, value))
    if isinstance(value, dict):  # an input: show its path or URL
        return str(value.get("path", value.get("url", value)))
    return str(value).lower() if isinstance(value, bool) else str(value)


def _unusable(message: str) -> int:
    """Print the error for a file that cannot be shown, and return the exit status."""
    write_stderr(f"Error: {message}")
    return 2
