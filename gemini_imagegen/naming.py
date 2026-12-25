"""Names of output files, and the default output directory."""

import unicodedata
from datetime import datetime
from pathlib import Path

from .errors import RequestError

__all__ = ["DEFAULT_OUTPUT_DIR", "SIDECAR_SUFFIX", "SVG_SUFFIX", "check_name", "timed_name"]

DEFAULT_OUTPUT_DIR = "output"
SIDECAR_SUFFIX = ".json"
# An SVG is the only kind of image that is saved with a preview.
SVG_SUFFIX = ".svg"


# The Unicode categories of control characters, and of line and paragraph separators.
_NOT_IN_NAMES = ("Cc", "Zl", "Zp")


def timed_name(started: datetime | None = None) -> str:
    """Return the default name for a run's files, from started or the current time."""
    return f"gemini_{(started or datetime.now()).strftime('%Y%m%d_%H%M%S')}"


def check_name(name: object) -> None:
    """Raise RequestError unless name is None or a plain file name."""
    if name is None:
        return
    if not isinstance(name, str):
        raise RequestError(f"The files' name must be a string, not {type(name).__name__}")
    if any(unicodedata.category(letter) in _NOT_IN_NAMES for letter in name):
        raise RequestError(
            f"The files' name cannot hold a line break or other control character: {name!r}"
        )
    # Reject names with a directory part, and '..'.
    if not name or Path(name).name != name or name == "..":
        raise RequestError(
            f"The files' name must be a plain file name, without a directory: '{name}'"
        )
