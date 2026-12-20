"""What a run's files are called, and where they go unless told otherwise."""

from datetime import datetime
from pathlib import Path

from .errors import RequestError

__all__ = ["DEFAULT_OUTPUT_DIR", "check_name", "timed_name"]

DEFAULT_OUTPUT_DIR = "output"


def timed_name(started: datetime | None = None) -> str:
    """What a run's files are named if no name is given: for the time started, or now."""
    return f"gemini_{(started or datetime.now()).strftime('%Y%m%d_%H%M%S')}"


def check_name(name: object) -> None:
    """Raise RequestError unless name can start a file name inside the output directory."""
    if name is None:
        return
    if not isinstance(name, str):
        raise RequestError(f"The files' name must be a string, not {type(name).__name__}")
    # One part of a path, and not a name that means a directory.
    if not name or "\0" in name or Path(name).name != name or name == "..":
        raise RequestError(
            f"The files' name must be a plain file name, without a directory: '{name}'"
        )
