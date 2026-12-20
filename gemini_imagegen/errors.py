"""The errors this package raises on purpose.

Anything else that escapes generate() is a bug and keeps its traceback.
"""

from collections.abc import Sequence
from pathlib import Path

__all__ = ["CredentialsError", "GenerationError", "ImagegenError", "RequestError"]


class ImagegenError(Exception):
    """Base of every error below."""


class RequestError(ImagegenError, ValueError):
    """An option, an input file or the output directory cannot be used. Nothing was sent."""


class CredentialsError(ImagegenError):
    """No usable credentials were found. Nothing was sent."""


class GenerationError(ImagegenError):
    """A run failed once it was under way.

    The API refused or failed a request, the network failed, or a file could
    not be written. saved_files lists the images saved before the failure,
    often none; __cause__ is the underlying error.
    """

    def __init__(self, message: str, saved_files: Sequence[Path] = ()) -> None:
        super().__init__(message)
        self.saved_files = list(saved_files)
