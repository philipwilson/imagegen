"""The package's exceptions.

Any other exception that escapes generate() is a bug.
"""

from .result import GenerationResult

__all__ = [
    "CredentialsError",
    "GenerationError",
    "GenerationInterrupted",
    "ImagegenError",
    "OutputError",
    "RequestError",
    "UnreadableResponseError",
]


class ImagegenError(Exception):
    """Base class of the errors callers are expected to catch.

    GenerationInterrupted is not a subclass, because it is a KeyboardInterrupt.
    Neither is UnreadableResponseError, which callers only see as the __cause__
    of a GenerationError.
    """


class RequestError(ImagegenError, ValueError):
    """An option, input file or output directory is unusable. Nothing was sent.

    options names the ImageRequest options at fault, if any. There are several
    if the values are only invalid in combination.
    """

    def __init__(self, message: str, options: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.options = options


class CredentialsError(ImagegenError):
    """No usable credentials were found. Nothing was sent."""


class GenerationError(ImagegenError):
    """A run failed after it started: an API, network or file error.

    result holds every response received before the failure. The last one may
    be only partly saved. __cause__ is the underlying error.
    """

    def __init__(self, message: str, result: GenerationResult | None = None) -> None:
        super().__init__(message)
        self.result = GenerationResult() if result is None else result


class OutputError(GenerationError):
    """A file could not be written, for example because the disk is full.

    Later runs that write to the same directory are likely to fail too.
    """


class GenerationInterrupted(KeyboardInterrupt):
    """A run was interrupted (Ctrl-C) after it started. result is as on GenerationError."""

    def __init__(self, result: GenerationResult) -> None:
        super().__init__()
        self.result = result


class UnreadableResponseError(Exception):
    """The API's answer could not be read as a response."""
