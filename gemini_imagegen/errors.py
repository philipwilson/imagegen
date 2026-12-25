"""The exceptions that the package's callers see.

Any other exception that escapes generate() is a bug.
"""

from .result import GenerationResult

__all__ = [
    "CredentialsError",
    "GenerationError",
    "GenerationInterrupted",
    "ImagegenError",
    "RequestError",
]


class ImagegenError(Exception):
    """Base class of the errors callers are expected to catch.

    GenerationInterrupted is not a subclass, because it is a KeyboardInterrupt.
    """


class RequestError(ImagegenError, ValueError):
    """An option, input file or output directory is unusable. Nothing was sent.

    options names the options at fault, if any. There are several if the values
    are only invalid in combination.
    """

    def __init__(self, message: str, options: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.options = options


class CredentialsError(ImagegenError):
    """No usable credentials were found. Nothing was sent."""


class GenerationError(ImagegenError):
    """At least one request failed, or a file could not be written.

    result has what came of every request, including the images that were saved.
    __cause__ is the first failure, whose own __cause__ is the underlying error.
    """

    def __init__(self, message: str, result: GenerationResult) -> None:
        super().__init__(message)
        self.result = result


class GenerationInterrupted(KeyboardInterrupt):
    """A run was interrupted (Ctrl-C). result is as on GenerationError."""

    def __init__(self, result: GenerationResult) -> None:
        super().__init__()
        self.result = result
