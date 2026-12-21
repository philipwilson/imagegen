"""The errors this package raises on purpose.

Anything else that escapes generate() is a bug and keeps its traceback.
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
    """Base of the errors a caller is meant to catch.

    Two below are deliberately not among them: GenerationInterrupted is a
    KeyboardInterrupt, and UnreadableResponseError is only ever the cause
    of a GenerationError.
    """


class RequestError(ImagegenError, ValueError):
    """An option, an input file or the output directory cannot be used. Nothing was sent.

    options names the options of ImageRequest at fault, when the error is
    about some: one for a value that is wrong by itself, more for values that
    are wrong together.
    """

    def __init__(self, message: str, options: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.options = options


class CredentialsError(ImagegenError):
    """No usable credentials were found. Nothing was sent."""


class GenerationError(ImagegenError):
    """A run failed once it was under way.

    The API refused or failed a request, the network failed, or a file could
    not be written (an OutputError). result is what the run came to before that: every
    response received, the last of them possibly saved only in part.
    __cause__ is the underlying error.
    """

    def __init__(self, message: str, result: GenerationResult | None = None) -> None:
        super().__init__(message)
        self.result = GenerationResult() if result is None else result


class OutputError(GenerationError):
    """A run failed because a file of its own could not be written.

    The disk is full, say, or the directory has gone. Unlike a request the
    API refused, it is no likelier to go well for the next run that writes
    to the same place. result is as on GenerationError; what was written
    before the failure is in it.
    """


class GenerationInterrupted(KeyboardInterrupt):
    """A run was interrupted (Ctrl-C) once it was under way.

    It is a KeyboardInterrupt, so a caller that does nothing about it stops
    as usual. result is what the run came to before the interrupt, as on
    GenerationError.
    """

    def __init__(self, result: GenerationResult) -> None:
        super().__init__()
        self.result = result


class UnreadableResponseError(Exception):
    """The API answered with something that is not a response.

    Not an ImagegenError: generate() never lets it out by itself. It is the
    __cause__ of the GenerationError that the run ends with.
    """
