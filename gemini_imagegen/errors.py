"""The errors this package raises on purpose.

Anything else that escapes generate() is a bug and keeps its traceback.
"""

from .result import GenerationResult

__all__ = ["CredentialsError", "GenerationError", "ImagegenError", "RequestError"]


_NOTHING = GenerationResult(())


class ImagegenError(Exception):
    """Base of every error below."""


class RequestError(ImagegenError, ValueError):
    """An option, an input file or the output directory cannot be used. Nothing was sent."""


class CredentialsError(ImagegenError):
    """No usable credentials were found. Nothing was sent."""


class GenerationError(ImagegenError):
    """A run failed once it was under way.

    The API refused or failed a request, the network failed, or a file could
    not be written. result is what the run came to before that, as generate()
    would have returned it: its files are the images saved, often none, and
    its responses the ones received. If the failure came while a response was
    being saved, the files that response did give are a last outcome of their
    own, with what the model said. __cause__ is the underlying error.
    """

    def __init__(self, message: str, result: GenerationResult = _NOTHING) -> None:
        super().__init__(message)
        self.result = result
