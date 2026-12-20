"""What a run comes to: the files saved and, for each response, what the model said."""

from dataclasses import dataclass
from pathlib import Path

__all__ = ["GenerationResult", "ResponseOutcome"]


@dataclass(frozen=True)
class ResponseOutcome:
    """What one response from the model came to.

    Attributes:
        files: The files saved from it, in order; with svg, an .svg and its
            preview. Empty if it held no image.
        text: What the model said in words, its thoughts aside; often nothing.
        no_image_reason: Why it held no image, as far as the response says:
            the reason a prompt was blocked or the model stopped, or that it
            answered in words alone. None if files is not empty.
    """

    files: tuple[Path, ...]
    text: tuple[str, ...] = ()
    no_image_reason: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    """What a run came to.

    Attributes:
        responses: One outcome for each response received, in order:
            ImageRequest.number of them from a run that finished. A run that
            failed has fewer; see GenerationError.
    """

    responses: tuple[ResponseOutcome, ...]

    @property
    def files(self) -> tuple[Path, ...]:
        """Every file the run saved, in order; empty if no response held an image."""
        return tuple(path for response in self.responses for path in response.files)
