"""What a run comes to: the images saved and, for each response, what the model said."""

from dataclasses import dataclass
from pathlib import Path

__all__ = ["GenerationResult", "ResponseOutcome", "SavedImage"]


@dataclass(frozen=True)
class SavedImage:
    """One image a response held, and the files written for it.

    Attributes:
        path: The image file.
        preview: The raster preview of an SVG, if the response held one.
        sidecar: The record written beside the image, if one was asked for
            and was written.
    """

    path: Path
    preview: Path | None = None
    sidecar: Path | None = None

    @property
    def files(self) -> tuple[Path, ...]:
        """The image and its preview, without the sidecar."""
        return (self.path,) if self.preview is None else (self.path, self.preview)


@dataclass(frozen=True)
class ResponseOutcome:
    """What one response from the model came to.

    Attributes:
        images: The images saved from it, in order. Empty if it held none.
        text: What the model said in words, its thoughts aside; often nothing.
        no_image_reason: Why it held no image, as far as the response says:
            the reason a prompt was blocked or the model stopped, or that it
            answered in words alone. None if images is not empty.
    """

    images: tuple[SavedImage, ...] = ()
    text: tuple[str, ...] = ()
    no_image_reason: str | None = None

    @property
    def files(self) -> tuple[Path, ...]:
        """Every image file saved from the response, previews included, in order."""
        return tuple(path for image in self.images for path in image.files)


@dataclass(frozen=True)
class GenerationResult:
    """What a run came to.

    Attributes:
        responses: One outcome for each response received, in order:
            ImageRequest.number of them from a run that finished. A run that
            failed or was interrupted has fewer; its last outcome can be of a
            response that was only partly saved.
    """

    responses: tuple[ResponseOutcome, ...] = ()

    @property
    def images(self) -> tuple[SavedImage, ...]:
        """Every image the run saved, in order."""
        return tuple(image for response in self.responses for image in response.images)

    @property
    def files(self) -> tuple[Path, ...]:
        """Every image file the run saved, previews included; empty if there was no image."""
        return tuple(path for response in self.responses for path in response.files)

    @property
    def sidecars(self) -> tuple[Path, ...]:
        """Every sidecar the run wrote, in order."""
        return tuple(image.sidecar for image in self.images if image.sidecar is not None)
