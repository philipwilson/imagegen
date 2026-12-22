"""The result types returned by generate()."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

__all__ = ["GenerationResult", "NoImageKind", "ResponseOutcome", "SavedImage", "UnsavedImage"]


class NoImageKind(Enum):
    """Why no image was saved from a response."""

    BLOCKED = "blocked"  # the prompt was refused
    STOPPED = "stopped"  # the model stopped early, for safety or another stated reason
    TEXT_ONLY = "text_only"  # the model answered with text only
    UNREADABLE = "unreadable"  # the model returned data that is not a usable image
    UNEXPLAINED = "unexplained"  # the model finished normally but returned nothing


@dataclass(frozen=True)
class SavedImage:
    """An image that was saved, and its files.

    Attributes:
        path: The image file.
        preview: The raster preview of an SVG, if one was saved.
        no_preview_reason: Why a preview that was returned was not saved, for display.
            None if it was saved, or if there was none.
        sidecar: The JSON record beside the image, if one was written.
        position: Position among the images in the response, from 1. Missing
            positions belong to images in ResponseOutcome.unsaved.
        source: The input an upscaled image was enlarged from. None if this is
            not an upscale, or if the images could not be matched to the inputs:
            the response held more or fewer images than there were inputs, or
            they came in more than one candidate, even if the numbers agree.
        converted: Whether the image was re-encoded locally. If not, the file
            holds the bytes as received, and there is no guarantee that they are
            a readable image.
    """

    path: Path
    preview: Path | None = None
    sidecar: Path | None = None
    position: int = 1
    source: Path | None = None
    converted: bool = False
    no_preview_reason: str | None = None

    @property
    def files(self) -> tuple[Path, ...]:
        """The image and its preview, if any, without the sidecar."""
        return (self.path,) if self.preview is None else (self.path, self.preview)


@dataclass(frozen=True)
class UnsavedImage:
    """A returned image that could not be saved.

    Attributes:
        position: Position among the images in the response, from 1.
        reason: Why it was not saved, for display.
        source: As on SavedImage.
    """

    position: int
    reason: str
    source: Path | None = None


@dataclass(frozen=True)
class ResponseOutcome:
    """The outcome of one response.

    Attributes:
        images: The images that were saved, in order.
        text: The text the model returned, without its thoughts.
        no_image_reason: Why no image was saved, for display. None if one was,
            or if the run stopped before it could be.
        no_image_kind: The same reason as an enum, for programs.
        unsaved: The images that were returned but not saved, in order.
    """

    images: tuple[SavedImage, ...] = ()
    text: tuple[str, ...] = ()
    no_image_reason: str | None = None
    no_image_kind: NoImageKind | None = None
    unsaved: tuple[UnsavedImage, ...] = ()

    @property
    def files(self) -> tuple[Path, ...]:
        """Every image file saved, including previews, in order."""
        return tuple(path for image in self.images for path in image.files)


@dataclass(frozen=True)
class GenerationResult:
    """The result of a run.

    Attributes:
        responses: One outcome for each response received, in order. If the run
            failed or was interrupted, there may be fewer than
            ImageRequest.number, and the last may be only partly saved.
        requests: The number of API calls attempted, including retries. Calls
            that failed on the way are counted, so the API may have received or
            billed fewer.
    """

    responses: tuple[ResponseOutcome, ...] = ()
    requests: int = 0

    @property
    def images(self) -> tuple[SavedImage, ...]:
        """Every image saved, in order."""
        return tuple(image for response in self.responses for image in response.images)

    @property
    def files(self) -> tuple[Path, ...]:
        """Every image file saved, including previews, in order."""
        return tuple(path for response in self.responses for path in response.files)

    @property
    def sidecars(self) -> tuple[Path, ...]:
        """Every sidecar written, in order."""
        return tuple(image.sidecar for image in self.images if image.sidecar is not None)
