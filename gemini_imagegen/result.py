"""The result types returned by generate()."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

__all__ = [
    "GenerationResult",
    "NoImage",
    "NoImageKind",
    "RequestOutcome",
    "SavedImage",
    "UnsavedImage",
]


class NoImageKind(Enum):
    """Why a response has no usable image."""

    BLOCKED = "blocked"  # the prompt was refused
    STOPPED = "stopped"  # the model stopped early, for safety or another stated reason
    TEXT_ONLY = "text_only"  # the model answered with text only
    UNREADABLE = "unreadable"  # the model returned data that is not a usable image
    UNEXPLAINED = "unexplained"  # the model finished normally but returned nothing


@dataclass(frozen=True)
class NoImage:
    """Why a response has no usable image: kind is for programs, and reason for display."""

    kind: NoImageKind
    reason: str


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
            positions belong to images in RequestOutcome.unsaved.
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
class RequestOutcome:
    """What came of one request.

    Attributes:
        attempts: How often it was sent, including retries. The API may have
            received fewer. 0 if the run stopped before this request.
        images: The images that were saved, in order. A request can have some and still
            have failed: the API can split an answer, and fail after a part of it.
        unsaved: The images that were returned but not saved, in order.
        text: The text the model returned, without its thoughts.
        no_image: Why an answered request returned no usable image. None if it
            did, or if there is an error.
        error: Why the request failed, was interrupted or was not sent, or which
            file could not be written, for display. None if nothing went wrong. A
            prompt that was blocked is an answer, not an error.
    """

    attempts: int = 0
    images: tuple[SavedImage, ...] = ()
    unsaved: tuple[UnsavedImage, ...] = ()
    text: tuple[str, ...] = ()
    no_image: NoImage | None = None
    error: str | None = None

    @property
    def files(self) -> tuple[Path, ...]:
        """Every image file saved, including previews, in order."""
        return tuple(path for image in self.images for path in image.files)


@dataclass(frozen=True)
class GenerationResult:
    """The result of a run: one outcome for each request, in order, even if it was not sent."""

    outcomes: tuple[RequestOutcome, ...] = ()

    @property
    def images(self) -> tuple[SavedImage, ...]:
        """Every image saved, in order."""
        return tuple(image for outcome in self.outcomes for image in outcome.images)

    @property
    def files(self) -> tuple[Path, ...]:
        """Every image file saved, including previews, in order."""
        return tuple(path for outcome in self.outcomes for path in outcome.files)

    @property
    def sidecars(self) -> tuple[Path, ...]:
        """Every sidecar written, in order."""
        return tuple(image.sidecar for image in self.images if image.sidecar is not None)
