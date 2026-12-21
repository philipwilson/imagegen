"""What a run comes to: the images saved and, for each response, what the model said."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

__all__ = ["GenerationResult", "NoImageKind", "ResponseOutcome", "SavedImage", "UnsavedImage"]


class NoImageKind(Enum):
    """Why a response held no image that was saved."""

    BLOCKED = "blocked"  # the prompt was refused
    STOPPED = "stopped"  # the model stopped early, for safety or another reason it names
    TEXT_ONLY = "text_only"  # the model answered in words alone
    UNREADABLE = "unreadable"  # it returned something that could not be saved as an image
    EMPTY = "empty"  # the answer held no candidate at all
    UNEXPLAINED = "unexplained"  # the model finished normally and returned nothing


@dataclass(frozen=True)
class SavedImage:
    """One image a response held, and the files written for it.

    Attributes:
        path: The image file.
        preview: The raster preview of an SVG, if the response held one.
        sidecar: The record written beside the image, if one was asked for
            and was written.
        position: Its place among the images the response returned, from 1.
            The places of images that were not saved are in the response's
            unsaved, so a gap in the numbers is an image that is missing.
        source: The input it is the enlarged copy of, when upscaling. None
            for anything else, and when the response held more or fewer
            images than there were inputs, so that which is of which is
            not known.
        converted: Whether the file is a copy re-encoded here, and so was
            decoded in full. False for an image saved as it came, of which
            only the first bytes were checked, to see what format it is in.
    """

    path: Path
    preview: Path | None = None
    sidecar: Path | None = None
    position: int = 1
    source: Path | None = None
    converted: bool = False

    @property
    def files(self) -> tuple[Path, ...]:
        """The image and its preview, without the sidecar."""
        return (self.path,) if self.preview is None else (self.path, self.preview)


@dataclass(frozen=True)
class UnsavedImage:
    """An image a response returned that could not be saved.

    Attributes:
        position: Its place among the images the response returned, from 1.
        reason: Why it was not saved: it came empty, it is not an image, it
            could not be written, or the run stopped before it was reached.
        source: The input it would have been the enlarged copy of, as on
            SavedImage.
    """

    position: int
    reason: str
    source: Path | None = None


@dataclass(frozen=True)
class ResponseOutcome:
    """What one response from the model came to.

    Attributes:
        images: The images saved from it, in order. Empty if it held none.
        text: What the model said in words, its thoughts aside; often nothing.
        no_image_reason: Why it held no image, as far as the response says:
            the reason a prompt was blocked or the model stopped, or that it
            answered in words alone. None if images is not empty.
        no_image_kind: The same as one of a few kinds, for a program to act
            on; the sentence is for a person. None if images is not empty.
        unsaved: The images it returned that could not be saved, in order.
            A response can have some of each: images says what was kept.
    """

    images: tuple[SavedImage, ...] = ()
    text: tuple[str, ...] = ()
    no_image_reason: str | None = None
    no_image_kind: NoImageKind | None = None
    unsaved: tuple[UnsavedImage, ...] = ()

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
        requests: How many times the API was asked, counting each time a
            refused request was sent again. A request that was asked may
            have failed on the way, so this is not what the API received or
            charged for; 0 says that nothing was sent.
    """

    responses: tuple[ResponseOutcome, ...] = ()
    requests: int = 0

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
