"""The inputs of a request, classified by name. parts.py reads the files."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .errors import RequestError

__all__ = [
    "PDF_SUFFIX",
    "VIDEO_MIME_TYPES",
    "ImageFile",
    "Input",
    "PdfFile",
    "VideoFile",
    "YouTubeVideo",
    "location_of",
    "parse_input",
]

# Any youtube.com or youtu.be address counts as a video; the API decides which it
# can read. Other URLs are rejected, because nothing here downloads them.
#
# Two limits are deliberately not enforced. The Gemini API accepted inline videos
# up to 210 MB. Google's docs allow 14 inputs at most, but flash-lite and nb3
# accepted 15 (both verified December 2026).
_URL = re.compile(r"[a-z][a-z0-9+.-]+://", re.IGNORECASE)
_YOUTUBE_URL = re.compile(r"https?://([a-z0-9-]+\.)*(youtube\.com|youtu\.be)/\S+", re.IGNORECASE)
PDF_SUFFIX = ".pdf"
# Local video extensions and their MIME types, as in Python's mimetypes module.
# That module is not used because its table varies by Python version and machine.
VIDEO_MIME_TYPES: Mapping[str, str] = MappingProxyType(
    {
        ".mp4": "video/mp4",
        ".m4v": "video/x-m4v",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
        ".mpeg": "video/mpeg",
        ".mpg": "video/mpeg",
        ".wmv": "video/x-ms-wmv",
        ".flv": "video/x-flv",
        ".3gp": "video/3gpp",
    }
)


# These classes are public and can be built without parse_input(), so each
# validates its own fields.
@dataclass(frozen=True)
class _LocalFile:
    """An input read from a local file."""

    path: Path

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise RequestError(
                f"{type(self).__name__} takes a Path, not {type(self.path).__name__}"
            )


@dataclass(frozen=True)
class ImageFile(_LocalFile):
    """A reference image. Its format is detected from its contents when it is read."""


@dataclass(frozen=True)
class PdfFile(_LocalFile):
    """A PDF document, sent inline."""


@dataclass(frozen=True)
class VideoFile(_LocalFile):
    """A local video, sent inline with mime_type."""

    mime_type: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.mime_type, str):
            raise RequestError(f"VideoFile takes a MIME type, not {type(self.mime_type).__name__}")
        if not self.mime_type.lower().startswith("video/"):
            raise RequestError(f"VideoFile takes a video MIME type, not '{self.mime_type}'")


@dataclass(frozen=True)
class YouTubeVideo:
    """A YouTube video, which the API fetches itself."""

    url: str

    def __post_init__(self) -> None:
        if not isinstance(self.url, str):
            raise RequestError(f"YouTubeVideo takes a URL, not {type(self.url).__name__}")
        if not _YOUTUBE_URL.fullmatch(self.url):
            raise RequestError(f"Not a YouTube URL: {self.url}")


Input = ImageFile | PdfFile | VideoFile | YouTubeVideo


def location_of(item: object) -> str:
    """Return the URL or path of an input, for display. Other values become strings."""
    if isinstance(item, YouTubeVideo):
        return item.url
    if isinstance(item, ImageFile | PdfFile | VideoFile):
        return str(item.path)
    return str(item)


def parse_input(ref: Path | str | Input) -> Input:
    """Classify an input by its name, without reading it.

    PDFs and videos are recognised by extension. Any other file is assumed to be
    an image, which parts.input_part() checks later. An input that is already
    classified is returned unchanged. Raises RequestError for a URL that is not
    a YouTube video, and for an empty string.
    """
    if isinstance(ref, Input):
        return ref
    if isinstance(ref, str) and _URL.match(ref):
        if not _YOUTUBE_URL.fullmatch(ref):
            raise RequestError(
                f"Unsupported URL input: {ref}. Only YouTube URLs are accepted; "
                "download other files and pass the local path"
            )
        return YouTubeVideo(ref)
    if not str(ref):
        raise RequestError("An input is a path or a URL, not an empty string")
    path = Path(ref)
    suffix = path.suffix.lower()
    if suffix == PDF_SUFFIX:
        return PdfFile(path)
    if suffix in VIDEO_MIME_TYPES:
        return VideoFile(path, VIDEO_MIME_TYPES[suffix])
    return ImageFile(path)
