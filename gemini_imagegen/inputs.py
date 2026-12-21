"""The inputs of a request, classified by name. Nothing here reads a file: parts.py does."""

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

# A video is a local file or a YouTube URL (any youtube.com or youtu.be
# address; the API decides which it can read); other URLs are not fetched.
# Local videos and PDFs are sent inline. No size limit is enforced here:
# inline videos up to 210 MB were accepted by the Gemini API (verified
# December 2026). Nor is the number of inputs limited: Google's docs give 14
# as the most, but flash-lite and nb3 took 15 (December 2026).
_URL = re.compile(r"[a-z][a-z0-9+.-]+://", re.IGNORECASE)
_YOUTUBE_URL = re.compile(r"https?://([a-z0-9-]+\.)*(youtube\.com|youtu\.be)/\S+", re.IGNORECASE)
PDF_SUFFIX = ".pdf"
# The file names taken for local videos, and the MIME type each is sent with
# (the one Python's mimetypes module gives the name). A table, because what
# mimetypes knows varies with the Python version and the machine.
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


# Each class checks itself, because one can be built by hand and given to a
# request: whatever a request holds is then what parse_input() could have made.
@dataclass(frozen=True)
class _LocalFile:
    """An input read from a file at path."""

    path: Path

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise RequestError(
                f"{type(self).__name__} takes a Path, not {type(self.path).__name__}"
            )


@dataclass(frozen=True)
class ImageFile(_LocalFile):
    """A reference image. The file itself says what format it holds, once it is read."""


@dataclass(frozen=True)
class PdfFile(_LocalFile):
    """A PDF document, sent inline."""


@dataclass(frozen=True)
class VideoFile(_LocalFile):
    """A local video, sent inline as mime_type."""

    mime_type: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.mime_type, str):
            raise RequestError(f"VideoFile takes a MIME type, not {type(self.mime_type).__name__}")
        if not self.mime_type.lower().startswith("video/"):
            raise RequestError(f"VideoFile takes a video MIME type, not '{self.mime_type}'")


@dataclass(frozen=True)
class YouTubeVideo:
    """A video the API fetches itself from a YouTube URL."""

    url: str

    def __post_init__(self) -> None:
        if not isinstance(self.url, str):
            raise RequestError(f"YouTubeVideo takes a URL, not {type(self.url).__name__}")
        if not _YOUTUBE_URL.fullmatch(self.url):
            raise RequestError(f"Not a YouTube URL: {self.url}")


Input = ImageFile | PdfFile | VideoFile | YouTubeVideo


def location_of(item: object) -> str:
    """Where an input is, as it is shown: a video's URL, a file's path, anything else as it is."""
    if isinstance(item, YouTubeVideo):
        return item.url
    if isinstance(item, ImageFile | PdfFile | VideoFile):
        return str(item.path)
    return str(item)


def parse_input(ref: Path | str | Input) -> Input:
    """Classify one input by its name alone; nothing is read.

    A PDF_SUFFIX name is a PDF, a name ending in a key of VIDEO_MIME_TYPES is
    a video, and any other file is taken for an image, which
    parts.input_part() confirms by reading it. One that is classified already is returned as it
    is. Raises RequestError for a URL that cannot be sent.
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
