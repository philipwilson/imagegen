"""The record of the request that made an image: its layout, and how it is checked.

A record is a JSON object that holds every option of the request. It is stored in one
layout in either of two places, which record_files.py reads and writes:

- A sidecar is a file beside the image. It also locates the input files, so that the
  request can be repeated, and identifies the image that it was written for.
- A PNG that was asked for holds its record as text. That one leaves out the input files,
  because their paths should not travel with the image, and names what it leaves out.

The number of images is not recorded, because it describes the run.
"""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .inputs import ImageFile, Input, PdfFile, VideoFile, YouTubeVideo
from .models import MODEL_SPECS
from .request import Request, UpscaleRequest

__all__ = [
    "RECORD_FORMAT",
    "Record",
    "RecordedFile",
    "RecordedImage",
    "parse_record",
    "record_of",
    "shareable",
    "with_image",
]

# This says that a JSON object is a record. It is also the name of the text in a PNG.
RECORD_FORMAT = "gemini-imagegen-record"
# Increase this for any change that an older reader would misread. No release wrote
# versions 1 and 2.
RECORD_VERSION = 3

_Types = tuple[type, ...]
_TEXT: _Types = (str,)
_OPTIONAL_TEXT: _Types = (str, type(None))
_FLAG: _Types = (bool,)
# The options that are stored as the request has them, with the types that they can have.
_PLAIN_OPTIONS: Mapping[str, _Types] = {
    "prompt": _TEXT,
    "aspect_ratio": _OPTIONAL_TEXT,
    "image_size": _OPTIONAL_TEXT,
    "thinking_level": _OPTIONAL_TEXT,
    "temperature": (int, float, type(None)),
    "output_format": _OPTIONAL_TEXT,
    "google_search": _FLAG,
    "transparent": _FLAG,
    "svg": _FLAG,
    "upscale": _FLAG,
}
# What is stored for the options that an upscale does not have.
_WITHOUT: Mapping[str, object] = {
    "prompt": "",
    "aspect_ratio": None,
    "google_search": False,
    "transparent": False,
    "svg": False,
    "mask": None,
}
# All entries. The id identifies the model, because an alias can come to mean another.
_ENTRIES: Mapping[str, _Types] = {
    "format": _TEXT,
    "version": (int,),
    "model": _TEXT,
    "model_id": _TEXT,
    **_PLAIN_OPTIONS,
    "inputs": (list,),
    "mask": _OPTIONAL_TEXT,
    "withheld": (list,),
    "image": (dict, type(None)),
}
# The options that a PNG's record leaves out.
_LOCATED = ("inputs", "mask")
_FILE_ENTRIES: Mapping[str, _Types] = {"name": _TEXT, "bytes": (int,), "sha256": _TEXT}
_IMAGE_ENTRIES: Mapping[str, _Types] = {
    "file": (dict,),
    "preview": (dict, type(None)),
    "position": (int,),
    "returned": (int,),
    "source": (int, type(None)),
    "converted": _FLAG,
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class RecordedFile:
    """A file as a sidecar identifies it: its original name, its size and its SHA-256.

    A renamed file still matches its record, but an edited one does not.
    """

    name: str
    size: int
    sha256: str

    @classmethod
    def of(cls, name: str, data: bytes) -> "RecordedFile":
        return cls(name, len(data), hashlib.sha256(data).hexdigest())


@dataclass(frozen=True)
class RecordedImage:
    """The image that a sidecar was written for.

    Attributes:
        file: The image file.
        preview: The raster preview of an SVG, which shares the sidecar.
        position: The image's position in its response, from 1.
        returned: The number of images in that response.
        source: Which of the inputs an upscaled image was enlarged from, counted from
            1. None if this is not an upscale, or if the input is unknown.
        converted: Whether the file was re-encoded locally.
    """

    file: RecordedFile
    preview: RecordedFile | None = None
    position: int = 1
    returned: int = 1
    source: int | None = None
    converted: bool = False


@dataclass(frozen=True)
class Record:
    """What is recorded about the request that made an image.

    Attributes:
        entries: The entries as stored, for display. Empty if nothing is recorded.
        options: The recorded prompt and options, by name. One of them is upscale, which
            says what kind of request it was.
        withheld: The options that the request had but the record leaves out:
            'inputs' or 'mask'.
        image: The image that a sidecar was written for. None in a PNG's record.
    """

    entries: Mapping[str, object]
    options: Mapping[str, object]
    withheld: tuple[str, ...] = ()
    image: RecordedImage | None = None


def record_of(request: Request) -> dict[str, object]:
    """Return the record of request, for no particular image yet (see with_image).

    Options at their defaults are included, because the defaults can change. Paths
    are absolute, so that the record works from any directory.
    """
    options = {**_WITHOUT, **vars(request), "upscale": isinstance(request, UpscaleRequest)}
    mask = options["mask"]
    return {
        "format": RECORD_FORMAT,
        "version": RECORD_VERSION,
        **{name: options[name] for name in _PLAIN_OPTIONS},
        "model": request.model,
        "model_id": request.model_id,
        "inputs": [_input_entry(item) for item in request.inputs],
        "mask": None if mask is None else str(mask.absolute()),
        "withheld": [],
        "image": None,
    }


def shareable(record: Mapping[str, object]) -> dict[str, object]:
    """Return record without its input files, for storing in the image itself."""
    withheld = [name for name in _LOCATED if record[name]]
    return {**record, "inputs": [], "mask": None, "withheld": withheld}


def with_image(record: Mapping[str, object], image: RecordedImage) -> dict[str, object]:
    """Return record as that of this image."""
    entry = {
        "file": _file_entry(image.file),
        "preview": None if image.preview is None else _file_entry(image.preview),
        "position": image.position,
        "returned": image.returned,
        "source": image.source,
        "converted": image.converted,
    }
    return {**record, "image": entry}


def parse_record(entries: Mapping[str, object]) -> Record:
    """Check entries, a record as it was stored, and return them as a Record.

    The values of the options are checked when a request is made from them. Raises ValueError,
    whose message says what is wrong, for entries that record_of() would not write.
    """
    version = entries.get("version")
    if version != RECORD_VERSION:
        found = f"is version {version}" if type(version) is int else "has no version"
        raise ValueError(
            f"its layout {found}, and this gemini-imagegen reads version {RECORD_VERSION}"
        )
    _check_entries(entries, _ENTRIES)
    inputs = tuple(_input_from(entry) for entry in cast("list[object]", entries["inputs"]))
    upscaled = len(inputs) if entries["upscale"] else 0
    mask, model_id = entries["mask"], entries["model_id"]
    withheld = tuple(cast("list[Any]", entries["withheld"]))
    # Only the record in a PNG, which has no image entry, leaves anything out.
    if withheld and (
        entries["image"] is not None
        or any(name not in _LOCATED or entries[name] for name in withheld)
    ):
        raise ValueError("what it says it leaves out does not fit the rest of it")
    options = {name: entries[name] for name in _PLAIN_OPTIONS} | {
        "model": alias_of(str(model_id)),
        "inputs": inputs,
        "mask": None if mask is None else _absolute_path(str(mask)),
    }
    return Record(
        entries,
        {name: value for name, value in options.items() if name not in withheld},
        withheld,
        _image_from(cast("dict[str, Any] | None", entries["image"]), upscaled),
    )


def alias_of(model_id: str) -> str:
    """Return the current alias of a model id, or the id itself if there is none."""
    return next(
        (alias for alias, spec in MODEL_SPECS.items() if spec.model_id == model_id), model_id
    )


def _check_entries(entries: Mapping[str, object], expected: Mapping[str, _Types]) -> None:
    """Raise ValueError unless entries has exactly the expected names and types."""
    missing, unknown = sorted(expected.keys() - entries.keys()), sorted(entries.keys() - expected)
    if missing:
        raise ValueError(f"it lacks '{missing[0]}'")
    if unknown:
        raise ValueError(f"it holds '{unknown[0]}', which is not part of its layout")
    for name, types in expected.items():
        # The exact type, because a bool is an int.
        if type(entries[name]) not in types:
            raise ValueError(f"its '{name}' is of the wrong type")


def _file_entry(file: RecordedFile) -> dict[str, object]:
    return {"name": file.name, "bytes": file.size, "sha256": file.sha256}


def _file_from(entry: Mapping[str, Any]) -> RecordedFile:
    _check_entries(entry, _FILE_ENTRIES)
    if not _SHA256.fullmatch(entry["sha256"]):
        raise ValueError("its 'sha256' is not one")
    return RecordedFile(entry["name"], entry["bytes"], entry["sha256"])


def _image_from(entry: Mapping[str, Any] | None, upscaled: int) -> RecordedImage | None:
    """Read the "image" entry of a record. upscaled is how many images were enlarged."""
    if entry is None:
        return None
    _check_entries(entry, _IMAGE_ENTRIES)
    position, returned, source = entry["position"], entry["returned"], entry["source"]
    # The source is only known if there was an image for each input, in the same order.
    has_source = source is not None
    if not 1 <= position <= returned or (has_source and (source, returned) != (position, upscaled)):
        raise ValueError("the place that it gives its image does not exist")
    return RecordedImage(
        _file_from(entry["file"]),
        None if entry["preview"] is None else _file_from(entry["preview"]),
        position,
        returned,
        source,
        entry["converted"],
    )


def _input_entry(item: Input) -> dict[str, str]:
    match item:
        case YouTubeVideo(url):
            return {"kind": "youtube", "url": url}
        case VideoFile(path, mime_type):
            return {"kind": "video", "path": str(path.absolute()), "mime_type": mime_type}
        case PdfFile(path):
            return {"kind": "pdf", "path": str(path.absolute())}
        case ImageFile(path):
            return {"kind": "image", "path": str(path.absolute())}


def _input_from(entry: object) -> Input:
    match entry:
        case {"kind": "youtube", "url": str(url), **rest} if not rest:
            return YouTubeVideo(url)
        case {"kind": "video", "path": str(path), "mime_type": str(mime_type), **rest} if not rest:
            return VideoFile(_absolute_path(path), mime_type)
        case {"kind": "pdf", "path": str(path), **rest} if not rest:
            return PdfFile(_absolute_path(path))
        case {"kind": "image", "path": str(path), **rest} if not rest:
            return ImageFile(_absolute_path(path))
    raise ValueError("one of its inputs is not described as an input is")


def _absolute_path(written: str) -> Path:
    # The directory that a relative path would start from is unknown.
    if not Path(written).is_absolute():
        raise ValueError(f"'{written}' is not a path in full")
    return Path(written)
