"""Reads and writes the record of the request that made an image.

There are two kinds of record:

- A sidecar is a JSON file beside the image. It holds the options, so that the
  request can be repeated, and identifies the image that it belongs to. The number
  of images is left out, because it describes the run. The layout is a file format,
  so it is written out here field by field.
- The text of a PNG holds the options that were sent, but only the number of inputs.
  It is written only if PNG output was requested. A PNG that is only the fallback
  format has no such text, so that the prompt is not stored without being asked for.
  Since version 2, an option in METADATA_KEYS that is missing had its default value.
  In older text, its value is unknown.
"""

import hashlib
import json
import os
import re
import stat
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from ._images import UNREADABLE_IMAGE
from .errors import RequestError
from .inputs import ImageFile, Input, PdfFile, VideoFile, YouTubeVideo
from .models import MODEL_SPECS
from .request import METADATA_KEYS, METADATA_VERSION, ImageRequest

__all__ = [
    "RECORD_FORMAT",
    "RECORD_VERSION",
    "SIDECAR_SUFFIX",
    "SVG_SUFFIX",
    "Record",
    "RecordedFile",
    "RecordedImage",
    "image_entry",
    "read_record",
    "record_of",
    "sidecar_bytes",
    "sidecar_of",
    "source_at",
    "with_image",
]

# These identify a JSON file as a sidecar, and its layout. Increase the version for
# any change that an older reader would misread.
RECORD_FORMAT = "gemini-imagegen-record"
# Version 1 holds only the request. Version 2 adds "image", which describes the file
# that the sidecar was written for. It is null in a record for no particular file.
RECORD_VERSION = 2
SIDECAR_SUFFIX = ".json"
# An SVG is the only kind of image that is saved with a preview.
SVG_SUFFIX = ".svg"
# The options that are stored as ImageRequest takes them. The model, inputs and mask
# are stored in other forms. The number is left out, because it describes the run
# and not a single image.
_PLAIN_OPTIONS = (
    "prompt",
    "aspect_ratio",
    "temperature",
    "output_format",
    "image_size",
    "thinking_level",
    "google_search",
    "transparent",
    "svg",
    "upscale",
)
_KEYS_OF_VERSION_1 = frozenset(
    {"format", "version", "model", "model_id", "inputs", "mask", *_PLAIN_OPTIONS}
)
_KEYS = {1: _KEYS_OF_VERSION_1, 2: _KEYS_OF_VERSION_1 | {"image"}}
_READABLE_VERSIONS = tuple(sorted(_KEYS))
_SHA256 = re.compile(r"[0-9a-f]{64}")
# How deeply the lists and objects of a sidecar may be nested. Version 2 uses 3 levels.
# Python can parse JSON that is nested too deeply for it to print.
_DEEPEST_NESTING = 10
# How the model starts in the PNG text of every version of this package. The first ones
# also had Imagen models. Text from before version 2 has nothing else that tells it from
# another program's.
_MODEL_ID_PREFIXES = ("gemini-", "imagen-")
# The defaults of the options that a PNG's text only names if they are set.
_DEFAULTS_IN_TEXT: dict[str, object] = {
    "temperature": None,
    "image_size": None,
    "thinking_level": None,
    "google_search": False,
    "transparent": False,
    "svg": False,
    "upscale": False,
}
# The flags in a PNG's text, with the key and value that mean True.
_FLAGS_IN_TEXT = {
    "google_search": ("google_search", "true"),
    "transparent": ("background", "transparent"),
    "svg": ("svg_preview", "true"),
    "upscale": ("upscale", "true"),
}
# Every key of the text that can only have one value, and that value.
_MARKERS = {**dict(_FLAGS_IN_TEXT.values()), "mask_edit": "true"}


@dataclass(frozen=True)
class RecordedFile:
    """A file as a sidecar identifies it: its original name, its size and its SHA-256."""

    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class RecordedImage:
    """The image that a sidecar was written for.

    Attributes:
        file: The image file.
        preview: The raster preview of an SVG, which shares the sidecar.
        position: The image's position in its response, from 1.
        returned: The number of images in that response.
        source: The input that an upscaled image was enlarged from. None if this
            is not an upscale, or if the input is unknown.
        converted: Whether the file was re-encoded locally.
    """

    file: RecordedFile
    preview: RecordedFile | None
    position: int
    returned: int
    source: Path | None
    converted: bool


@dataclass(frozen=True)
class Record:
    """What is recorded about the request that made an image.

    Attributes:
        entries: The entries as stored, for display. Empty if nothing is recorded.
        options: The recorded prompt and options, as arguments for ImageRequest.
        lacks: The options that the request had but the record cannot supply:
            'inputs' or 'mask'. A PNG's text only says that there were some.
        image: The image that a sidecar was written for. None for a PNG's text,
            a version 1 sidecar and a sidecar for no particular file.
        unrecorded_options: The options that may or may not have been set. PNG
            text from before version 2 does not say.
    """

    entries: Mapping[str, object]
    options: Mapping[str, object]
    lacks: tuple[str, ...] = ()
    image: RecordedImage | None = None
    unrecorded_options: tuple[str, ...] = ()


def sidecar_of(image: Path) -> Path:
    """Return the path of an image's sidecar: the same name, ending in .json."""
    return image.with_suffix(SIDECAR_SUFFIX)


def record_of(request: ImageRequest) -> dict[str, object]:
    """Return the contents of a sidecar for request. with_image() adds the image.

    Options at their defaults are included, because the defaults can change. Paths
    are absolute, so that the record works from any directory.
    """
    return {
        "format": RECORD_FORMAT,
        "version": RECORD_VERSION,
        "prompt": request.prompt,
        "model": request.model,
        "model_id": request.model_id,
        "aspect_ratio": request.aspect_ratio,
        "image_size": request.image_size,
        "thinking_level": request.thinking_level,
        "temperature": request.temperature,
        "output_format": request.output_format,
        "google_search": request.google_search,
        "transparent": request.transparent,
        "svg": request.svg,
        "upscale": request.upscale,
        "inputs": [_input_entry(item) for item in request.inputs],
        "mask": None if request.mask is None else str(request.mask.absolute()),
        "image": None,
    }


def image_entry(
    *,
    name: str,
    data: bytes,
    position: int,
    returned: int,
    source: str | None = None,
    converted: bool = False,
    preview: tuple[str, bytes] | None = None,
) -> dict[str, object]:
    """Return the "image" entry of a sidecar.

    name and data are the image file's, and preview holds those of an SVG's
    preview. source is the path of the input that an upscaled image came from, as
    recorded (see source_at). Resolving it again could give another path, if the
    working directory has changed. The file is identified by its size and SHA-256,
    so a renamed image still matches its record, but an edited one does not.
    """
    return {
        **_file_entry(name, data),
        "position": position,
        "returned": returned,
        "source": source,
        "converted": converted,
        "preview": None if preview is None else _file_entry(*preview),
    }


def source_at(record: Mapping[str, object], position: int) -> str:
    """Return the recorded path of the input at position, from 1."""
    inputs = cast("list[dict[str, str]]", record["inputs"])
    return inputs[position - 1]["path"]


def _file_entry(name: str, data: bytes) -> dict[str, object]:
    return {"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _recorded_file(entry: Mapping[str, object]) -> RecordedFile | None:
    name, size, digest = entry.get("file"), entry.get("bytes"), entry.get("sha256")
    if (
        isinstance(name, str)
        and type(size) is int
        and size >= 0
        and isinstance(digest, str)
        and _SHA256.fullmatch(digest)
    ):
        return RecordedFile(name, size, digest)
    return None


def _image_from(
    entry: object, inputs: tuple[Input, ...], *, upscale: object, record: Path
) -> RecordedImage | None:
    """Read the "image" entry of a sidecar. None means that it is for no particular file.

    Raises RequestError unless the entry is as image_entry() writes it. If it has
    a source, that must be the input at the image's position, in an upscale that
    returned an image for each input. The source decides which file is sent again,
    so it must agree with the rest of the record.
    """
    if entry is None:
        return None
    invalid = RequestError(f"Cannot read the record {record}: its image is not described")
    keys = {"file", "bytes", "sha256", "position", "returned", "source", "converted", "preview"}
    if not isinstance(entry, dict) or entry.keys() != keys:
        raise invalid
    file = _recorded_file(entry)
    preview = entry["preview"]
    if preview is not None:
        if not isinstance(preview, dict) or preview.keys() != {"file", "bytes", "sha256"}:
            raise invalid
        preview = _recorded_file(preview)
        # Only an SVG has a preview. For any other image, it would be a second
        # file that matches the record.
        if preview is None or file is None or not file.name.lower().endswith(SVG_SUFFIX):
            raise invalid
    position, returned, converted = entry["position"], entry["returned"], entry["converted"]
    if (
        file is None
        or type(position) is not int
        or type(returned) is not int
        or not 1 <= position <= returned
        or not isinstance(converted, bool)
        or not isinstance(entry["source"], str | None)
    ):
        raise invalid
    if entry["source"] is None:
        return RecordedImage(file, preview, position, returned, None, converted)
    source = _absolute_path(entry["source"], record)
    if upscale is not True or returned != len(inputs) or inputs[position - 1] != ImageFile(source):
        raise RequestError(
            f"Cannot read the record {record}: it says its image is of '{source}', which "
            "the rest of it does not bear out"
        )
    return RecordedImage(file, preview, position, returned, source, converted)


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


def _input_from(entry: object, record: Path) -> Input:
    """Read an input from a sidecar. Raises RequestError if the entry is invalid."""
    match entry:
        case {"kind": "youtube", "url": str(url), **rest} if not rest:
            return YouTubeVideo(url)
        case {"kind": "video", "path": str(path), "mime_type": str(mime_type), **rest} if not rest:
            return VideoFile(_absolute_path(path, record), mime_type)
        case {"kind": "pdf", "path": str(path), **rest} if not rest:
            return PdfFile(_absolute_path(path, record))
        case {"kind": "image", "path": str(path), **rest} if not rest:
            return ImageFile(_absolute_path(path, record))
    raise RequestError(f"Cannot read the record {record}: '{entry}' does not describe an input")


def with_image(record: Mapping[str, object], image: Mapping[str, object]) -> dict[str, object]:
    """Return record with image, from image_entry(), as its "image" entry."""
    return {**record, "image": dict(image)}


def sidecar_bytes(record: Mapping[str, object]) -> bytes:
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def read_record(path: Path) -> Record:
    """Read what was recorded about the image at path.

    The image must exist. Its sidecar is used if there is one, because it holds
    more than the text of a PNG does. A file that has the sidecar's name but is not
    a sidecar is ignored. path can also be a sidecar itself, which does not
    need its image.

    An image's sidecar must have been written for it, or for the SVG that it is a
    preview of. This is checked by size and SHA-256, so the image can have been
    renamed. Version 1 sidecars do not identify their image and are not checked.

    Raises RequestError if the file is missing or unreadable, if the sidecar's
    layout is not supported, or if the sidecar does not belong to the image.
    """
    if not path.name:
        raise RequestError(f"Cannot read {path}: it is not a file")
    if path.suffix.lower() == SIDECAR_SUFFIX:
        try:
            entries = _sidecar_entries(path)
        except FileNotFoundError as e:
            raise RequestError(f"File not found: {path}") from e
        if entries is None:
            raise RequestError(f"Cannot read the record {path}: gemini-imagegen did not write it")
        return _sidecar_record(entries, path)
    sidecar = sidecar_of(path)
    try:
        status = path.stat()
    except (FileNotFoundError, NotADirectoryError) as e:
        raise RequestError(f"File not found: {path}{_hint_of_a_record_at(sidecar)}") from e
    except (OSError, ValueError) as e:  # ValueError: an impossible name
        raise RequestError(f"Cannot read {path}: {getattr(e, 'strerror', None) or e}") from e
    if not stat.S_ISREG(status.st_mode):
        raise RequestError(f"Cannot read {path}: it is not a file")
    try:
        entries = _sidecar_entries(sidecar)
    except FileNotFoundError:
        entries = None
    if entries is None:
        return _text_record(path)
    record = _sidecar_record(entries, sidecar)
    if record.image is not None:
        _check_is_of(record.image, path, status.st_size, sidecar)
    elif record.entries["version"] != 1:
        # Version 1 cannot say which file it was written for, so it is accepted
        # because of its name. Later versions can, and this one names no file.
        raise RequestError(
            f"{sidecar} does not say which file it is the record of, so it is not taken for "
            f"the record of {path}. If it is the record you mean, select it directly"
        )
    return record


def _check_is_of(image: RecordedImage, path: Path, size: int, sidecar: Path) -> None:
    """Raise RequestError unless the file at path is the recorded image or its preview.

    This compares sizes and SHA-256. size is that of the file at path, which is only
    read if its size matches.
    """
    candidates = [file for file in (image.file, image.preview) if file and file.size == size]
    if candidates:
        try:
            with path.open("rb") as opened:
                digest = hashlib.file_digest(opened, "sha256").hexdigest()
        except OSError as e:
            raise RequestError(f"Cannot read {path}: {e.strerror or e}") from e
        if any(file.sha256 == digest for file in candidates):
            return
    raise RequestError(
        f"{sidecar} is not the record of {path}: it was written for "
        f"{image.file.name} ({image.file.size} bytes), and this is not that file as it "
        "was saved. If it is the record you mean, select it directly"
    )


def _hint_of_a_record_at(sidecar: Path) -> str:
    """Return a hint about the file at sidecar, for the error that its image is missing.

    The hint is empty if there is no such file. The file is not read, so the hint
    does not claim that it is a sidecar.
    """
    try:
        there = stat.S_ISREG(sidecar.stat().st_mode)
    except (OSError, ValueError):
        return ""  # only report the missing image
    if not there:
        return ""
    return f". If {sidecar} is its generation record, you can select it directly"


def _sidecar_entries(path: Path) -> dict[str, object] | None:
    """Return the contents of the sidecar at path, or None if the file is not a sidecar.

    Raises FileNotFoundError if there is no file. Raises RequestError if the file
    cannot be read, because it may be a sidecar.
    """
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except OSError as e:
        raise RequestError(f"Cannot read the record {path}: {e.strerror or e}") from e
    except RecursionError as e:
        raise RequestError(f"Cannot read the record {path}: it is nested too deeply") from e
    except ValueError:  # not UTF-8, or not JSON
        return None
    if not isinstance(entries, dict) or entries.get("format") != RECORD_FORMAT:
        return None
    if _is_nested_deeper_than(_DEEPEST_NESTING, entries):
        raise RequestError(f"Cannot read the record {path}: it is nested too deeply")
    return entries


def _is_nested_deeper_than(levels: int, value: object) -> bool:
    """Return whether value, from JSON, has more than this many levels of lists and objects."""
    if not isinstance(value, dict | list):
        return False
    if levels == 0:
        return True
    inside = value.values() if isinstance(value, dict) else value
    return any(_is_nested_deeper_than(levels - 1, item) for item in inside)


def _sidecar_record(entries: dict[str, object], path: Path) -> Record:
    """Convert a sidecar's contents to a Record. Raises RequestError for an invalid layout."""
    version = entries.get("version")
    # Check the type too, because True and 1.0 are equal to 1.
    if type(version) is not int or version not in _READABLE_VERSIONS:
        raise RequestError(
            f"Cannot read the record {path}: its layout is version {version!r}, and this "
            f"gemini-imagegen reads versions {' and '.join(map(str, _READABLE_VERSIONS))}"
        )
    keys = _KEYS[version]
    missing, unknown = sorted(keys - entries.keys()), sorted(entries.keys() - keys)
    if missing or unknown:
        problem = f"it lacks '{missing[0]}'" if missing else f"it holds '{unknown[0]}'"
        raise RequestError(
            f"Cannot read the record {path}: {problem}, which is not the layout of "
            f"version {version}"
        )
    inputs, mask = entries["inputs"], entries["mask"]
    if not isinstance(inputs, list) or not isinstance(mask, str | None):
        raise RequestError(f"Cannot read the record {path}: its inputs or its mask are not files")
    model, model_id = entries["model"], entries["model_id"]
    if not isinstance(model, str) or not isinstance(model_id, str):
        raise RequestError(f"Cannot read the record {path}: its model is not a name")
    # ImageRequest checks the types of these options.
    options: dict[str, object] = {name: entries[name] for name in _PLAIN_OPTIONS}
    # Use the id, because the alias may refer to another model by now.
    options["model"] = _alias_of(model_id)
    recorded_inputs = tuple(_input_from(entry, path) for entry in inputs)
    options["inputs"] = recorded_inputs
    options["mask"] = None if mask is None else _absolute_path(mask, path)
    # Version 1 has no image entry.
    image = _image_from(
        entries.get("image"), recorded_inputs, upscale=entries["upscale"], record=path
    )
    return Record(entries, options, image=image)


def _absolute_path(written: str, record: Path) -> Path:
    """Return a path from a sidecar. Raises RequestError if it is relative.

    The directory that it would be relative to is unknown.
    """
    if not Path(written).is_absolute():
        raise RequestError(f"Cannot read the record {record}: '{written}' is not a path in full")
    return Path(written)


def _alias_of(model_id: object) -> object:
    """Return the current alias of a model id, or the id itself if there is none."""
    return _ALIASES.get(model_id, model_id) if isinstance(model_id, str) else model_id


_ALIASES = {spec.model_id: alias for alias, spec in MODEL_SPECS.items()}


def _text_record(path: Path) -> Record:
    """Read the record in a PNG's text.

    The record is empty for any other image, and for a PNG from another program. Some
    programs store a prompt under the same key.
    """
    try:
        with Image.open(path) as image:
            # Other formats use some of the same keys for their own entries.
            text = _text_of(image, path) if isinstance(image, PngImageFile) else {}
            ours = "record_version" in text or text.get("model", "").startswith(_MODEL_ID_PREFIXES)
            entries = {key: text[key] for key in METADATA_KEYS if key in text} if ours else {}
    except FileNotFoundError as e:
        raise RequestError(f"File not found: {path}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {path} as an image: {e}") from e
    lacks: tuple[str, ...] = ("inputs",) if "inputs" in entries or "upscale" in entries else ()
    if "mask_edit" in entries:
        lacks = ("inputs", "mask")
    options = _options_from_text(entries, path)
    unrecorded_options = (
        ()
        if "record_version" in entries
        else tuple(name for name in _DEFAULTS_IN_TEXT if name not in options)
    )
    return Record(entries, options, lacks, unrecorded_options=unrecorded_options)


def _text_of(image: PngImageFile, path: Path) -> Mapping[str, str]:
    """Return all the text in a PNG. path is the file that image was opened from.

    Pillow only reads text after the image data when it decodes the pixels, which
    is slow for a large image. Few files have any, so check for it first. Only
    strings are returned, because image.info also holds other entries, such as a
    background colour.
    """
    if _has_trailing_text(path):
        return dict(image.text)
    return {
        key: value
        for key, value in image.info.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _has_trailing_text(path: Path) -> bool:
    """Return whether a PNG has text after its image data. Only reads the chunk headers."""
    with path.open("rb") as file:
        file.seek(len(_PNG_SIGNATURE))
        past_pixels = False
        while len(head := file.read(8)) == 8:
            length, kind = struct.unpack(">I4s", head)
            if kind == b"IDAT":
                past_pixels = True
            elif past_pixels and kind in _TEXT_CHUNKS:
                return True
            elif kind == b"IEND":
                # Anything after this is not part of the PNG.
                break
            # Skip the chunk's data and checksum.
            file.seek(length + 4, os.SEEK_CUR)
    return False


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_TEXT_CHUNKS = (b"tEXt", b"zTXt", b"iTXt")


def _metadata_error(text: Mapping[str, object]) -> str | None:
    """Return what is wrong with version 2 text, or None if it is valid.

    A missing entry means that the option had its default value. Damaged text
    could therefore lead to a different request without any warning.
    """
    if "model" not in text:
        return "it names no model"
    for key, word in _MARKERS.items():
        if key in text and text[key] != word:
            return f"its {key} is '{text[key]}', not '{word}'"
    if "inputs" in text and not re.fullmatch("[1-9][0-9]*", str(text["inputs"])):
        return f"its count of inputs is '{text['inputs']}'"
    for key in ("mask_edit", "upscale"):
        if key in text and "inputs" not in text:
            return f"it has '{key}' and no count of inputs"
    if "prompt" not in text and "upscale" not in text:
        return "it has no prompt"
    return None


def _number_or_text(text: str) -> float | str:
    """Return text as a number, or unchanged if it is not one.

    ImageRequest rejects unchanged text, but only if the value is used.
    """
    try:
        return float(text)
    except ValueError:
        return text


def _options_from_text(text: Mapping[str, object], path: Path) -> dict[str, object]:
    """Convert the text of the PNG at path to options for ImageRequest.

    The text never names the inputs, the mask, the number or the output format, so
    they are left out. In version 2, any other option that is missing had its
    default value. That default is returned, so that no other source sets the
    option. In older text the value is unknown, so the option is left out. The
    aspect ratio is the one that was sent, or None. ImageRequest validates the
    values.

    Raises RequestError if the version is newer than this code supports, or if
    version 2 text is invalid.
    """
    version = text.get("record_version")
    if version not in (None, METADATA_VERSION):
        raise RequestError(
            f"Cannot read what {path} records: it is version {version} of that text, and "
            f"this gemini-imagegen reads up to version {METADATA_VERSION}"
        )
    fault = None if version is None else _metadata_error(text)
    if fault is not None:
        raise RequestError(
            f"Cannot read what {path} records: {fault}, which is not what version {version} "
            "of that text holds"
        )
    options = {
        key: text[key]
        for key in ("prompt", "aspect_ratio", "image_size", "thinking_level")
        if key in text
    }
    if "model" in text:
        options["model"] = _alias_of(text["model"])
        # The text names the ratio if one was sent. If it does not, set None, so that
        # the config file does not supply one.
        options.setdefault("aspect_ratio", None)
    if "temperature" in text:
        options["temperature"] = _number_or_text(str(text["temperature"]))
    for option, (key, word) in _FLAGS_IN_TEXT.items():
        if text.get(key) == word:
            options[option] = True
    if version is not None:
        options = {**_DEFAULTS_IN_TEXT, **options}
    return options
