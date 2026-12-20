"""The record kept with an image of the request that made it.

A sidecar, the JSON file beside an image saved with one, holds the request's
options as they were asked for, so that the request can be made again. A PNG
this package converts to holds, in its text, what was sent; its inputs are
not named there.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from PIL import Image

from ._images import UNREADABLE_IMAGE
from .errors import RequestError
from .inputs import YouTubeVideo
from .models import MODEL_SPECS
from .request import DEFAULT_ASPECT_RATIO, METADATA_KEYS, ImageOptions, ImageRequest

__all__ = [
    "RECORD_VERSION",
    "SIDECAR_SUFFIX",
    "Record",
    "read_record",
    "record_of",
    "sidecar_bytes",
    "sidecar_of",
]

# What a sidecar says its layout is. A change that an older reader would get
# wrong takes the next number.
RECORD_VERSION = 1
SIDECAR_SUFFIX = ".json"
# The options a sidecar can name: all of a request's but number, which is
# about the run and not about any one image of it.
_RECORDED_OPTIONS = tuple(
    name for name in ("prompt", *ImageOptions.__annotations__) if name != "number"
)
# The options a PNG's text states as a word under a key of its own.
_FLAGS_IN_TEXT = {
    "google_search": ("google_search", "true"),
    "transparent": ("background", "transparent"),
    "svg": ("svg_preview", "true"),
    "upscale": ("upscale", "true"),
}


@dataclass(frozen=True)
class Record:
    """What a file says of the request that made an image.

    Attributes:
        entries: What the file holds, as it holds it, for showing; empty if it
            records nothing.
        options: The prompt and options that ImageRequest takes to make the
            request again, as far as the file names them.
    """

    entries: Mapping[str, object]
    options: Mapping[str, object]


def sidecar_of(image: Path) -> Path:
    """Where the sidecar of the image at this path is: beside it, under its name."""
    return image.with_suffix(SIDECAR_SUFFIX)


def record_of(request: ImageRequest) -> dict[str, object]:
    """What a sidecar holds for an image request made.

    That is its layout's version, the model's id, and each option that is not
    at its default, under the option's own name and as it was asked for. The
    model is always named, since the default can change. A file is named by
    its whole path, so that the record still finds it from another directory.
    """
    record: dict[str, object] = {"version": RECORD_VERSION}
    for field in fields(request):
        name, value = field.name, getattr(request, field.name)
        if name == "model":
            record |= {"model": value, "model_id": request.model_id}
        elif name == "inputs":
            if value:
                record[name] = [
                    item.url if isinstance(item, YouTubeVideo) else _whole(item.path)
                    for item in value
                ]
        elif name == "mask":
            if value is not None:
                record[name] = _whole(value)
        elif name in _RECORDED_OPTIONS and value != field.default:
            record[name] = value
    return record


def _whole(path: Path) -> str:
    return str(path.absolute())


def sidecar_bytes(record: Mapping[str, object]) -> bytes:
    """record as the contents of a sidecar file."""
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def read_record(path: Path) -> Record:
    """What was recorded about the image at path.

    Its sidecar is read if it has one, since that holds the most; otherwise
    the image's own text is. path can also be the sidecar itself. A file
    beside the image that has the sidecar's name but is not one is passed
    over.

    Raises RequestError if the file is missing or cannot be read, or is a
    sidecar in a layout this version does not know.
    """
    if path.suffix.lower() == SIDECAR_SUFFIX:
        return _sidecar_record(path)
    try:
        return _sidecar_record(sidecar_of(path))
    except _NotASidecarError:
        return _text_record(path)


class _NotASidecarError(RequestError):
    """The file is not there, or is not a sidecar this package wrote."""


def _sidecar_record(path: Path) -> Record:
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise _NotASidecarError(f"File not found: {path}") from e
    except (OSError, ValueError) as e:  # ValueError: not UTF-8, or not JSON
        raise _NotASidecarError(f"Cannot read the record {path}: {e}") from e
    if not isinstance(entries, dict) or "version" not in entries:
        raise _NotASidecarError(f"Cannot read the record {path}: gemini-imagegen did not write it")
    if entries["version"] != RECORD_VERSION:
        raise RequestError(
            f"Cannot read the record {path}: its layout is version {entries['version']}, "
            f"and this gemini-imagegen reads version {RECORD_VERSION}"
        )
    options = {name: entries[name] for name in _RECORDED_OPTIONS if name in entries}
    return Record(entries, options)


def _text_record(path: Path) -> Record:
    try:
        with Image.open(path) as image:
            entries = {key: image.info[key] for key in METADATA_KEYS if key in image.info}
    except FileNotFoundError as e:
        raise RequestError(f"File not found: {path}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {path} as an image: {e}") from e
    return Record(entries, _options_from_text(entries))


def _options_from_text(text: Mapping[str, object]) -> dict[str, object]:
    """The options of the request whose metadata() a PNG holds as text.

    What the text does not say is left out, for the defaults to fill: it
    names neither the inputs nor the mask, nor the output format. The values
    are passed on as they are for ImageRequest to check, but a model is named
    by its alias if it still has one.

    Raises RequestError if the temperature is not a number.
    """
    options = {
        key: text[key]
        for key in ("prompt", "aspect_ratio", "image_size", "thinking_level")
        if key in text
    }
    # The text holds the ratio that was sent, so the default may be one
    # nobody asked for. Leaving it out asks for the same image, except of a
    # mask edit or an upscale, which keep their input's shape without one.
    keeps_shape = "mask_edit" in text or "upscale" in text
    if options.get("aspect_ratio") == DEFAULT_ASPECT_RATIO and not keeps_shape:
        del options["aspect_ratio"]
    if "model" in text:
        aliases = {spec.model_id: alias for alias, spec in MODEL_SPECS.items()}
        options["model"] = aliases.get(str(text["model"]), text["model"])
    if "temperature" in text:
        try:
            options["temperature"] = float(str(text["temperature"]))
        except ValueError as e:
            raise RequestError(
                f"The recorded temperature is not a number: '{text['temperature']}'"
            ) from e
    for option, (key, word) in _FLAGS_IN_TEXT.items():
        if text.get(key) == word:
            options[option] = True
    return options
