"""The record kept with an image of the request that made it.

A sidecar, the JSON file beside an image saved with one, holds every option
of the request, so that the request can be made again. Its layout is written
out here, field by field: it is a file format, and outlives the code.

A PNG this package converts to holds, in its text, what was sent; it says
how many inputs there were and not which.
"""

import json
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ._images import UNREADABLE_IMAGE
from .errors import RequestError
from .inputs import ImageFile, Input, PdfFile, VideoFile, YouTubeVideo
from .models import MODEL_SPECS
from .request import METADATA_KEYS, ImageRequest

__all__ = [
    "RECORD_FORMAT",
    "RECORD_VERSION",
    "SIDECAR_SUFFIX",
    "Record",
    "read_record",
    "record_of",
    "sidecar_bytes",
    "sidecar_of",
]

# What marks a JSON file as a sidecar, and which layout it has. A change to
# the layout that an older reader would get wrong takes the next number.
RECORD_FORMAT = "gemini-imagegen-record"
RECORD_VERSION = 1
SIDECAR_SUFFIX = ".json"
# The options a sidecar holds as they are given to ImageRequest. It also
# holds the model, the inputs and the mask, each in a form of its own, and
# not the number, which is about the run and not about any one image of it.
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
_KEYS = frozenset({"format", "version", "model", "model_id", "inputs", "mask", *_PLAIN_OPTIONS})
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
        lacks: The options the request had that the file does not name:
            'inputs' or 'mask', for a PNG's text, which says only that there
            were some. The request cannot be made again without them.
    """

    entries: Mapping[str, object]
    options: Mapping[str, object]
    lacks: tuple[str, ...] = ()


def sidecar_of(image: Path) -> Path:
    """Where the sidecar of the image at this path is: beside it, under its name."""
    return image.with_suffix(SIDECAR_SUFFIX)


def record_of(request: ImageRequest) -> dict[str, object]:
    """What a sidecar holds for an image that request made.

    Every option is named, at its default or not, so that reading the record
    does not depend on what the defaults are by then. The model is named by
    its alias and its id. A file is named by its whole path, so that the
    record still finds it from another directory.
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
    }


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
    """The input a sidecar's entry describes. Raises RequestError if it describes none."""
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


def sidecar_bytes(record: Mapping[str, object]) -> bytes:
    """record as the contents of a sidecar file."""
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def read_record(path: Path) -> Record:
    """What was recorded about the image at path.

    Its sidecar is read if it has one, since that holds the most; otherwise
    the image's own text is, if it is a PNG. A file beside the image that
    has the sidecar's name but is not one (it does not say it is a
    RECORD_FORMAT) is passed over.

    The image has to be there: it is what was chosen, and a sidecar that
    has lost its image is not taken for it. path can also be the sidecar
    itself, which is read whether its image is there or not. That a
    sidecar beside an image is that image's is taken from the name alone:
    a version 1 sidecar says nothing of the file it was written for.

    Raises RequestError if the file is missing or cannot be read, or is a
    sidecar that does not have the layout this version writes.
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
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError) as e:
        raise RequestError(f"File not found: {path}{_hint_of_a_record_at(sidecar)}") from e
    except (OSError, ValueError) as e:  # ValueError: a name no disk can hold
        raise RequestError(f"Cannot read {path}: {getattr(e, 'strerror', None) or e}") from e
    if not stat.S_ISREG(mode):
        raise RequestError(f"Cannot read {path}: it is not a file")
    try:
        entries = _sidecar_entries(sidecar)
    except FileNotFoundError:
        entries = None
    return _text_record(path) if entries is None else _sidecar_record(entries, sidecar)


def _hint_of_a_record_at(sidecar: Path) -> str:
    """What to add about the file at sidecar when its image is missing; nothing if none is there.

    Whether the file is a record is not looked into, and is not claimed.
    """
    try:
        there = stat.S_ISREG(sidecar.stat().st_mode)
    except (OSError, ValueError):
        return ""  # the image is what is missing, whatever is wrong here
    if not there:
        return ""
    return f". If {sidecar} is its generation record, you can select it directly"


def _sidecar_entries(path: Path) -> dict[str, object] | None:
    """What the sidecar at path holds; None if the file there is something else.

    Raises FileNotFoundError if there is no file, and RequestError if there
    is one that cannot be read: it may be the record.
    """
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except OSError as e:
        raise RequestError(f"Cannot read the record {path}: {e.strerror or e}") from e
    except ValueError:  # not UTF-8, or not JSON
        return None
    if not isinstance(entries, dict) or entries.get("format") != RECORD_FORMAT:
        return None
    return entries


def _sidecar_record(entries: dict[str, object], path: Path) -> Record:
    """The record a sidecar's entries make. Raises RequestError unless they have its layout."""
    version = entries.get("version")
    # An integer and nothing like one: True and 1.0 are both 1 to ==.
    if type(version) is not int or version != RECORD_VERSION:
        raise RequestError(
            f"Cannot read the record {path}: its layout is version {version!r}, "
            f"and this gemini-imagegen reads version {RECORD_VERSION}"
        )
    missing, unknown = sorted(_KEYS - entries.keys()), sorted(entries.keys() - _KEYS)
    if missing or unknown:
        problem = f"it lacks '{missing[0]}'" if missing else f"it holds '{unknown[0]}'"
        raise RequestError(
            f"Cannot read the record {path}: {problem}, which is not the layout of "
            f"version {RECORD_VERSION}"
        )
    inputs, mask = entries["inputs"], entries["mask"]
    if not isinstance(inputs, list) or not isinstance(mask, str | None):
        raise RequestError(f"Cannot read the record {path}: its inputs or its mask are not files")
    model, model_id = entries["model"], entries["model_id"]
    if not isinstance(model, str) or not isinstance(model_id, str):
        raise RequestError(f"Cannot read the record {path}: its model is not a name")
    # The other options are as ImageRequest takes them, and it checks their types.
    options: dict[str, object] = {name: entries[name] for name in _PLAIN_OPTIONS}
    # By the id: an alias can come to mean another model.
    options["model"] = _alias_of(model_id)
    options["inputs"] = tuple(_input_from(entry, path) for entry in inputs)
    options["mask"] = None if mask is None else _absolute_path(mask, path)
    return Record(entries, options)


def _absolute_path(written: str, record: Path) -> Path:
    """A path a sidecar names. Raises RequestError unless it is whole.

    A sidecar is read from wherever its image has got to, so a path that
    started from the directory of the day would name some other file.
    """
    if not Path(written).is_absolute():
        raise RequestError(f"Cannot read the record {record}: '{written}' is not a path in full")
    return Path(written)


def _alias_of(model_id: object) -> object:
    """The alias the model with this id has now; the id itself if it has none any more."""
    return _ALIASES.get(model_id, model_id) if isinstance(model_id, str) else model_id


_ALIASES = {spec.model_id: alias for alias, spec in MODEL_SPECS.items()}


def _text_record(path: Path) -> Record:
    """The record in the text of the PNG at path; an empty one for any other image."""
    try:
        with Image.open(path) as image:
            # Other formats have entries of their own under some of the same keys.
            info = image.info if image.format == "PNG" else {}
            entries = {key: info[key] for key in METADATA_KEYS if key in info}
    except FileNotFoundError as e:
        raise RequestError(f"File not found: {path}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {path} as an image: {e}") from e
    lacks: tuple[str, ...] = ("inputs",) if "inputs" in entries or "upscale" in entries else ()
    if "mask_edit" in entries:
        lacks = ("inputs", "mask")
    return Record(entries, _options_from_text(entries), lacks)


def _options_from_text(text: Mapping[str, object]) -> dict[str, object]:
    """The options of the request whose metadata() a PNG holds as text.

    What the text does not say is left out: it names neither the inputs nor
    the mask, nor the output format. The aspect ratio is the one that was
    sent, whether or not it was asked for, and None if none was. The values
    are passed on as they are for ImageRequest to check.

    Raises RequestError if the temperature is not a number.
    """
    options = {
        key: text[key]
        for key in ("prompt", "aspect_ratio", "image_size", "thinking_level")
        if key in text
    }
    if "model" in text:
        options["model"] = _alias_of(text["model"])
        # A request's text always says the ratio that was sent. Saying none,
        # it sent none, which is a choice and not a gap for a config file to fill.
        options.setdefault("aspect_ratio", None)
    if "temperature" in text:
        try:
            options["temperature"] = float(str(text["temperature"]))
        except ValueError as e:
            raise RequestError(
                f"The recorded temperature is not a number: '{text['temperature']}'",
                ("temperature",),
            ) from e
    for option, (key, word) in _FLAGS_IN_TEXT.items():
        if text.get(key) == word:
            options[option] = True
    return options
