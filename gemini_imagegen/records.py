"""The record kept with an image of the request that made it.

A sidecar, the JSON file beside an image saved with one, holds every option
of the request, so that the request can be made again. Its layout is written
out here, field by field: it is a file format, and outlives the code.

A sidecar also says which file it was written for and where that image
stood in its response, so that the record of one image is not taken for
another's.

A PNG this package converts to holds, in its text, what was sent; it says
how many inputs there were and not which. From version 2 of that text, what
it does not say was left at its default; older text does not tell an option
left alone from one it had no word for.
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

# What marks a JSON file as a sidecar, and which layout it has. A change to
# the layout that an older reader would get wrong takes the next number.
RECORD_FORMAT = "gemini-imagegen-record"
#
# Version 1 holds the request alone. Version 2 adds "image": the file the
# sidecar was written for, or null in a record of no file in particular.
RECORD_VERSION = 2
SIDECAR_SUFFIX = ".json"
# What an SVG is saved as: the one kind of image a sidecar names a preview of.
SVG_SUFFIX = ".svg"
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
_KEYS_OF_VERSION_1 = frozenset(
    {"format", "version", "model", "model_id", "inputs", "mask", *_PLAIN_OPTIONS}
)
_KEYS = {1: _KEYS_OF_VERSION_1, 2: _KEYS_OF_VERSION_1 | {"image"}}
_READABLE_VERSIONS = tuple(sorted(_KEYS))
_SHA256 = re.compile(r"[0-9a-f]{64}")
# The options a PNG's text names only when they are set, and what each is
# when the text, being whole, does not name it.
_DEFAULTS_IN_TEXT: dict[str, object] = {
    "temperature": None,
    "image_size": None,
    "thinking_level": None,
    "google_search": False,
    "transparent": False,
    "svg": False,
    "upscale": False,
}
# The options a PNG's text states as a word under a key of its own.
_FLAGS_IN_TEXT = {
    "google_search": ("google_search", "true"),
    "transparent": ("background", "transparent"),
    "svg": ("svg_preview", "true"),
    "upscale": ("upscale", "true"),
}
# Every key of that text whose one value is a word, and the word.
_MARKERS = {**dict(_FLAGS_IN_TEXT.values()), "mask_edit": "true"}


@dataclass(frozen=True)
class RecordedFile:
    """A file as a sidecar knows it: by its name when written, its size and its SHA-256."""

    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class RecordedImage:
    """What a sidecar says of the image it was written for.

    Attributes:
        file: The image file.
        preview: The raster preview of an SVG, which shares the sidecar.
        position: Where the image stood among those its response returned,
            from 1, and returned: how many there were.
        source: The input an upscaled image is the enlarged copy of; None
            if it is not an upscale, or which input it came from was not known.
        converted: Whether the file was re-encoded here.
    """

    file: RecordedFile
    preview: RecordedFile | None
    position: int
    returned: int
    source: Path | None
    converted: bool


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
        unrecorded_options: The options the file is silent about without that meaning
            they were left at their defaults: for a PNG's text from before
            its version 2. Whatever else sets one of them is not
            contradicted by the record, and is not confirmed by it either.
        image: The file a sidecar was written for; None for a PNG's text,
            a version 1 sidecar and a record of no file in particular.
    """

    entries: Mapping[str, object]
    options: Mapping[str, object]
    lacks: tuple[str, ...] = ()
    image: RecordedImage | None = None
    unrecorded_options: tuple[str, ...] = ()


def sidecar_of(image: Path) -> Path:
    """Where the sidecar of the image at this path is: beside it, under its name."""
    return image.with_suffix(SIDECAR_SUFFIX)


def record_of(request: ImageRequest) -> dict[str, object]:
    """What a sidecar holds of request; with_image() adds the file it is written for.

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
    """What a sidecar says of the image it is written for: the "image" of a record.

    name and data are the file's; preview is the name and data of an SVG's
    raster preview. source is the path of the input an upscaled image is
    of, as the record names it (see source_at): a path worked out now
    could be another file's, the working directory having moved. A file is
    known again by its size and SHA-256, so the record still fits an image
    that has been renamed, and no longer fits one that has been edited.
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
    """The path record gives the input in this place, from 1: what an upscale's image is of."""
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
    """The image a sidecar's "image" describes; None if it says it is of no file.

    Raises RequestError unless it is what image_entry() writes: a place
    among the images returned, and a source only where one is known, which
    is the input in that place of an upscale that returned an image for
    each. The source decides which file is sent again, so one that the
    rest of the record does not bear out is not believed.
    """
    if entry is None:
        return None
    wrong = RequestError(f"Cannot read the record {record}: its image is not described")
    keys = {"file", "bytes", "sha256", "position", "returned", "source", "converted", "preview"}
    if not isinstance(entry, dict) or entry.keys() != keys:
        raise wrong
    file = _recorded_file(entry)
    preview = entry["preview"]
    if preview is not None:
        if not isinstance(preview, dict) or preview.keys() != {"file", "bytes", "sha256"}:
            raise wrong
        preview = _recorded_file(preview)
        # Only an SVG is saved with a preview. One named for any other image
        # would be a second file the record could be taken for.
        if preview is None or file is None or not file.name.lower().endswith(SVG_SUFFIX):
            raise wrong
    position, returned, converted = entry["position"], entry["returned"], entry["converted"]
    if (
        file is None
        or type(position) is not int
        or type(returned) is not int
        or not 1 <= position <= returned
        or not isinstance(converted, bool)
        or not isinstance(entry["source"], str | None)
    ):
        raise wrong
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


def with_image(record: Mapping[str, object], image: Mapping[str, object]) -> dict[str, object]:
    """record as it is written beside the file that image, an image_entry(), describes."""
    return {**record, "image": dict(image)}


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
    itself, which is read whether its image is there or not.

    A sidecar beside an image is checked to be that image's: it gives the
    size and SHA-256 of the file it was written for, and of an SVG's
    preview, and the image has to be one of those, whatever it is called
    now. A sidecar that names no file is not taken for any image's. A
    version 1 sidecar says nothing of its file, and is taken for the
    image's by its name alone.

    Raises RequestError if the file is missing or cannot be read, is a
    sidecar in a layout that is not read here, or is an image whose sidecar
    is not its own.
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
    except (OSError, ValueError) as e:  # ValueError: a name no disk can hold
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
        # Version 1 never said which file it was written for, and is read as
        # the record of the image beside it. Later ones can say, and one that
        # does not is the record of no file in particular.
        raise RequestError(
            f"{sidecar} does not say which file it is the record of, so it is not taken for "
            f"the record of {path}. If it is the record you mean, select it directly"
        )
    return record


def _check_is_of(image: RecordedImage, path: Path, size: int, sidecar: Path) -> None:
    """Raise RequestError unless the file at path is the one the sidecar was written for.

    The image or, for an SVG, its preview, whatever the file is called now.
    size is the file's: it is read, to be compared, only if that fits.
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
    # The other options are as ImageRequest takes them, and it checks their types.
    options: dict[str, object] = {name: entries[name] for name in _PLAIN_OPTIONS}
    # By the id: an alias can come to mean another model.
    options["model"] = _alias_of(model_id)
    recorded_inputs = tuple(_input_from(entry, path) for entry in inputs)
    options["inputs"] = recorded_inputs
    options["mask"] = None if mask is None else _absolute_path(mask, path)
    # Version 1 says nothing of the file it was written for.
    image = _image_from(
        entries.get("image"), recorded_inputs, upscale=entries["upscale"], record=path
    )
    return Record(entries, options, image=image)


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
            text = _text_of(image, path) if isinstance(image, PngImageFile) else {}
            entries = {key: text[key] for key in METADATA_KEYS if key in text}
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
    """All the text of the PNG open as image, which is the file at path.

    Pillow has read the text that comes before the image data, and reads
    what comes after it only along with the pixels. Few files have any
    there, and a large image takes a while to decode, so the file is looked
    through first for whether this one does. A PNG has other entries under
    some of the same keys, a background colour for one, which are not text.
    """
    if _has_trailing_text(path):
        return dict(image.text)
    return {
        key: value
        for key, value in image.info.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _has_trailing_text(path: Path) -> bool:
    """Whether the PNG at path has a chunk of text after its image data; no chunk is read."""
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
                # Whatever follows is not part of the PNG.
                break
            # Its data, and the checksum after it.
            file.seek(length + 4, os.SEEK_CUR)
    return False


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_TEXT_CHUNKS = (b"tEXt", b"zTXt", b"iTXt")


def _metadata_error(text: Mapping[str, object]) -> str | None:
    """What text has that no request of version 2 writes, or None if it is as one writes it.

    Text of that version is taken at its word about what was left alone, so
    it has to be all there: with a word missing or misspelt, the request
    made again would be another one, and nothing would say so.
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


def _options_from_text(text: Mapping[str, object], path: Path) -> dict[str, object]:
    """The options of the request whose metadata() the PNG at path holds as text.

    It names neither the inputs nor the mask, nor the output format, and
    they are left out. Of the options it can name, text of version 2 is
    whole: one it does not name was left at its default, and is given here
    as that default, so that nothing else fills it in. Older text has no
    version, and what it does not name is left out. The aspect ratio is the one that was
    sent, whether or not it was asked for, and None if none was. The values
    are passed on as they are for ImageRequest to check.

    Raises RequestError if the temperature is not a number, if the text is
    of a version later than this reads, or if it is of version 2 and not as
    a request writes it.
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
    if version is not None:
        options = {**_DEFAULTS_IN_TEXT, **options}
    return options
