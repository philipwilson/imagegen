"""Reads and writes the files that hold records: sidecars, and PNGs with a record as text."""

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from ._images import UNREADABLE_IMAGE
from .errors import RequestError
from .naming import SIDECAR_SUFFIX
from .old_records import record_of_text
from .records import RECORD_FORMAT, Record, RecordedImage, parse_record, shareable

__all__ = ["png_text", "read_record", "sidecar_bytes", "sidecar_of"]


def sidecar_of(image: Path) -> Path:
    """Return the path of an image's sidecar: the same name, ending in .json."""
    return image.with_suffix(SIDECAR_SUFFIX)


def sidecar_bytes(record: Mapping[str, object]) -> bytes:
    """Return the contents of a sidecar. Raises UnicodeEncodeError if a path has no UTF-8 form."""
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def png_text(record: Mapping[str, object]) -> dict[str, str]:
    """Return the text to store in a PNG, by key: the record without its input files."""
    return {RECORD_FORMAT: json.dumps(shareable(record), ensure_ascii=False)}


def read_record(path: Path) -> Record:
    """Read what was recorded about the image at path, which can also be a sidecar itself.

    The image must exist. Its sidecar is used if there is one, because it holds more than
    a PNG does. That sidecar must have been written for this image, or for the SVG that
    it is a preview of. A file that only has the sidecar's name is ignored.

    The record is empty if nothing was recorded. Raises RequestError if the file is
    missing or unreadable, or if its record is invalid or belongs to another image.
    """
    size = _size_of(path)
    if path.suffix.lower() == SIDECAR_SUFFIX:
        record = _in_sidecar(path)
        if record is None:
            raise RequestError(f"Cannot read the record {path}: gemini-imagegen did not write it")
        return record
    sidecar = sidecar_of(path)
    record = _in_sidecar(sidecar)
    if record is None:
        return _in_png(path)
    if record.image is None or not _is_of(record.image, path, size):
        written_for = "no file" if record.image is None else record.image.file.name
        raise RequestError(
            f"{sidecar} is not the record of {path}: it was written for {written_for}, and "
            "this is not that file as it was saved. If it is the record you mean, select it "
            "directly"
        )
    return record


def _size_of(path: Path) -> int:
    """Return the size of the file at path. Raises RequestError if there is none."""
    try:
        status = path.stat()
    except (FileNotFoundError, NotADirectoryError) as e:
        hint = ""
        if path.name and os.path.isfile(sidecar_of(path)):  # noqa: PTH113 - never raises
            hint = f". If {sidecar_of(path)} is its record, you can select it directly"
        raise RequestError(f"File not found: {path}{hint}") from e
    except (OSError, ValueError) as e:  # ValueError: an impossible name
        raise RequestError(f"Cannot read {path}: {getattr(e, 'strerror', None) or e}") from e
    if not stat.S_ISREG(status.st_mode):
        raise RequestError(f"Cannot read {path}: it is not a file")
    return status.st_size


def _is_of(image: RecordedImage, path: Path, size: int) -> bool:
    """Return whether the file at path, of this size, is the recorded image or its preview.

    The file is only read if its size matches.
    """
    candidates = [file for file in (image.file, image.preview) if file and file.size == size]
    if not candidates:
        return False
    try:
        with path.open("rb") as opened:
            digest = hashlib.file_digest(opened, "sha256").hexdigest()
    except OSError as e:
        raise RequestError(f"Cannot read {path}: {e.strerror or e}") from e
    return any(file.sha256 == digest for file in candidates)


def _in_sidecar(path: Path) -> Record | None:
    """Return the record in the sidecar at path, or None if there is no sidecar there."""
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    except OSError as e:
        raise RequestError(f"Cannot read the record {path}: {e.strerror or e}") from e
    return _record_in(text, f"the record {path}")


def _in_png(path: Path) -> Record:
    """Return the record in the text of the image at path, which is empty if it has none."""
    try:
        with Image.open(path) as image:
            if not isinstance(image, PngImageFile):
                return Record({}, {})
            written = image.info.get(RECORD_FORMAT)
            # Text can also follow the pixels, where an editor may have moved it. Pillow only
            # finds it there by decoding them.
            text = {} if isinstance(written, str) else dict(image.text)
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {path} as an image: {e}") from e
    written = text.get(RECORD_FORMAT, written)
    if not isinstance(written, str):
        return record_of_text(text) or Record({}, {})
    record = _record_in(written, f"the record in {path}")
    if record is None:
        raise RequestError(f"Cannot read the record in {path}: gemini-imagegen did not write it")
    # Anyone can have made the image, and --like sends the files that a record names.
    if record.options.get("inputs") or record.options.get("mask"):
        raise RequestError(
            f"Cannot read the record in {path}: it names files, which a record in an image "
            "never does"
        )
    return record


def _record_in(text: str, source: str) -> Record | None:
    """Return the record that text holds, or None if it is something else.

    source describes the text in the RequestError for an invalid record.
    """
    try:
        entries = json.loads(text)
        if not isinstance(entries, dict) or entries.get("format") != RECORD_FORMAT:
            return None
        return parse_record(entries)
    except json.JSONDecodeError:
        return None
    except RecursionError as e:
        raise RequestError(f"Cannot read {source}: it is nested too deeply") from e
    except ValueError as e:
        raise RequestError(f"Cannot read {source}: {e}") from e
