"""The record kept with an image of the request that made it.

A PNG this package converts to holds it in its text; with a sidecar asked
for, a JSON file beside each image holds it too, with the inputs and the mask.
"""

import json
from collections.abc import Mapping
from pathlib import Path

from PIL import Image

from ._images import UNREADABLE_IMAGE
from .errors import RequestError
from .request import METADATA_KEYS, RECORD_KEYS

__all__ = ["SIDECAR_SUFFIX", "read_record", "sidecar_bytes"]

# A sidecar is named as its image is, with this in place of the extension.
SIDECAR_SUFFIX = ".json"


def sidecar_bytes(record: Mapping[str, object]) -> bytes:
    """record as the contents of a sidecar file."""
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def read_record(path: Path) -> dict[str, object]:
    """What was recorded about the image at path; empty if nothing was.

    Its sidecar is read if it has one, since that holds the most; otherwise
    the image's own text is. path can also be the sidecar itself. Only the
    entries this package writes are returned: a file can hold other text.

    Raises RequestError if the file is missing or cannot be read.
    """
    is_sidecar = path.suffix.lower() == SIDECAR_SUFFIX
    sidecar = path if is_sidecar else path.with_suffix(SIDECAR_SUFFIX)
    if is_sidecar or sidecar.is_file():
        return _read_sidecar(sidecar)
    try:
        with Image.open(path) as image:
            return {key: image.info[key] for key in METADATA_KEYS if key in image.info}
    except FileNotFoundError as e:
        raise RequestError(f"File not found: {path}") from e
    except UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read {path} as an image: {e}") from e


def _read_sidecar(path: Path) -> dict[str, object]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise RequestError(f"File not found: {path}") from e
    except (OSError, ValueError) as e:  # ValueError: not UTF-8, or not JSON
        raise RequestError(f"Cannot read the record {path}: {e}") from e
    if not isinstance(record, dict):
        raise RequestError(f"Cannot read the record {path}: it is not a JSON object")
    return {key: record[key] for key in RECORD_KEYS if key in record}
