"""Fakes and helpers shared by the test modules."""

import base64
import io
import json
import struct
from collections.abc import Sequence
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import google.auth
from google.genai import types
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import (
    ImageRequest,
    NoImageKind,
    RequestOutcome,
    SavedImage,
    UnsavedImage,
)
from gemini_imagegen.answer import ReturnedImage, read_answer
from gemini_imagegen.naming import timed_name
from gemini_imagegen.output import OutputFiles, WriteError, longest_expected_end
from gemini_imagegen.record_files import png_text, sidecar_bytes, sidecar_of
from gemini_imagegen.records import RecordedFile, RecordedImage, record_of, with_image
from gemini_imagegen.reservation import reserve


def png_with_text(path: Path, **text: str) -> Path:
    """Save a small PNG with these text entries at path."""
    pnginfo = PngInfo()
    for key, value in text.items():
        pnginfo.add_text(key, value)
    Image.new("RGB", (4, 4)).save(path, pnginfo=pnginfo)
    return path


def png_recording(path: Path, request: ImageRequest) -> Path:
    """Save a small PNG at path that holds the record of request."""
    return png_with_text(path, **png_text(record_of(request)))


def text_moved_after_pixels(image: Path, *only: str) -> Path:
    """Move text entries of a PNG after its image data, where an editor may put them.

    Moves the entries with the keys in only, or all entries if there are none.
    """
    data = image.read_bytes()
    chunks, at = [], 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        chunks.append(data[at : at + 12 + length])
        at += 12 + length
    moved = [
        chunk
        for chunk in chunks
        if chunk[4:8] in (b"tEXt", b"zTXt", b"iTXt")
        and (not only or chunk[8:].split(b"\0")[0].decode() in only)
    ]
    kept = [chunk for chunk in chunks if chunk not in moved]
    image.write_bytes(data[:8] + b"".join([*kept[:-1], *moved, kept[-1]]))
    return image


# The function itself: conftest.py blocks the name that create_client() uses.
load_default_credentials = google.auth.default


def png_bytes(color="red", mode="RGB", size=(4, 4)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def blob_part(data, mime_type="image/png"):
    """Return a response part holding data, as the SDK does."""
    return types.Part(inline_data=types.Blob(data=data, mime_type=mime_type))


def image_part(color="red"):
    return blob_part(png_bytes(color))


def svg_part():
    data = b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"/>'
    return blob_part(data, "image/svg+xml")


def jpeg_part():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="JPEG")
    return blob_part(buf.getvalue(), "image/jpeg")


def response(*parts):
    """Return a generate_content response with one candidate holding parts."""
    return response_of(parts)


def response_of(*candidates):
    """Return a generate_content response with several candidates, each a list of parts."""
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=list(parts)), finish_reason=types.FinishReason.STOP
            )
            for parts in candidates
        ]
    )


def body_of(answer: types.GenerateContentResponse) -> str:
    """Return the JSON that the API would send for an answer."""

    def as_json(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: as_json(item) for key, item in value.items()}
        if isinstance(value, list):
            return [as_json(item) for item in value]
        return base64.b64encode(value).decode() if isinstance(value, bytes) else value

    return json.dumps(as_json(answer.model_dump(by_alias=True, exclude_none=True)))


def unread(answer: types.GenerateContentResponse) -> types.GenerateContentResponse:
    """Return an answer in the form that the package asks the SDK for: only its body."""
    return types.GenerateContentResponse(sdk_http_response=types.HttpResponse(body=body_of(answer)))


def returned_images(parts):
    """Return the images that are read from a response holding parts."""
    return read_answer(body_of(response(*parts))).images


def kind_of(outcome: RequestOutcome) -> NoImageKind | None:
    """Return the kind of reason why a request yielded no image, or None if it has none."""
    return None if outcome.no_image is None else outcome.no_image.kind


def numbered(paths):
    """Return file names without the default run name: gemini_<date>_<time>_1.png -> 1.png."""
    return [path.name.split("_", 3)[3] for path in paths]


def fake_client(responses=None, vertexai=False):
    """Return a fake genai client, and the list that records its generate_content calls.

    Each call returns the next of responses, or raises it if it is an exception. By
    default, every call returns one red JPEG, the format that models return.
    client.closed counts the calls of close().
    """
    calls = []
    response_iter = iter(responses) if responses is not None else None

    def generate_content(*, model, contents, config):
        calls.append({"model": model, "contents": contents, "config": config})
        if response_iter is not None:
            result = next(response_iter)
            if isinstance(result, BaseException):
                raise result
        else:
            result = response(jpeg_part())
        return unread(result)

    client = SimpleNamespace(
        vertexai=vertexai, models=SimpleNamespace(generate_content=generate_content), closed=0
    )

    def close():
        client.closed += 1

    client.close = close
    return client, calls


def mask_files(tmp_path, base_size=(8, 8), mask_size=(8, 8), mask_format="PNG", white=True):
    base = tmp_path / "base.jpg"
    Image.new("RGB", base_size, "blue").save(base)
    mask = tmp_path / ("mask.png" if mask_format == "PNG" else "mask.jpg")
    mask_image = Image.new("L", mask_size, 0)
    if white:
        mask_image.putpixel((0, 0), 255)
    mask_image.save(mask, format=mask_format)
    return base, mask


def refuse_to_create(monkeypatch: Any, ending: str, error: BaseException) -> None:
    """Make creating any file whose name ends with ending raise error."""
    real_open = Path.open

    def open_(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "x" in mode and self.name.endswith(ending):
            raise error
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)


class RunFiles:
    """A name reserved in directory and the OutputFiles for it, set up as execute() does.

    started is the time used for the default name. close() releases the name.
    """

    def __init__(
        self,
        directory: Path,
        output_format: str | None = None,
        *,
        name: str | None = None,
        expected: int = 1,
        prompt: str = "A cat",
        sidecar: bool = False,
        started: datetime | None = None,
    ) -> None:
        self.images: tuple[SavedImage, ...] = ()
        self.unsaved: tuple[UnsavedImage, ...] = ()
        with ExitStack() as held:
            chosen = timed_name(started) if name is None else name
            (reservation,) = reserve(held, directory, [(chosen, longest_expected_end(expected))])
            self.writer = OutputFiles(
                reservation, output_format, record_of(ImageRequest(prompt)), sidecar=sidecar
            )
            self._stack = held.pop_all()

    def __enter__(self) -> "RunFiles":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    @property
    def failure(self) -> WriteError | None:
        return self.writer.failure

    def save_images(self, returned: Sequence[ReturnedImage]) -> None:
        """Save the images of one response, as a run does."""
        saved, unsaved = self.writer.save(returned)
        self.images += saved
        self.unsaved += unsaved


def save_with_sidecar(image: Path, request: ImageRequest, data: bytes | None = None) -> Path:
    """Write an image to this path, with the sidecar that a run would write for it."""
    data = png_bytes() if data is None else data
    image.write_bytes(data)
    described = RecordedImage(RecordedFile.of(image.name, data))
    sidecar = sidecar_of(image)
    sidecar.write_bytes(sidecar_bytes(with_image(record_of(request), described)))
    return sidecar
