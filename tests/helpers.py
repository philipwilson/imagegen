"""Fakes and fixtures shared by the test modules."""

import io
import struct
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import ImageRequest, SavedImage, UnsavedImage
from gemini_imagegen.naming import timed_name
from gemini_imagegen.output import (
    OutputFiles,
    ResponseImages,
    ReturnedImage,
    group_images,
    longest_expected_suffix,
)
from gemini_imagegen.records import image_entry, record_of, sidecar_bytes, sidecar_of, with_image
from gemini_imagegen.reservation import reserved
from gemini_imagegen.translation import read_response


def png_with_text(path: Path, **text: str) -> Path:
    """A small PNG saved at path with text in it."""
    pnginfo = PngInfo()
    for key, value in text.items():
        pnginfo.add_text(key, value)
    Image.new("RGB", (4, 4)).save(path, pnginfo=pnginfo)
    return path


def text_moved_after_pixels(image: Path, *only: str) -> Path:
    """The PNG at image with its text after its image data, where an editor may put it.

    All of its text, or only the text under the keys named.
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


def png_bytes(color="red", mode="RGB", size=(4, 4)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def blob_part(data, mime_type="image/png"):
    """A response part carrying data, as the SDK returns it."""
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
    """A generate_content response of one candidate holding parts."""
    return response_of(parts)


def response_of(*candidates):
    """A generate_content response of several candidates, each given as its parts."""
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=list(parts)), finish_reason=types.FinishReason.STOP
            )
            for parts in candidates
        ]
    )


def returned_images(parts):
    """The images read from a response of one candidate holding parts."""
    return read_response(response(*parts)).images


def numbered(paths):
    """The file names without the run's prefix: gemini_<date>_<time>_1.png -> 1.png."""
    return [path.name.split("_", 3)[3] for path in paths]


def fake_client(responses=None, vertexai=False):
    """Build a fake genai client recording generate_content calls.

    responses are returned in order (an exception, or an interrupt, is raised instead); with
    none given, every call returns one red JPEG, the format every model
    returns an image in. client.closed counts the calls of close().
    """
    calls = []
    response_iter = iter(responses) if responses is not None else None

    def generate_content(*, model, contents, config):
        calls.append({"model": model, "contents": contents, "config": config})
        if response_iter is not None:
            result = next(response_iter)
            if isinstance(result, BaseException):
                raise result
            return result
        return response(jpeg_part())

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
    """Make creating a file whose name ends with ending raise error; other files open as usual."""
    real_open = Path.open

    def open_(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "x" in mode and self.name.endswith(ending):
            raise error
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)


class RunFiles:
    """What a run writes, for a test: a name reserved in directory, and the writer under it.

    Takes what prepared() works out for a run. started stands for when the
    run began, for the name of one that is given none. Closing it gives up
    the name, as the end of a prepared() block does.
    """

    def __init__(
        self,
        directory: Path,
        output_format: str | None = None,
        metadata: Mapping[str, str] | None = None,
        *,
        name: str | None = None,
        expected: int = 1,
        record: Mapping[str, object] | None = None,
        started: datetime | None = None,
        on_saved: Callable[[Path], None] | None = None,
    ) -> None:
        self._stack = ExitStack()
        self.responses: list[ResponseImages] = []
        self.reservation = self._stack.enter_context(
            reserved(
                directory,
                timed_name(started) if name is None else name,
                longest_expected_suffix(expected),
            )
        )
        with self._stack.pop_all() as held:
            self.writer = OutputFiles(
                self.reservation, output_format, metadata or {}, record=record, on_saved=on_saved
            )
            self._stack = held.pop_all()

    def __enter__(self) -> "RunFiles":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    def save_images(self, returned: Iterable[ReturnedImage]) -> None:
        """Save the images one response returned, as a run does: put in order, then written."""
        groups = group_images(returned)
        self.responses.append(ResponseImages(len(groups), len(groups)))
        self.writer.save_groups(groups, self.responses[-1])

    @property
    def images(self) -> tuple[SavedImage, ...]:
        return tuple(image for response in self.responses for image in response.saved)

    @property
    def unsaved(self) -> tuple[UnsavedImage, ...]:
        return tuple(image for response in self.responses for image in response.all_unsaved())


def save_with_sidecar(image: Path, request: ImageRequest, data: bytes | None = None) -> Path:
    """Write an image at this path and the sidecar a run would have written for it."""
    data = png_bytes() if data is None else data
    image.write_bytes(data)
    entry = image_entry(name=image.name, data=data, position=1, returned=1)
    sidecar = sidecar_of(image)
    sidecar.write_bytes(sidecar_bytes(with_image(record_of(request), entry)))
    return sidecar
