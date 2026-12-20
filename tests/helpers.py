"""Fakes and fixtures shared by the test modules."""

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types
from PIL import Image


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
    """A generate_content response holding parts; with none given, one whose parts are None."""
    if not parts:
        return types.GenerateContentResponse()
    content = types.Content(parts=list(parts))
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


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
