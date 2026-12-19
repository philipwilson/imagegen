"""Fakes and fixtures shared by the test modules."""

import io
from types import SimpleNamespace

from PIL import Image


def png_bytes(color="red"):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


def image_part(color="red"):
    data = png_bytes(color)
    return SimpleNamespace(
        text=None,
        inline_data=SimpleNamespace(data=data, mime_type="image/png"),
        as_image=lambda: SimpleNamespace(image_bytes=data),
    )


def fake_client(responses=None):
    """Build a fake genai client recording generate_content calls."""
    calls = []
    response_iter = iter(responses) if responses is not None else None

    def generate_content(**kwargs):
        calls.append(kwargs)
        if response_iter is not None:
            result = next(response_iter)
            if isinstance(result, Exception):
                raise result
            return result
        return SimpleNamespace(parts=[image_part()])

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return client, calls


def svg_part():
    data = b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"/>'
    return SimpleNamespace(text=None, inline_data=SimpleNamespace(data=data, mime_type="image/svg+xml"))


def jpeg_part():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="JPEG")
    return SimpleNamespace(
        text=None, inline_data=SimpleNamespace(data=buf.getvalue(), mime_type="image/jpeg")
    )


def mask_files(tmp_path, base_size=(8, 8), mask_size=(8, 8), mask_format="PNG", white=True):
    base = tmp_path / "base.jpg"
    Image.new("RGB", base_size, "blue").save(base)
    mask = tmp_path / ("mask.png" if mask_format == "PNG" else "mask.jpg")
    mask_image = Image.new("L", mask_size, 0)
    if white:
        mask_image.putpixel((0, 0), 255)
    mask_image.save(mask, format=mask_format)
    return base, mask
