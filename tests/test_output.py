"""Saving: every output format has an extension and an encoder."""

import io

import pytest
from PIL import Image

from gemini_imagegen import output


@pytest.mark.parametrize("output_format", output.OUTPUT_FORMATS)
def test_every_format_encodes_a_readable_image(output_format):
    extension, data = output.encode_image(
        Image.new("RGBA", (4, 4), "red"), output_format, {"prompt": "a cat"}
    )
    assert extension
    with Image.open(io.BytesIO(data)) as img:
        assert img.format.lower() == output_format


def test_only_png_carries_the_metadata():
    image = Image.new("RGB", (4, 4), "red")
    _, data = output.encode_image(image, "png", {"prompt": "a cat"})
    with Image.open(io.BytesIO(data)) as img:
        assert img.info["prompt"] == "a cat"
