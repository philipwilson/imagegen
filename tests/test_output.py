"""Saving: every output format has an extension and an encoder."""

import pytest
from PIL import Image

from gemini_imagegen import output
from gemini_imagegen.request import ImageRequest


@pytest.mark.parametrize("output_format", output.OUTPUT_FORMATS)
def test_every_format_encodes_a_readable_file(tmp_path, output_format):
    request = ImageRequest("a cat", output_format=output_format).validated()
    filename = tmp_path / f"image.{output._FORMATS[output_format][0]}"
    output.save_image(Image.new("RGBA", (4, 4), "red"), filename, output_format, request)
    with Image.open(filename) as img:
        assert img.format.lower() == output_format
