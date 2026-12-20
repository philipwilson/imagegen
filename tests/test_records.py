"""The record kept with an image: what a request records, and reading it back."""

import json
from typing import Any

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import ImageRequest, RequestError
from gemini_imagegen.records import read_record, sidecar_bytes
from gemini_imagegen.request import RECORD_KEYS, options_from_record


def request_from(options: dict[str, Any]) -> ImageRequest:
    return ImageRequest(**options)


REQUESTS = [
    ImageRequest("A cat"),
    ImageRequest("A cat", model="pro", aspect_ratio="4:3", thinking_level="low", temperature=0.5),
    ImageRequest("A cat", model="nb21", google_search=True, image_size="4K"),
    ImageRequest("A logo", transparent=True, image_size="1280x720"),
    ImageRequest("A logo", svg=True, inputs=["https://youtu.be/abc", "notes.pdf", "clip.mp4"]),
    ImageRequest("Add a balloon", inputs=["photo.jpg", "more.png"], mask="sky.png"),
    ImageRequest(inputs=["photo.jpg"], upscale=True, image_size="4K"),
]


@pytest.mark.parametrize("request_", REQUESTS, ids=lambda request_: request_.prompt or "upscale")
def test_a_record_gives_back_the_request_it_was_made_from(request_):
    record = json.loads(sidecar_bytes(request_.record()))
    assert set(record) <= set(RECORD_KEYS)
    assert request_from(options_from_record(record)) == request_


def test_a_model_that_has_gone_is_passed_on_by_the_id_recorded():
    options = options_from_record({"prompt": "A cat", "model": "gemini-2.5-flash-image"})
    with pytest.raises(RequestError, match=r"Unknown model 'gemini-2\.5-flash-image'"):
        request_from(options)


def test_a_recorded_temperature_that_is_no_number_is_a_request_error():
    with pytest.raises(RequestError, match="recorded temperature is not a number: 'warm'"):
        options_from_record({"temperature": "warm"})


def test_the_sidecar_is_read_before_the_image(tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", "from the image")
    pnginfo.add_text("Software", "something else")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert read_record(image) == {"prompt": "from the image"}
    sidecar = tmp_path / "saved.json"
    sidecar.write_text('{"prompt": "from the sidecar", "inputs": ["a.png"], "other": 1}')
    assert read_record(image) == {"prompt": "from the sidecar", "inputs": ["a.png"]}
    assert read_record(sidecar) == read_record(image)


@pytest.mark.parametrize(
    ("written", "message"),
    [
        (b"{not json", "Cannot read the record"),
        (b"\xff\xfe", "Cannot read the record"),
        (b'["a list"]', "it is not a JSON object"),
    ],
)
def test_a_sidecar_that_cannot_be_read_is_a_request_error(tmp_path, written, message):
    sidecar = tmp_path / "saved.json"
    sidecar.write_bytes(written)
    with pytest.raises(RequestError, match=message):
        read_record(tmp_path / "saved.jpg")


def test_a_missing_file_is_a_request_error(tmp_path):
    for name in ("missing.json", "missing.png"):
        with pytest.raises(RequestError, match="File not found"):
            read_record(tmp_path / name)
