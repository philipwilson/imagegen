"""The record kept with an image: what a request records, and reading it back."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import ImageOptions, ImageRequest, RequestError
from gemini_imagegen.records import (
    RECORD_VERSION,
    read_record,
    record_of,
    sidecar_bytes,
    sidecar_of,
)


def request_from(options: Any) -> ImageRequest:
    return ImageRequest(**options)


def in_a_sidecar(request_: ImageRequest, path: Path) -> Path:
    path.write_bytes(sidecar_bytes(record_of(request_)))
    return path


def in_a_png(request_: ImageRequest, path: Path) -> Path:
    pnginfo = PngInfo()
    for key, value in request_.metadata().items():
        pnginfo.add_text(key, value)
    Image.new("RGB", (4, 4)).save(path, pnginfo=pnginfo)
    return path


# Paths in full, as a record names them.
HERE = Path.cwd()
REQUESTS = [
    ImageRequest("A cat"),
    ImageRequest("A cat", aspect_ratio="1:1", output_format="webp"),
    ImageRequest("A cat", model="pro", aspect_ratio="4:3", thinking_level="low", temperature=0.5),
    ImageRequest("A cat", model="nb21", google_search=True, image_size="4K"),
    ImageRequest("A logo", transparent=True, image_size="1280x720"),
    ImageRequest(
        "A logo", svg=True, inputs=["https://youtu.be/abc", HERE / "a.pdf", HERE / "b.mp4"]
    ),
    ImageRequest("Add a balloon", inputs=[HERE / "photo.jpg"], mask=HERE / "sky.png"),
    ImageRequest(inputs=[HERE / "photo.jpg"], upscale=True, image_size="4K"),
]


@pytest.mark.parametrize("request_", REQUESTS, ids=str)
def test_a_sidecar_gives_back_the_request_it_was_written_for(request_, tmp_path):
    record = read_record(in_a_sidecar(request_, tmp_path / "saved.json"))
    assert request_from(record.options) == request_
    assert record.entries["version"] == RECORD_VERSION
    assert record.entries["model_id"] == request_.model_id


def test_a_sidecar_can_name_every_option_but_the_number(tmp_path):
    everything = ImageRequest(
        "Add a balloon",
        model="NB3",
        aspect_ratio="16:9",
        inputs=[HERE / "photo.jpg"],
        number=3,
        temperature=1.5,
        output_format="png",
        image_size="2k",
        thinking_level="high",
        google_search=True,
        transparent=True,
        mask=HERE / "sky.png",
    )
    upscale, svg = (
        ImageRequest(inputs=["a.png"], upscale=True, image_size="4K"),
        ImageRequest("A logo", svg=True),
    )
    named = set(record_of(everything)) | set(record_of(upscale)) | set(record_of(svg))
    assert named == {"version", "model_id", "prompt", *ImageOptions.__annotations__} - {"number"}
    record = read_record(in_a_sidecar(everything, tmp_path / "saved.json"))
    assert request_from(record.options) == replace(everything, number=1)


def test_a_record_holds_values_as_json_has_them_and_paths_in_full(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request_ = ImageRequest(
        "Add snow", inputs=["photo.jpg"], mask="sky.png", temperature=0.5, google_search=True
    )
    assert json.loads(sidecar_bytes(record_of(request_))) == {
        "version": 1,
        "prompt": "Add snow",
        "model": "nb3",
        "model_id": "gemini-nano-banana-3",
        "inputs": [str(Path.cwd() / "photo.jpg")],
        "temperature": 0.5,
        "google_search": True,
        "mask": str(Path.cwd() / "sky.png"),
    }


@pytest.mark.parametrize(
    "request_",
    [
        ImageRequest("A cat"),
        ImageRequest("A cat", model="pro", aspect_ratio="4:3", thinking_level="low"),
        ImageRequest("A logo", transparent=True, temperature=1.5, image_size="1280x720"),
        ImageRequest("A logo", svg=True, google_search=False, image_size="4K"),
    ],
    ids=str,
)
def test_a_png_gives_back_a_request_that_named_no_file(request_, tmp_path):
    record = read_record(in_a_png(request_, tmp_path / "saved.png"))
    assert request_from(record.options) == request_
    assert record.entries == request_.metadata()


def test_a_png_does_not_say_which_files_an_edit_had(tmp_path):
    edit = ImageRequest("Add a balloon", inputs=["photo.jpg"], mask="sky.png")
    record = read_record(in_a_png(edit, tmp_path / "saved.png"))
    assert "mask_edit" in record.entries
    assert record.options == {"prompt": "Add a balloon", "model": "nb3"}


def test_text_that_is_not_this_packages_is_left_out(tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", "A cat")
    pnginfo.add_text("Software", "something else")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert read_record(image).entries == {"prompt": "A cat"}


def test_an_image_that_records_nothing_has_an_empty_record(tmp_path):
    image = tmp_path / "plain.jpg"
    Image.new("RGB", (4, 4)).save(image)
    record = read_record(image)
    assert (record.entries, record.options) == ({}, {})


def test_a_model_that_has_gone_is_passed_on_by_the_id_recorded(tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", "A cat")
    pnginfo.add_text("model", "gemini-2.5-flash-image")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    with pytest.raises(RequestError, match=r"Unknown model 'gemini-2\.5-flash-image'"):
        request_from(read_record(image).options)


def test_a_recorded_temperature_that_is_no_number_is_a_request_error(tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    pnginfo.add_text("temperature", "warm")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    with pytest.raises(RequestError, match="recorded temperature is not a number: 'warm'"):
        read_record(image)


def test_the_sidecar_is_read_before_the_image(tmp_path):
    image = in_a_png(ImageRequest("from the image"), tmp_path / "saved.png")
    assert read_record(image).options["prompt"] == "from the image"
    sidecar = in_a_sidecar(ImageRequest("from the sidecar"), sidecar_of(image))
    assert sidecar == tmp_path / "saved.json"
    assert read_record(image).options["prompt"] == "from the sidecar"
    assert read_record(sidecar) == read_record(image)


@pytest.mark.parametrize("written", [b"{not json", b"\xff\xfe", b'["a list"]', b'{"prompt": "x"}'])
def test_a_file_that_only_has_the_sidecars_name_is_passed_over(tmp_path, written):
    image = in_a_png(ImageRequest("from the image"), tmp_path / "saved.png")
    sidecar_of(image).write_bytes(written)
    assert read_record(image).options["prompt"] == "from the image"


@pytest.mark.parametrize(
    ("written", "message"),
    [
        (b"{not json", "Cannot read the record"),
        (b"\xff\xfe", "Cannot read the record"),
        (b'["a list"]', "gemini-imagegen did not write it"),
        (b'{"prompt": "x"}', "gemini-imagegen did not write it"),
        (b'{"version": 2, "prompt": "x"}', "its layout is version 2"),
    ],
)
def test_a_sidecar_that_cannot_be_read_is_a_request_error(tmp_path, written, message):
    sidecar = tmp_path / "saved.json"
    sidecar.write_bytes(written)
    with pytest.raises(RequestError, match=message):
        read_record(sidecar)


def test_a_sidecar_in_a_layout_not_known_is_not_passed_over(tmp_path):
    image = in_a_png(ImageRequest("from the image"), tmp_path / "saved.png")
    sidecar_of(image).write_text('{"version": 2}')
    with pytest.raises(RequestError, match="its layout is version 2"):
        read_record(image)


def test_a_missing_file_is_a_request_error(tmp_path):
    for name in ("missing.json", "missing.png"):
        with pytest.raises(RequestError, match="File not found"):
            read_record(tmp_path / name)
