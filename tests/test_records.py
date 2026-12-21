"""The record kept with an image: what a request records, and reading it back."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import ImageOptions, ImageRequest, RequestError
from gemini_imagegen.inputs import VideoFile
from gemini_imagegen.records import (
    RECORD_FORMAT,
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
    # A kind and a type that the file's name would not give it.
    ImageRequest("A poster", inputs=[VideoFile(HERE / "clip.bin", "video/x-matroska")]),
]


def marked(**entries: object) -> bytes:
    """A sidecar's contents: a whole record, with entries in place of its own."""
    return json.dumps({**record_of(ImageRequest("A cat")), **entries}).encode()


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
    # Every one, in use or not: a reader need not know what the defaults were.
    assert set(record_of(ImageRequest("A cat"))) == {
        "format",
        "version",
        "model_id",
        "prompt",
        *ImageOptions.__annotations__,
    } - {"number"}
    record = read_record(in_a_sidecar(everything, tmp_path / "saved.json"))
    assert request_from(record.options) == replace(everything, number=1)


def test_a_record_holds_values_as_json_has_them_and_paths_in_full(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request_ = ImageRequest(
        "Add snow", inputs=["photo.jpg"], mask="sky.png", temperature=0.5, google_search=True
    )
    assert json.loads(sidecar_bytes(record_of(request_))) == {
        "format": "gemini-imagegen-record",
        "version": 1,
        "prompt": "Add snow",
        "model": "nb3",
        "model_id": "gemini-nano-banana-3",
        "aspect_ratio": None,
        "image_size": None,
        "thinking_level": None,
        "temperature": 0.5,
        "output_format": None,
        "google_search": True,
        "transparent": False,
        "svg": False,
        "upscale": False,
        "inputs": [{"kind": "image", "path": str(Path.cwd() / "photo.jpg")}],
        "mask": str(Path.cwd() / "sky.png"),
    }


def test_the_model_is_the_one_with_the_id_recorded_whatever_it_is_called_now(tmp_path):
    sidecar = tmp_path / "saved.json"
    sidecar.write_bytes(marked(model="an-alias-since-reused", model_id="gemini-3-pro-image"))
    assert read_record(sidecar).options["model"] == "pro"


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
    # The ratio comes back as the one that was sent, asked for or not.
    assert request_from(record.options) == replace(
        request_, aspect_ratio=request_.effective_aspect_ratio
    )
    assert record.entries == request_.metadata()
    assert record.lacks == ()


def test_a_png_does_not_say_which_files_an_edit_had(tmp_path):
    edit = ImageRequest("Add a balloon", inputs=["photo.jpg"], mask="sky.png")
    record = read_record(in_a_png(edit, tmp_path / "saved.png"))
    assert "mask_edit" in record.entries
    assert record.options.keys() & {"inputs", "mask"} == set()
    assert record.lacks == ("inputs", "mask")


def test_a_png_says_that_a_request_had_inputs(tmp_path):
    described = ImageRequest("Describe this", inputs=["photo.jpg", "notes.pdf"])
    record = read_record(in_a_png(described, tmp_path / "saved.png"))
    assert record.entries["inputs"] == "2"
    assert record.lacks == ("inputs",)


def test_only_a_pngs_text_is_a_record(tmp_path):
    # A GIF has a 'background' of its own, which is a colour and not this package's word.
    image = tmp_path / "saved.gif"
    Image.new("P", (4, 4)).save(image, background=0)
    assert read_record(image).entries == {}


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


@pytest.mark.parametrize(
    "written",
    [
        b"{not json",
        b"\xff\xfe",
        b'["a list"]',
        b'{"prompt": "x"}',
        # Something else's file, which has a version of its own.
        b'{"version": 1, "name": "saved"}',
    ],
)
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
        (b'{"version": 1, "prompt": "x"}', "gemini-imagegen did not write it"),
        (marked(version=2), "its layout is version 2"),
        (marked(version=True), "its layout is version True"),
        (marked(version=1.0), r"its layout is version 1\.0"),
        (marked(model=3), "its model is not a name"),
        (marked(model_id=3), "its model is not a name"),
        (marked(mask="sky.png"), "'sky.png' is not a path in full"),
        (
            marked(inputs=[{"kind": "image", "path": "photo.jpg"}]),
            "'photo.jpg' is not a path in full",
        ),
        (marked(colour="red"), "it holds 'colour'"),
        (marked(inputs="photo.jpg"), "its inputs or its mask are not files"),
        (marked(inputs=["photo.jpg"]), "'photo.jpg' does not describe an input"),
        (marked(inputs=[{"kind": "audio", "path": "a.wav"}]), "does not describe an input"),
    ],
)
def test_a_sidecar_that_cannot_be_read_is_a_request_error(tmp_path, written, message):
    sidecar = tmp_path / "saved.json"
    sidecar.write_bytes(written)
    with pytest.raises(RequestError, match=message):
        read_record(sidecar)


def test_a_sidecar_in_a_layout_not_known_is_not_passed_over(tmp_path):
    image = in_a_png(ImageRequest("from the image"), tmp_path / "saved.png")
    sidecar_of(image).write_text(json.dumps({"format": RECORD_FORMAT, "version": 2}))
    with pytest.raises(RequestError, match="its layout is version 2"):
        read_record(image)


def test_a_sidecar_that_lacks_an_option_is_not_filled_in_with_a_default(tmp_path):
    record = record_of(ImageRequest("A cat"))
    del record["temperature"]
    sidecar = tmp_path / "saved.json"
    sidecar.write_text(json.dumps(record))
    with pytest.raises(RequestError, match="it lacks 'temperature'"):
        read_record(sidecar)


def test_a_sidecar_that_may_not_be_read_is_not_passed_over(tmp_path, monkeypatch):
    image = in_a_png(ImageRequest("from the image"), tmp_path / "saved.png")
    in_a_sidecar(ImageRequest("from the sidecar"), sidecar_of(image))
    real_read = Path.read_text

    def read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == sidecar_of(image):
            raise PermissionError(13, "Permission denied")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(RequestError, match=r"Cannot read the record .*Permission denied"):
        read_record(image)


@pytest.mark.parametrize("path", [Path(), Path("/")])
def test_a_path_that_names_no_file_is_a_request_error(path):
    with pytest.raises(RequestError, match="it is not a file"):
        read_record(path)


def test_a_missing_file_is_a_request_error(tmp_path):
    for name in ("missing.json", "missing.png"):
        with pytest.raises(RequestError, match="File not found"):
            read_record(tmp_path / name)


def test_a_sidecar_is_not_read_for_an_image_that_is_not_there(tmp_path):
    sidecar = in_a_sidecar(ImageRequest("A cat"), tmp_path / "saved.json")
    with pytest.raises(RequestError, match=r"File not found: .*saved\.jpg") as refused:
        read_record(tmp_path / "saved.jpg")
    assert f"If {sidecar} is its generation record, you can select it directly" in str(
        refused.value
    )
    assert read_record(sidecar).options["prompt"] == "A cat"


def test_a_missing_image_with_no_sidecar_is_only_missing(tmp_path):
    with pytest.raises(RequestError) as refused:
        read_record(tmp_path / "saved.jpg")
    assert str(refused.value) == f"File not found: {tmp_path / 'saved.jpg'}"


def test_a_directory_with_an_images_name_is_not_an_image(tmp_path):
    (tmp_path / "saved.png").mkdir()
    in_a_sidecar(ImageRequest("A cat"), tmp_path / "saved.json")
    with pytest.raises(RequestError, match="it is not a file"):
        read_record(tmp_path / "saved.png")


def test_a_sidecar_that_is_not_one_is_refused_though_its_image_is_missing(tmp_path):
    (tmp_path / "saved.json").write_text('{"name": "something else"}', encoding="utf-8")
    with pytest.raises(RequestError, match="gemini-imagegen did not write it"):
        read_record(tmp_path / "saved.json")
    # Whether it is a record is not looked into for the hint, which only says "if".
    with pytest.raises(RequestError) as refused:
        read_record(tmp_path / "saved.jpg")
    assert f"If {tmp_path / 'saved.json'} is its generation record" in str(refused.value)


def test_a_file_where_a_directory_should_be_means_the_image_is_missing(tmp_path):
    (tmp_path / "in_the_way").write_text("a file", encoding="utf-8")
    with pytest.raises(RequestError, match="File not found"):
        read_record(tmp_path / "in_the_way" / "saved.jpg")


def test_a_sidecar_that_cannot_be_looked_for_leaves_the_image_missing(tmp_path):
    # saved.jpg fits in a file name; saved.json, a character longer, does not.
    image = tmp_path / f"{'a' * 251}.jpg"
    with pytest.raises(RequestError) as refused:
        read_record(image)
    assert str(refused.value) == f"File not found: {image}"


def test_an_image_that_goes_as_it_is_read_is_a_missing_file(tmp_path, monkeypatch):
    image = in_a_png(ImageRequest("A cat"), tmp_path / "saved.png")
    monkeypatch.setattr(Image, "open", Mock(side_effect=FileNotFoundError(2, "gone")))
    with pytest.raises(RequestError, match="File not found"):
        read_record(image)


def test_a_directory_with_the_sidecars_name_is_not_offered_as_a_record(tmp_path):
    (tmp_path / "saved.json").mkdir()
    with pytest.raises(RequestError) as refused:
        read_record(tmp_path / "saved.jpg")
    assert str(refused.value) == f"File not found: {tmp_path / 'saved.jpg'}"
