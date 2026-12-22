"""Tests of records: what is stored for a request, and how it is read back."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngImageFile, PngInfo

from gemini_imagegen import ImageOptions, ImageRequest, RequestError
from gemini_imagegen.inputs import VideoFile
from gemini_imagegen.records import (
    RECORD_FORMAT,
    RECORD_VERSION,
    image_entry,
    read_record,
    record_of,
    sidecar_bytes,
    sidecar_of,
    with_image,
)
from tests.helpers import png_with_text, text_moved_after_pixels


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


# Records contain absolute paths.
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
    # A type that the file's name does not suggest.
    ImageRequest("A poster", inputs=[VideoFile(HERE / "clip.bin", "video/x-matroska")]),
]


# The "image" entry of a sidecar.
AN_IMAGE = image_entry(name="saved.jpg", data=b"an image", position=1, returned=1)


A_PREVIEW = {"file": "saved.png", "bytes": 3, "sha256": hashlib.sha256(b"png").hexdigest()}


def marked(**entries: object) -> bytes:
    """Return the contents of a sidecar, with entries replacing those of a valid one."""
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
    # Every option is recorded, so that readers do not need to know the defaults.
    assert set(record_of(ImageRequest("A cat"))) == {
        "format",
        "version",
        "model_id",
        "prompt",
        "image",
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
        "version": 2,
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
        "image": None,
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
    # The text records the ratio that was sent, even if it was the default.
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
    # A GIF can have a 'background' entry of its own, which is a colour.
    image = tmp_path / "saved.gif"
    Image.new("P", (4, 4)).save(image, background=0)
    assert read_record(image).entries == {}


def test_text_that_is_not_this_packages_is_left_out(tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", "A cat")
    pnginfo.add_text("model", "gemini-nano-banana-3")
    pnginfo.add_text("Software", "something else")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert read_record(image).entries.keys() == {"prompt", "model"}


# Other programs store a prompt under the same key, ComfyUI among them.
@pytest.mark.parametrize("text", [{}, {"model": "another-model"}, {"temperature": "0.5"}])
def test_a_png_from_another_program_records_nothing(tmp_path, text):
    image = png_with_text(tmp_path / "saved.png", prompt='{"3": {}}', workflow="{}", **text)
    assert read_record(image).entries == {}
    assert read_record(text_moved_after_pixels(image)).entries == {}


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


def test_a_png_from_the_first_versions_is_read_whichever_model_made_it(tmp_path):
    # Commit 09eddb3 had these models, and wrote text with no version.
    image = png_with_text(
        tmp_path / "saved.png",
        prompt="A cat",
        model="imagen-4.0-ultra-generate-001",
        aspect_ratio="1:1",
    )
    assert read_record(image).options["prompt"] == "A cat"


def test_a_recorded_temperature_that_is_no_number_is_kept_to_be_checked_later(tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    pnginfo.add_text("model", "gemini-nano-banana-3")
    pnginfo.add_text("temperature", "warm")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    # The value is only checked if it is used, because it may be replaced.
    assert read_record(image).options["temperature"] == "warm"


def test_the_sidecar_is_read_before_the_image(tmp_path):
    image = in_a_png(ImageRequest("from the image"), tmp_path / "saved.png")
    assert read_record(image).options["prompt"] == "from the image"
    entry = image_entry(name=image.name, data=image.read_bytes(), position=1, returned=1)
    sidecar = sidecar_of(image)
    sidecar.write_bytes(
        sidecar_bytes(with_image(record_of(ImageRequest("from the sidecar")), entry))
    )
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
        # Another program's file, which also has a version.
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
        (marked(version=3), "its layout is version 3, and this gemini-imagegen reads versions 1"),
        (marked(image="saved.jpg"), "its image is not described"),
        (marked(image={"file": "saved.jpg"}), "its image is not described"),
        (marked(image={**AN_IMAGE, "bytes": True}), "its image is not described"),
        (marked(image={**AN_IMAGE, "position": "1"}), "its image is not described"),
        (marked(image={**AN_IMAGE, "preview": "saved.png"}), "its image is not described"),
        (
            marked(image={**AN_IMAGE, "preview": {"file": 1, "bytes": 2, "sha256": "3"}}),
            "its image",
        ),
        (marked(image={**AN_IMAGE, "source": "photo.jpg"}), "'photo.jpg' is not a path in full"),
        (
            marked(image={**AN_IMAGE, "source": "/a/photo.jpg"}),
            "which the rest of it does not bear out",
        ),
        (marked(image={**AN_IMAGE, "position": 0}), "its image is not described"),
        # Only an SVG can have a preview.
        (marked(image={**AN_IMAGE, "preview": A_PREVIEW}), "its image is not described"),
        (marked(image={**AN_IMAGE, "position": 2}), "its image is not described"),
        (marked(image={**AN_IMAGE, "returned": -1}), "its image is not described"),
        (marked(image={**AN_IMAGE, "bytes": -1}), "its image is not described"),
        (marked(image={**AN_IMAGE, "sha256": "abc"}), "its image is not described"),
        (marked(version=1), "it holds 'image', which is not the layout of version 1"),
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
    sidecar_of(image).write_text(json.dumps({"format": RECORD_FORMAT, "version": 3}))
    with pytest.raises(RequestError, match="its layout is version 3"):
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
    # The hint says "if", because the file was not checked.
    with pytest.raises(RequestError) as refused:
        read_record(tmp_path / "saved.jpg")
    assert f"If {tmp_path / 'saved.json'} is its generation record" in str(refused.value)


def test_a_file_where_a_directory_should_be_means_the_image_is_missing(tmp_path):
    (tmp_path / "in_the_way").write_text("a file", encoding="utf-8")
    with pytest.raises(RequestError, match="File not found"):
        read_record(tmp_path / "in_the_way" / "saved.jpg")


def test_a_sidecar_that_cannot_be_looked_for_leaves_the_image_missing(tmp_path):
    # The image's name has the maximum length, and its sidecar's is one longer.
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


def version_1(request_: ImageRequest) -> bytes:
    """Return a sidecar as version 1 wrote it, without the "image" entry."""
    record = {**record_of(request_), "version": 1}
    del record["image"]
    return sidecar_bytes(record)


def test_a_version_1_sidecar_is_still_read(tmp_path):
    request_ = ImageRequest("Add snow", inputs=[HERE / "photo.jpg"], temperature=0.5)
    sidecar = tmp_path / "saved.json"
    sidecar.write_bytes(version_1(request_))
    record = read_record(sidecar)
    assert request_from(record.options) == request_
    assert record.image is None
    # It cannot be checked against the image beside it, so it is accepted.
    (tmp_path / "saved.jpg").write_bytes(b"any image at all")
    assert read_record(tmp_path / "saved.jpg") == record


def saved_with_a_sidecar(directory: Path, data: bytes = b"the image") -> tuple[Path, Path]:
    """Write an image and its sidecar, and return their paths."""
    image, sidecar = directory / "saved.jpg", directory / "saved.json"
    image.write_bytes(data)
    entry = image_entry(name=image.name, data=data, position=2, returned=3, converted=True)
    sidecar.write_bytes(sidecar_bytes(with_image(record_of(ImageRequest("A cat")), entry)))
    return image, sidecar


def test_a_sidecar_says_which_file_it_was_written_for(tmp_path):
    image, _sidecar = saved_with_a_sidecar(tmp_path)
    of = read_record(image).image
    assert of is not None
    assert (of.file.name, of.file.size, of.position, of.returned) == ("saved.jpg", 9, 2, 3)
    assert (of.source, of.converted, of.preview) == (None, True, None)


def test_a_sidecar_is_not_the_record_of_another_image_beside_it(tmp_path):
    image, sidecar = saved_with_a_sidecar(tmp_path)
    image.write_bytes(b"something else, put there since")
    with pytest.raises(RequestError) as refused:
        read_record(image)
    assert str(refused.value).startswith(f"{sidecar} is not the record of {image}: ")
    assert "saved.jpg (9 bytes)" in str(refused.value)
    # The sidecar can still be read by naming it directly.
    assert read_record(sidecar).options["prompt"] == "A cat"


def test_an_image_and_its_sidecar_can_be_renamed_together(tmp_path):
    image, sidecar = saved_with_a_sidecar(tmp_path)
    image.rename(tmp_path / "best.jpg")
    sidecar.rename(tmp_path / "best.json")
    assert read_record(tmp_path / "best.jpg").options["prompt"] == "A cat"


def test_the_preview_of_an_svg_shares_its_record(tmp_path):
    drawing, preview = tmp_path / "icon.svg", tmp_path / "icon.png"
    drawing.write_bytes(b"<svg/>")
    preview.write_bytes(b"its preview")
    entry = image_entry(
        name="icon.svg",
        data=b"<svg/>",
        position=1,
        returned=1,
        preview=("icon.png", b"its preview"),
    )
    record = with_image(record_of(ImageRequest("An icon", svg=True)), entry)
    (tmp_path / "icon.json").write_bytes(sidecar_bytes(record))
    assert read_record(drawing) == read_record(preview)
    assert read_record(preview).image.preview.name == "icon.png"  # type: ignore[union-attr]


def test_an_image_that_cannot_be_read_is_not_checked_against_its_record(tmp_path, monkeypatch):
    image, _sidecar = saved_with_a_sidecar(tmp_path)
    real_open = Path.open

    def open_(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == image and mode == "rb":
            raise PermissionError(13, "Permission denied")
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)
    with pytest.raises(RequestError, match=r"Cannot read .*saved\.jpg: Permission denied"):
        read_record(image)


def test_an_image_of_another_size_is_refused_without_being_read(tmp_path, monkeypatch):
    image, _sidecar = saved_with_a_sidecar(tmp_path)
    image.write_bytes(b"longer than the image that was saved")
    monkeypatch.setattr(hashlib, "file_digest", Mock(side_effect=AssertionError("read")))
    with pytest.raises(RequestError, match="is not the record of"):
        read_record(image)


def test_a_record_of_no_file_is_not_taken_for_the_image_beside_it(tmp_path):
    sidecar = in_a_sidecar(ImageRequest("A cat"), tmp_path / "saved.json")
    (tmp_path / "saved.jpg").write_bytes(b"an image")
    with pytest.raises(RequestError, match="does not say which file it is the record of"):
        read_record(tmp_path / "saved.jpg")
    assert read_record(sidecar).image is None


def upscale_record(inputs: list[Path], **image: object) -> bytes:
    """Return the sidecar of an upscale's second image, with changes to its "image" entry."""
    request_ = ImageRequest(inputs=inputs, upscale=True, image_size="4K")
    entry = image_entry(
        name="big_2.png", data=b"big", position=2, returned=len(inputs), source=str(inputs[1])
    )
    return sidecar_bytes(with_image(record_of(request_), {**entry, **image}))


def test_a_sidecar_names_the_input_its_upscaled_image_is_of(tmp_path):
    inputs = [HERE / "blue.png", HERE / "green.png"]
    sidecar = tmp_path / "big_2.json"
    sidecar.write_bytes(upscale_record(inputs))
    of = read_record(sidecar).image
    assert of is not None
    assert of.source == inputs[1]


@pytest.mark.parametrize(
    "image",
    [
        # This is the first input, but the second image.
        {"source": str(HERE / "blue.png")},
        # There are more images than inputs, so the source cannot be known.
        {"returned": 3},
        {"position": 1},
    ],
    ids=str,
)
def test_a_source_the_record_does_not_bear_out_is_not_believed(tmp_path, image):
    sidecar = tmp_path / "big_2.json"
    sidecar.write_bytes(upscale_record([HERE / "blue.png", HERE / "green.png"], **image))
    with pytest.raises(RequestError, match="which the rest of it does not bear out"):
        read_record(sidecar)


def test_an_image_that_is_no_upscale_has_no_source(tmp_path):
    inputs = [HERE / "blue.png", HERE / "green.png"]
    entry = image_entry(name="a.png", data=b"a", position=1, returned=2, source=str(inputs[0]))
    record = with_image(record_of(ImageRequest("Blend these", inputs=inputs)), entry)
    sidecar = tmp_path / "a.json"
    sidecar.write_bytes(sidecar_bytes(record))
    with pytest.raises(RequestError, match="which the rest of it does not bear out"):
        read_record(sidecar)


def test_an_image_of_the_same_size_and_other_contents_is_refused(tmp_path):
    image, _sidecar = saved_with_a_sidecar(tmp_path, b"the image")
    image.write_bytes(b"THE IMAGE")
    with pytest.raises(RequestError, match="is not the record of"):
        read_record(image)


def test_a_png_says_that_what_it_does_not_name_was_left_alone(tmp_path):
    record = read_record(in_a_png(ImageRequest("A cat", temperature=0.5), tmp_path / "saved.png"))
    assert record.entries["record_version"] == "2"
    # These are returned as defaults, so that no other source sets them.
    assert (record.options["image_size"], record.options["thinking_level"]) == (None, None)
    assert record.options["google_search"] is False
    assert record.options["temperature"] == 0.5
    assert record.unrecorded_options == ()


def test_an_older_png_cannot_say_what_was_left_alone(tmp_path):
    image = png_with_text(tmp_path / "saved.png", prompt="A cat", model="gemini-nano-banana-3")
    record = read_record(image)
    assert record.options.keys() == {"prompt", "model", "aspect_ratio"}
    assert set(record.unrecorded_options) == {
        "temperature",
        "image_size",
        "thinking_level",
        "google_search",
        "transparent",
        "svg",
        "upscale",
    }
    named = png_with_text(
        tmp_path / "named.png", prompt="A cat", model="gemini-nano-banana-3", temperature="0.5"
    )
    assert "temperature" not in read_record(named).unrecorded_options


def test_a_png_of_a_later_version_is_not_guessed_at(tmp_path):
    image = png_with_text(tmp_path / "saved.png", record_version="3", prompt="A cat")
    with pytest.raises(RequestError, match="it is version 3 of that text") as refused:
        read_record(image)
    assert "reads up to version 2" in str(refused.value)


def test_a_png_is_read_whole_wherever_its_text_lies(tmp_path):
    request_ = ImageRequest("A cat", temperature=0.5, google_search=True)
    image = text_moved_after_pixels(in_a_png(request_, tmp_path / "saved.png"))
    record = read_record(image)
    assert record.unrecorded_options == ()
    assert (record.options["temperature"], record.options["google_search"]) == (0.5, True)
    # Some of the text is before the image data and some after it.
    split = in_a_png(request_, tmp_path / "split.png")
    record = read_record(text_moved_after_pixels(split, "record_version", "temperature"))
    assert record.unrecorded_options == ()
    assert (record.options["temperature"], record.options["prompt"]) == (0.5, "A cat")


def test_text_after_the_pixels_says_what_files_the_request_had(tmp_path):
    image = png_with_text(
        tmp_path / "saved.png", prompt="A hat", model="gemini-nano-banana-3", inputs="1"
    )
    assert read_record(text_moved_after_pixels(image, "inputs")).lacks == ("inputs",)
    masked = png_with_text(
        tmp_path / "masked.png",
        prompt="A hat",
        model="gemini-nano-banana-3",
        inputs="1",
        mask_edit="true",
    )
    assert read_record(text_moved_after_pixels(masked)).lacks == ("inputs", "mask")


def test_a_later_version_after_the_pixels_is_not_guessed_at_either(tmp_path):
    image = png_with_text(tmp_path / "saved.png", record_version="3", prompt="A cat")
    with pytest.raises(RequestError, match="it is version 3 of that text"):
        read_record(text_moved_after_pixels(image, "record_version"))


def test_what_follows_the_end_of_a_png_is_not_its_text(tmp_path, monkeypatch):
    image = png_with_text(tmp_path / "saved.png", prompt="A cat", model="gemini-nano-banana-3")
    with image.open("ab") as file:
        file.write(b"\0\0\0\x08tEXtprompt\0B\0\0\0\0")
    # PngImageFile.text decodes the pixels, which should not be necessary here.
    monkeypatch.setattr(PngImageFile, "text", property(lambda _: pytest.fail("decoded")))
    assert read_record(image).entries["prompt"] == "A cat"


def test_a_png_entry_that_is_not_text_is_not_read_as_text(tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", "A cat")
    pnginfo.add_text("model", "gemini-nano-banana-3")
    # Pillow stores the background colour under a key that a record also uses.
    Image.new("P", (4, 4)).save(image, pnginfo=pnginfo, background=0)
    assert read_record(image).entries.keys() == {"prompt", "model"}


@pytest.mark.parametrize(
    ("text", "fault"),
    [
        ({"model": None}, "it names no model"),
        ({"google_search": "tru"}, "its google_search is 'tru', not 'true'"),
        ({"svg_preview": "ture"}, "its svg_preview is 'ture'"),
        ({"background": "clear"}, "its background is 'clear', not 'transparent'"),
        ({"inputs": "0"}, "its count of inputs is '0'"),
        ({"inputs": "some"}, "its count of inputs is 'some'"),
        ({"mask_edit": "true"}, "it has 'mask_edit' and no count of inputs"),
        ({"upscale": "true"}, "it has 'upscale' and no count of inputs"),
        ({"prompt": None}, "it has no prompt"),
    ],
)
def test_version_two_text_that_no_request_writes_is_refused(tmp_path, text, fault):
    whole = {"record_version": "2", "prompt": "A cat", "model": "gemini-nano-banana-3", **text}
    image = png_with_text(
        tmp_path / "saved.png", **{key: value for key, value in whole.items() if value is not None}
    )
    with pytest.raises(RequestError, match=r"Cannot read what .* records") as refused:
        read_record(image)
    assert fault in str(refused.value)
    assert "which is not what version 2 of that text holds" in str(refused.value)


def test_text_with_no_version_is_read_for_what_it_has(tmp_path):
    image = png_with_text(
        tmp_path / "saved.png",
        prompt="A cat",
        model="gemini-nano-banana-3",
        google_search="tru",
        inputs="0",
    )
    record = read_record(image)
    assert "google_search" not in record.options
    assert record.lacks == ("inputs",)


def test_an_upscale_of_version_two_has_no_prompt(tmp_path):
    upscale = ImageRequest(inputs=[tmp_path / "small.png"], upscale=True, image_size="4K")
    record = read_record(in_a_png(upscale, tmp_path / "saved.png"))
    assert record.options["upscale"] is True
    assert record.lacks == ("inputs",)


# Python can parse the first, but not print it. It cannot parse the second.
@pytest.mark.parametrize("levels", [3_000, 200_000])
@pytest.mark.parametrize("key", ["prompt", "version", "inputs", "image"])
def test_a_sidecar_that_is_nested_too_deeply_is_refused(tmp_path, key, levels):
    nested = "[" * levels + "]" * levels
    text = json.dumps({**record_of(ImageRequest("A cat")), key: "HERE"})
    sidecar = tmp_path / "saved.json"
    sidecar.write_text(text.replace('"HERE"', nested), encoding="utf-8")
    # The text of the image must not be used in its place.
    image = in_a_png(ImageRequest("from the image"), tmp_path / "saved.png")
    for path in (sidecar, image):
        with pytest.raises(RequestError, match=r"saved\.json: it is nested too deeply"):
            read_record(path)
