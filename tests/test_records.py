"""Tests of records: what is stored for a request, and how it is read back."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

from gemini_imagegen import ImageOptions, ImageRequest, RequestError, UpscaleRequest
from gemini_imagegen.inputs import VideoFile
from gemini_imagegen.record_files import read_record, sidecar_bytes, sidecar_of
from gemini_imagegen.records import (
    RECORD_FORMAT,
    RecordedFile,
    RecordedImage,
    record_of,
    shareable,
    with_image,
)
from gemini_imagegen.request import Request
from gemini_imagegen.settings import Layer, build_plan
from tests.helpers import png_recording, png_with_text, save_with_sidecar, text_moved_after_pixels

# Records contain absolute paths.
HERE = Path.cwd()
CAT = ImageRequest("A cat")
TWO_ENLARGED = UpscaleRequest(["a.png", "b.png"], "4K")
AN_IMAGE = RecordedImage(RecordedFile.of("saved.jpg", b"an image"))
REQUESTS: list[Request] = [
    CAT,
    ImageRequest("A cat", aspect_ratio="1:1", output_format="webp"),
    ImageRequest("A cat", model="pro", aspect_ratio="4:3", thinking_level="low", temperature=0.5),
    ImageRequest("A cat", model="nb21", google_search=True, image_size="4K"),
    ImageRequest("A logo", transparent=True, image_size="1280x720"),
    ImageRequest(
        "A logo", svg=True, inputs=["https://youtu.be/abc", HERE / "a.pdf", HERE / "b.mp4"]
    ),
    ImageRequest("Add a balloon", inputs=[HERE / "photo.jpg"], mask=HERE / "sky.png"),
    UpscaleRequest([HERE / "photo.jpg", HERE / "cat.png"], "4K", temperature=0.5),
    # A type that the file's name does not suggest.
    ImageRequest("A poster", inputs=[VideoFile(HERE / "clip.bin", "video/x-matroska")]),
]


def request_from(options: Any) -> Request:
    """Return the request that --like makes from a record's options."""
    (run,) = build_plan({}, [Layer(options, "the record")], sweep_name="").runs
    return run.job.request


def in_a_sidecar(record: Any, path: Path) -> Path:
    path.write_bytes(sidecar_bytes(record))
    return path


def image_entry(**changes: object) -> dict[str, object]:
    """Return the "image" entry of a valid sidecar, with these changes."""
    entry = with_image({}, AN_IMAGE)["image"]
    assert isinstance(entry, dict)
    return {**entry, **changes}


# --- the layout ---


def test_a_record_holds_values_as_json_has_them_and_paths_in_full(tmp_path, monkeypatch):
    """This is a file format. A change here needs the next RECORD_VERSION."""
    monkeypatch.chdir(tmp_path)
    request_ = ImageRequest(
        "Add snow", inputs=["photo.jpg"], mask="sky.png", temperature=0.5, google_search=True
    )
    image = RecordedImage(
        RecordedFile("snow_2.svg", 3, "a" * 64),
        RecordedFile("snow_2.png", 4, "b" * 64),
        position=2,
        returned=3,
        source=1,
        converted=True,
    )
    assert json.loads(sidecar_bytes(with_image(record_of(request_), image))) == {
        "format": "gemini-imagegen-record",
        "version": 3,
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
        "withheld": [],
        "image": {
            "file": {"name": "snow_2.svg", "bytes": 3, "sha256": "a" * 64},
            "preview": {"name": "snow_2.png", "bytes": 4, "sha256": "b" * 64},
            "position": 2,
            "returned": 3,
            "source": 1,
            "converted": True,
        },
    }


def test_a_record_has_every_option():
    # Every option is recorded, so that readers do not need to know the defaults.
    assert set(record_of(CAT)) == {
        *("format", "version", "model_id", "prompt", "withheld", "image"),
        *ImageOptions.__annotations__,
        "upscale",
    }


def test_a_record_in_an_image_leaves_out_the_files(tmp_path):
    edit = ImageRequest("Add a balloon", inputs=["photo.jpg"], mask="sky.png")
    image = png_recording(tmp_path / "saved.png", edit)
    with Image.open(image) as opened:
        assert "photo.jpg" not in opened.info[RECORD_FORMAT]
        assert "sky.png" not in opened.info[RECORD_FORMAT]
    record = read_record(image)
    assert record.withheld == ("inputs", "mask")
    assert record.options.keys() & {"inputs", "mask"} == set()


# --- reading back ---


@pytest.mark.parametrize("request_", REQUESTS, ids=str)
def test_a_sidecar_gives_back_the_request_it_was_written_for(request_, tmp_path):
    sidecar = in_a_sidecar(record_of(request_), tmp_path / "saved.json")
    assert request_from(read_record(sidecar).options) == request_


@pytest.mark.parametrize(
    "request_", [request for request in REQUESTS if not request.inputs], ids=str
)
def test_a_png_gives_back_a_request_that_named_no_file(request_, tmp_path):
    record = read_record(png_recording(tmp_path / "saved.png", request_))
    assert request_from(record.options) == request_
    assert (record.withheld, record.image) == ((), None)


def test_a_png_is_read_wherever_its_text_lies(tmp_path):
    image = png_recording(tmp_path / "saved.png", ImageRequest("A cat", temperature=0.5))
    assert read_record(text_moved_after_pixels(image)).options["temperature"] == 0.5


def test_a_pngs_record_is_found_without_decoding_its_pixels(tmp_path, monkeypatch):
    image = png_recording(tmp_path / "saved.png", CAT)
    monkeypatch.setattr(Image.Image, "load", Mock(side_effect=AssertionError("decoded")))
    assert read_record(image).options["prompt"] == "A cat"


def test_the_model_is_the_one_with_the_id_recorded_whatever_it_is_called_now(tmp_path):
    renamed = {**record_of(CAT), "model": "an-alias-since-reused", "model_id": "gemini-3-pro-image"}
    assert read_record(in_a_sidecar(renamed, tmp_path / "saved.json")).options["model"] == "pro"


def test_a_model_that_has_gone_is_passed_on_by_the_id_recorded(tmp_path):
    gone = {**record_of(CAT), "model_id": "gemini-2.5-flash-image"}
    with pytest.raises(RequestError, match=r"Unknown model 'gemini-2\.5-flash-image'"):
        request_from(read_record(in_a_sidecar(gone, tmp_path / "saved.json")).options)


@pytest.mark.parametrize("name", ["saved.jpg", "saved.png", "saved.gif"])
def test_an_image_that_records_nothing_has_an_empty_record(tmp_path, name):
    image = tmp_path / name
    # A GIF can have a 'background' entry of its own, which is a colour.
    Image.new("P", (4, 4)).convert("L").save(image, background=0)
    record = read_record(image)
    assert (record.entries, record.options) == ({}, {})


def test_the_sidecar_is_read_before_the_image(tmp_path):
    image = png_recording(tmp_path / "saved.png", ImageRequest("from the image"))
    assert read_record(image).options["prompt"] == "from the image"
    sidecar = save_with_sidecar(image, ImageRequest("from the sidecar"), image.read_bytes())
    assert sidecar == sidecar_of(image) == tmp_path / "saved.json"
    assert read_record(image).options["prompt"] == "from the sidecar"
    assert read_record(sidecar) == read_record(image)


# --- records that are refused ---


# Each is another program's file, not a damaged record.
@pytest.mark.parametrize(
    "written",
    [b"{not json", b"\xff\xfe", b'["a list"]', b'{"prompt": "x"}', b'{"version": 3, "name": "x"}'],
)
def test_a_file_that_only_has_the_sidecars_name_is_passed_over(tmp_path, written):
    image = png_recording(tmp_path / "saved.png", ImageRequest("from the image"))
    sidecar_of(image).write_bytes(written)
    assert read_record(image).options["prompt"] == "from the image"
    with pytest.raises(RequestError, match="gemini-imagegen did not write it"):
        read_record(sidecar_of(image))


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"version": 2}, "its layout is version 2, and this gemini-imagegen reads version 3"),
        ({"version": True}, "its layout has no version"),
        ({"version": None}, "its layout has no version"),
        ({"extra": 1}, "it holds 'extra'"),
        ({"prompt": None}, "its 'prompt' is of the wrong type"),
        ({"google_search": "true"}, "its 'google_search' is of the wrong type"),
        ({"temperature": True}, "its 'temperature' is of the wrong type"),
        ({"inputs": "a.png"}, "its 'inputs' is of the wrong type"),
        ({"inputs": ["a.png"]}, "one of its inputs is not described as an input is"),
        ({"inputs": [{"kind": "image", "path": "/a.png", "x": 1}]}, "one of its inputs"),
        ({"inputs": [{"kind": "image", "path": "a.png"}]}, "'a.png' is not a path in full"),
        ({"inputs": [{"kind": "youtube", "url": "https://x.org"}]}, "Not a YouTube URL"),
        ({"inputs": [{"kind": "video", "path": "/a", "mime_type": "text/x"}]}, "a video MIME type"),
        ({"mask": 1}, "its 'mask' is of the wrong type"),
        ({"mask": "sky.png"}, "'sky.png' is not a path in full"),
        ({"image": "saved.jpg"}, "its 'image' is of the wrong type"),
        ({"image": {"file": "saved.jpg"}}, "it lacks 'converted'"),
        ({"image": image_entry(position=True)}, "its 'position' is of the wrong type"),
        ({"image": image_entry(position=2)}, "the place that it gives its image does not exist"),
        ({"image": image_entry(position=0)}, "the place that it gives its image does not exist"),
        ({"image": image_entry(source=1)}, "the place that it gives its image does not exist"),
        # A record names a source only for an upscale, and for every image of one.
        (
            {**record_of(TWO_ENLARGED), "image": image_entry(source=2, returned=2)},
            "the place that it gives its image does not exist",
        ),
        (
            {**record_of(TWO_ENLARGED), "image": image_entry(source=1)},
            "the place that it gives its image does not exist",
        ),
        ({"withheld": ["prompt"]}, "what it says it leaves out does not fit"),
        ({"withheld": ["mask"], "mask": "/sky.png"}, "what it says it leaves out does not fit"),
        (
            {"withheld": ["inputs"], "image": image_entry()},
            "what it says it leaves out does not fit",
        ),
        ({"image": image_entry(file={"name": "x"})}, "it lacks 'bytes'"),
        (
            {"image": image_entry(preview={"name": "x", "bytes": 1, "sha256": "x"})},
            "its 'sha256' is not one",
        ),
    ],
    ids=str,
)
def test_a_record_that_no_request_writes_is_refused(tmp_path, changes, problem):
    sidecar = in_a_sidecar({**record_of(CAT), **changes}, tmp_path / "saved.json")
    with pytest.raises(RequestError) as refused:
        read_record(sidecar)
    assert str(refused.value).startswith(f"Cannot read the record {sidecar}: ")
    assert problem in str(refused.value)
    # The text of the image must not be used in its place.
    image = png_recording(tmp_path / "saved.png", ImageRequest("from the image"))
    with pytest.raises(RequestError, match="Cannot read the record"):
        read_record(image)


def test_a_record_that_lacks_an_option_is_not_filled_in_with_a_default(tmp_path):
    record = record_of(CAT)
    del record["transparent"]
    with pytest.raises(RequestError, match="it lacks 'transparent'"):
        read_record(in_a_sidecar(record, tmp_path / "saved.json"))


# Python can parse the first, but not print it. It cannot parse the second.
@pytest.mark.parametrize("levels", [3_000, 200_000])
@pytest.mark.parametrize("key", ["prompt", "version", "inputs", "image"])
def test_a_record_that_is_nested_too_deeply_is_refused(tmp_path, key, levels):
    text = json.dumps({**record_of(CAT), key: "HERE"})
    sidecar = tmp_path / "saved.json"
    sidecar.write_text(text.replace('"HERE"', "[" * levels + "]" * levels), encoding="utf-8")
    with pytest.raises(RequestError, match="Cannot read the record"):
        read_record(sidecar)


def test_a_record_in_an_image_never_names_files_to_send(tmp_path):
    """Anyone can have made the image, and --like sends the files that a record names."""
    for request_ in (
        ImageRequest("Describe this", inputs=[HERE / "secrets.png"]),
        ImageRequest("Edit this", inputs=[HERE / "photo.png"], mask=HERE / "secrets.png"),
    ):
        text = {RECORD_FORMAT: json.dumps(record_of(request_))}
        image = png_with_text(tmp_path / "saved.png", **text)
        with pytest.raises(RequestError, match="it names files, which a record in an image never"):
            read_record(image)


@pytest.mark.parametrize("written", ["{not json", "[]", '{"format": "other"}'])
def test_text_under_the_records_name_that_is_not_one_is_refused(tmp_path, written):
    image = png_with_text(tmp_path / "saved.png", **{RECORD_FORMAT: written})
    with pytest.raises(RequestError, match="gemini-imagegen did not write it"):
        read_record(image)


def test_a_damaged_record_in_an_image_is_refused(tmp_path):
    written = json.dumps({**shareable(record_of(CAT)), "version": 4})
    image = png_with_text(tmp_path / "saved.png", **{RECORD_FORMAT: written})
    with pytest.raises(RequestError, match=r"the record in .*saved\.png: its layout is version 4"):
        read_record(image)


# --- files that cannot be read ---


@pytest.mark.parametrize("name", ["missing.png", "missing.json", "", "a-file/missing.png"])
def test_a_missing_file_is_a_request_error(tmp_path, name):
    (tmp_path / "a-file").write_bytes(b"")
    path = tmp_path / name if name else Path()
    with pytest.raises(RequestError, match=r"File not found|it is not a file"):
        read_record(path)


def test_the_sidecar_of_a_missing_image_is_pointed_out(tmp_path):
    sidecar = in_a_sidecar(record_of(CAT), tmp_path / "saved.json")
    with pytest.raises(RequestError) as refused:
        read_record(tmp_path / "saved.png")
    assert f"If {sidecar} is its record, you can select it directly" in str(refused.value)


def test_an_impossible_name_is_a_request_error(tmp_path):
    for name in ("a\0b.png", "a" * 300 + ".png"):
        with pytest.raises(RequestError, match="Cannot read"):
            read_record(tmp_path / name)


def test_a_file_that_is_not_an_image_is_a_request_error(tmp_path):
    (tmp_path / "saved.png").write_bytes(b"not an image")
    with pytest.raises(RequestError, match="as an image"):
        read_record(tmp_path / "saved.png")


def test_a_sidecar_that_cannot_be_opened_is_an_error_and_not_passed_over(tmp_path):
    image = png_recording(tmp_path / "saved.png", CAT)
    sidecar_of(image).mkdir()
    with pytest.raises(RequestError, match=r"Cannot read the record .*saved\.json"):
        read_record(image)


# --- the image that a sidecar is of ---


def saved_with_a_sidecar(directory: Path, data: bytes = b"the image") -> tuple[Path, Path]:
    image = directory / "saved.jpg"
    return image, save_with_sidecar(image, CAT, data)


def test_a_sidecar_says_which_file_it_was_written_for(tmp_path):
    image, _sidecar = saved_with_a_sidecar(tmp_path)
    digest = hashlib.sha256(b"the image").hexdigest()
    assert read_record(image).image == RecordedImage(RecordedFile("saved.jpg", 9, digest))


@pytest.mark.parametrize("since", [b"something else, put there since", b"THE IMAGE"])
def test_a_sidecar_is_not_the_record_of_another_image_beside_it(tmp_path, since):
    image, sidecar = saved_with_a_sidecar(tmp_path)
    image.write_bytes(since)
    with pytest.raises(RequestError) as refused:
        read_record(image)
    message = f"{sidecar} is not the record of {image}: it was written for saved.jpg"
    assert str(refused.value).startswith(message)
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
    image = RecordedImage(
        RecordedFile.of("icon.svg", b"<svg/>"), RecordedFile.of("icon.png", b"its preview")
    )
    record = with_image(record_of(ImageRequest("An icon", svg=True)), image)
    in_a_sidecar(record, tmp_path / "icon.json")
    assert read_record(drawing) == read_record(preview)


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
    sidecar = in_a_sidecar(record_of(CAT), tmp_path / "saved.json")
    (tmp_path / "saved.jpg").write_bytes(b"an image")
    with pytest.raises(RequestError, match="it was written for no file"):
        read_record(tmp_path / "saved.jpg")
    assert read_record(sidecar).image is None


# --- the text of versions 0.1 and 0.2 ---

OLD_TEXT = {"prompt": "A cat", "model": "gemini-nano-banana-3", "aspect_ratio": "1:1"}


def test_text_from_an_earlier_version_is_still_read(tmp_path):
    image = png_with_text(tmp_path / "saved.png", **OLD_TEXT, temperature="0.5", Software="other")
    for record in (read_record(image), read_record(text_moved_after_pixels(image))):
        assert record.entries == {**OLD_TEXT, "temperature": "0.5"}
        assert request_from(record.options) == replace(CAT, aspect_ratio="1:1", temperature=0.5)


def test_text_that_no_release_wrote_is_not_read(tmp_path):
    text = {**OLD_TEXT, "record_version": "2", "inputs": "1"}
    assert not read_record(png_with_text(tmp_path / "saved.png", **text)).entries


def test_the_flags_of_earlier_text_are_read(tmp_path):
    flags = {"google_search": "true", "background": "transparent", "svg_preview": "true"}
    options = read_record(png_with_text(tmp_path / "saved.png", **OLD_TEXT, **flags)).options
    assert [options[name] for name in ("google_search", "transparent", "svg")] == [True] * 3
    assert options["upscale"] is False


@pytest.mark.parametrize(
    ("text", "withheld"),
    [({"mask_edit": "true"}, ("inputs", "mask")), ({"upscale": "true"}, ("inputs",)), ({}, ())],
)
def test_earlier_text_says_that_files_were_used(tmp_path, text, withheld):
    image = png_with_text(tmp_path / "saved.png", **OLD_TEXT, **text)
    assert read_record(image).withheld == withheld


def test_text_from_the_first_version_is_read_whichever_model_made_it(tmp_path):
    text = {**OLD_TEXT, "model": "imagen-4.0-ultra-generate-001"}
    assert read_record(png_with_text(tmp_path / "saved.png", **text)).options["prompt"] == "A cat"


def test_an_earlier_temperature_that_is_no_number_is_kept_to_be_checked_later(tmp_path):
    image = png_with_text(tmp_path / "saved.png", **OLD_TEXT, temperature="warm")
    # The value is only checked if it is used, because it may be replaced.
    assert read_record(image).options["temperature"] == "warm"


# Other programs store a prompt under the same key, ComfyUI among them.
@pytest.mark.parametrize("text", [{}, {"model": "another-model"}, {"temperature": "0.5"}])
def test_a_png_from_another_program_records_nothing(tmp_path, text):
    image = png_with_text(tmp_path / "saved.png", prompt='{"3": {}}', workflow="{}", **text)
    assert read_record(image).entries == {}
    assert read_record(text_moved_after_pixels(image)).entries == {}
