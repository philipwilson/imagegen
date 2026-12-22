"""Tests of how images are saved: which parts, in what format, under what names."""

import hashlib
import io
import json
import os
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from google.genai import types
from PIL import Image, ImageCms
from PIL.JpegImagePlugin import JpegImageFile

from gemini_imagegen import ImageRequest, UnsavedImage, formats, reservation
from gemini_imagegen.output import WriteError
from gemini_imagegen.records import read_record, record_of
from tests.helpers import (
    RunFiles,
    blob_part,
    image_part,
    jpeg_part,
    numbered,
    png_bytes,
    refuse_to_create,
    returned_images,
    svg_part,
)

# The time at which every run in the naming tests starts.
SAME_SECOND = datetime(2026, 12, 19, 21, 35, 50)


def saved(files):
    """Return every image file that a run saved, including previews, in order."""
    return tuple(path for image in files.images for path in image.files)


def left_in(directory):
    """Return the names of the files in directory, except hidden ones such as claims."""
    return sorted(path.name for path in directory.iterdir() if not path.name.startswith("."))


@pytest.mark.parametrize("output_format", formats.OUTPUT_FORMATS)
def test_every_format_saves_a_readable_image(tmp_path, output_format):
    files = RunFiles(tmp_path, output_format, {"prompt": "a cat"})
    files.save_images(returned_images([blob_part(png_bytes((255, 0, 0, 255), mode="RGBA"))]))
    with Image.open(saved(files)[0]) as img:
        assert img.format == output_format.upper()


def test_only_jpeg_cannot_store_alpha():
    assert [f for f in formats.OUTPUT_FORMATS if not formats.stores_alpha(f)] == ["jpeg"]


def test_only_png_records_the_options():
    assert [f for f in formats.OUTPUT_FORMATS if formats.carries_metadata(f)] == ["png"]


@pytest.mark.parametrize(
    ("part", "name"),
    [
        (jpeg_part, "1.jpg"),
        (image_part, "1.png"),
        (lambda: blob_part(b"RIFF0000WEBP", "image/webp"), "1.webp"),
    ],
)
def test_with_no_format_asked_for_an_image_is_saved_as_the_model_returned_it(tmp_path, part, name):
    # The bytes are unchanged, because a conversion would lose the Content Credentials.
    returned = part()
    files = RunFiles(tmp_path, None, {"prompt": "a cat"})
    files.save_images(returned_images([returned]))
    assert numbered(saved(files)) == [name]
    assert saved(files)[0].read_bytes() == returned.inline_data.data


def test_with_no_format_asked_for_an_image_in_an_unknown_format_is_saved_as_png(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="BMP")
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(buffer.getvalue(), "image/bmp")]))
    assert numbered(saved(files)) == ["1.png"]


def test_an_image_that_cannot_be_converted_is_saved_as_it_came(tmp_path, caplog):
    truncated = png_bytes(size=(64, 64))[:60]
    files = RunFiles(tmp_path, "jpeg", {})
    files.save_images(returned_images([blob_part(truncated)]))
    assert numbered(saved(files)) == ["1.png"]
    assert saved(files)[0].read_bytes() == truncated
    assert "could not be converted" in caplog.text


def test_a_mime_type_with_parameters_is_still_recognised(tmp_path):
    part = jpeg_part()
    part.inline_data.mime_type = "image/jpeg; charset=binary"
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([part]))
    assert numbered(saved(files)) == ["1.jpg"]


def test_png_carries_the_metadata(tmp_path):
    files = RunFiles(tmp_path, "png", {"prompt": "a cat", "model": "m"})
    files.save_images(returned_images([image_part()]))
    with Image.open(saved(files)[0]) as img:
        assert img.info["prompt"] == "a cat"
        assert img.info["model"] == "m"


def test_files_are_numbered_across_responses(tmp_path):
    files = RunFiles(tmp_path, "png", {})
    files.save_images(returned_images([image_part("red"), image_part("blue")]))
    files.save_images(returned_images([image_part("green")]))
    assert numbered(saved(files)) == ["1.png", "2.png", "3.png"]
    assert all(path.parent == tmp_path for path in saved(files))


def test_a_response_without_parts_saves_nothing(tmp_path):
    files = RunFiles(tmp_path, "png", {})
    files.save_images(returned_images([]))
    assert saved(files) == ()


def test_webp_output(tmp_path):
    files = RunFiles(tmp_path, "webp", {})
    files.save_images(returned_images([image_part()]))
    assert numbered(saved(files)) == ["1.webp"]
    with Image.open(saved(files)[0]) as img:
        assert img.format == "WEBP"


def test_webp_falls_back_to_png_when_the_image_exceeds_webps_limit(tmp_path, caplog):
    files = RunFiles(tmp_path, "webp", {"prompt": "a secret"})
    files.save_images(returned_images([blob_part(png_bytes(size=(16383 + 1, 2)))]))
    assert numbered(saved(files)) == ["1.png"]
    with Image.open(saved(files)[0]) as img:
        assert img.format == "PNG"
        # The prompt is only recorded in a PNG that was requested, not in a fallback.
        assert "prompt" not in img.info
    assert "saving as PNG instead" in caplog.text


def test_an_image_saved_as_png_for_want_of_a_known_format_records_nothing(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="BMP")
    files = RunFiles(tmp_path, None, {"prompt": "a secret"})
    files.save_images(returned_images([blob_part(buffer.getvalue(), "image/bmp")]))
    with Image.open(saved(files)[0]) as img:
        assert "prompt" not in img.info


def test_an_empty_image_is_not_saved(tmp_path, caplog):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(b"", "image/png"), jpeg_part()]))
    assert numbered(saved(files)) == ["1.jpg"]
    assert "Skipped returned image 1: it came empty" in caplog.text
    assert files.unsaved == (UnsavedImage(1, "it came empty"),)
    assert [image.position for image in files.images] == [2]


def test_an_image_of_exactly_webps_limit_is_saved_as_webp(tmp_path):
    files = RunFiles(tmp_path, "webp", {})
    files.save_images(returned_images([blob_part(png_bytes(size=(16383, 2)))]))
    assert numbered(saved(files)) == ["1.webp"]


def test_a_returned_image_is_kept_however_pillow_reports_that_it_cannot_convert_it(
    tmp_path, monkeypatch, caplog
):
    # For a broken PNG chunk, Pillow raises SyntaxError and not OSError.
    def broken(*_args, **_kwargs):
        raise SyntaxError("broken PNG file")

    returned = image_part()
    monkeypatch.setattr(Image.Image, "save", broken)
    files = RunFiles(tmp_path, "webp", {})
    files.save_images(returned_images([returned]))
    assert numbered(saved(files)) == ["1.png"]
    assert saved(files)[0].read_bytes() == returned.inline_data.data
    assert "could not be converted (broken PNG file); saving it as it came" in caplog.text


def test_jpeg_is_encoded_at_quality_90(tmp_path):
    gradient = Image.linear_gradient("L").convert("RGB")
    buffer = io.BytesIO()
    gradient.save(buffer, format="PNG")
    files = RunFiles(tmp_path, "jpeg", {})
    files.save_images(returned_images([blob_part(buffer.getvalue())]))
    expected = io.BytesIO()
    gradient.save(expected, format="JPEG", quality=90)
    with Image.open(saved(files)[0]) as img, Image.open(expected) as reference:
        assert isinstance(img, JpegImageFile)
        assert isinstance(reference, JpegImageFile)
        assert img.quantization == reference.quantization


def test_jpeg_shows_what_is_transparent_on_white(tmp_path):
    files = RunFiles(tmp_path, "jpeg", {})
    files.save_images(returned_images([blob_part(png_bytes((0, 0, 0, 0), mode="RGBA"))]))
    assert numbered(saved(files)) == ["1.jpg"]
    with Image.open(saved(files)[0]) as img:
        assert img.format == "JPEG"
        assert img.mode == "RGB"
        assert img.getpixel((0, 0)) == (255, 255, 255)


def test_jpeg_shows_a_colour_marked_transparent_on_white(tmp_path):
    # An RGB PNG has no alpha channel, but can mark one colour as transparent.
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (0, 255, 0)).save(buffer, format="PNG", transparency=(0, 255, 0))
    files = RunFiles(tmp_path, "jpeg", {})
    files.save_images(returned_images([blob_part(buffer.getvalue())]))
    with Image.open(saved(files)[0]) as img:
        assert img.getpixel((0, 0)) == (255, 255, 255)


def grey_in_16_bits(file_format, value, **options):
    """Return the bytes of a 16-bit grey image, which Pillow opens in a mode of its own."""
    if file_format == "PGM":  # opened as I
        return b"P5 4 4 65535\n" + value.to_bytes(2, "big") * 16
    buffer = io.BytesIO()
    mode = "I;16B" if file_format == "TIFF" else "I;16"
    Image.new(mode, (4, 4), value).save(buffer, format=file_format, **options)
    return buffer.getvalue()


@pytest.mark.parametrize("file_format", ["PNG", "TIFF", "PGM"])
@pytest.mark.parametrize(("value", "shown"), [(0, 0), (1000, 4), (32768, 128), (65535, 255)])
def test_grey_in_16_bits_keeps_its_brightness(tmp_path, file_format, value, shown):
    returned = returned_images([blob_part(grey_in_16_bits(file_format, value))])
    for output_format in ("webp", "jpeg"):
        files = RunFiles(tmp_path, output_format, {})
        files.save_images(returned)
        with Image.open(saved(files)[0]) as img:
            # The encoders are lossy.
            assert img.convert("L").getpixel((0, 0)) == pytest.approx(shown, abs=1)
    files = RunFiles(tmp_path, "png", {})
    files.save_images(returned)
    with Image.open(saved(files)[0]) as img:
        assert (img.format, img.getpixel((0, 0))) == ("PNG", value)


def test_a_transparent_colour_in_16_bits_stays_transparent(tmp_path):
    returned = [
        blob_part(grey_in_16_bits("PNG", value, transparency=1000)) for value in (1000, 1001)
    ]
    files = RunFiles(tmp_path, "webp", {})
    files.save_images(returned_images(returned))
    alphas = []
    for path in saved(files):
        with Image.open(path) as img:
            alphas.append(img.convert("RGBA").getchannel("A").getpixel((0, 0)))
    # The two values are the same in 8 bits.
    assert alphas == [0, 255]


@pytest.mark.parametrize("output_format", formats.OUTPUT_FORMATS)
def test_every_format_keeps_the_colour_profile(tmp_path, output_format):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="PNG", icc_profile=profile)
    files = RunFiles(tmp_path, output_format, {})
    files.save_images(returned_images([blob_part(buffer.getvalue())]))
    with Image.open(saved(files)[0]) as img:
        assert img.info["icc_profile"] == profile


def test_jpeg_bytes_from_the_model_are_written_unchanged(tmp_path):
    part = jpeg_part()
    files = RunFiles(tmp_path, "jpeg", {})
    files.save_images(returned_images([part]))
    assert saved(files)[0].read_bytes() == part.inline_data.data


@pytest.mark.parametrize("mime_type", ["IMAGE/JPEG", "image/jpeg; charset=binary"])
def test_a_mime_type_is_read_whatever_its_case_or_parameters(tmp_path, mime_type):
    data = jpeg_part().inline_data.data
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(data, mime_type)]))
    assert numbered(saved(files)) == ["1.jpg"]
    assert saved(files)[0].read_bytes() == data


def test_png_from_the_model_is_rewritten_to_carry_the_metadata(tmp_path):
    part = image_part()
    files = RunFiles(tmp_path, "png", {"prompt": "a cat"})
    files.save_images(returned_images([part]))
    assert saved(files)[0].read_bytes() != part.inline_data.data


def test_svg_and_its_preview_share_a_number(tmp_path, caplog):
    files = RunFiles(tmp_path, "png", {"svg_preview": "true"})
    # Real responses start with parts that hold only a signature.
    files.save_images(returned_images([types.Part(), svg_part(), image_part()]))
    files.save_images(returned_images([svg_part(), image_part()]))
    assert numbered(saved(files)) == ["1.svg", "1.png", "2.svg", "2.png"]
    assert saved(files)[0].read_bytes().startswith(b"<?xml")
    with Image.open(saved(files)[1]) as img:
        assert img.info["svg_preview"] == "true"
    assert caplog.text.count("(SVG preview)") == 2


@pytest.mark.parametrize("preview", [jpeg_part, image_part])
def test_svg_preview_takes_the_output_format(tmp_path, preview):
    files = RunFiles(tmp_path, "jpeg", {})
    files.save_images(returned_images([svg_part(), preview()]))
    assert numbered(saved(files)) == ["1.svg", "1.jpg"]


def test_unreadable_part_is_skipped_with_a_warning(tmp_path, caplog):
    files = RunFiles(tmp_path, "png", {})
    files.save_images(
        returned_images(
            [image_part("red"), blob_part(b"RIFFxxxx", "audio/wav"), image_part("blue")]
        )
    )
    assert numbered(saved(files)) == ["1.png", "2.png"]
    assert "Skipped returned image 2: it is not an image that can be read" in caplog.text
    assert [image.position for image in files.unsaved] == [2]
    assert [image.position for image in files.images] == [1, 3]


def test_unreadable_svg_preview_does_not_take_a_number(tmp_path, caplog):
    files = RunFiles(tmp_path, "png", {})
    files.save_images(returned_images([svg_part(), blob_part(b"junk", "application/octet-stream")]))
    files.save_images(returned_images([svg_part(), image_part()]))
    assert numbered(saved(files)) == ["1.svg", "2.svg", "2.png"]
    assert "Skipped the preview of an SVG: it is not an image that can be read" in caplog.text
    # A preview is part of its image, so no image is missing.
    assert files.unsaved == ()
    assert [image.no_preview_reason for image in files.images] == [
        "it is not an image that can be read",
        None,
    ]


@pytest.mark.parametrize(
    ("ending", "error", "reason"),
    [
        (".png", OSError(28, "No space left on device"), "it could not be written (No space left"),
        (".png", KeyboardInterrupt(), "the run stopped before it was saved"),
        (".json", OSError(28, "No space left on device"), "the run stopped before it was saved"),
    ],
)
def test_an_svg_says_why_its_preview_was_not_saved(tmp_path, monkeypatch, ending, error, reason):
    files = RunFiles(tmp_path, "png", {}, record=record_of(ImageRequest("A logo", svg=True)))
    refuse_to_create(monkeypatch, ending, error)
    with pytest.raises(type(error)):
        files.save_images(returned_images([svg_part(), image_part()]))
    (drawing,) = files.images
    assert drawing.preview is None
    assert drawing.no_preview_reason is not None
    assert drawing.no_preview_reason.startswith(reason)
    assert files.unsaved == ()


def test_a_raster_after_an_unreadable_preview_is_an_image_of_its_own(tmp_path, caplog):
    files = RunFiles(tmp_path, "png", {})
    junk = blob_part(b"junk", "application/octet-stream")
    files.save_images(returned_images([svg_part(), junk, image_part()]))
    assert numbered(saved(files)) == ["1.svg", "2.png"]
    assert "(SVG preview)" not in caplog.text


def test_images_are_every_image_saved_so_far(tmp_path):
    files = RunFiles(tmp_path, "png", {})
    files.save_images(returned_images([image_part(), image_part()]))
    assert numbered(image.path for image in files.images) == ["1.png", "2.png"]
    files.save_images(returned_images([types.Part(text="No.")]))
    files.save_images(returned_images([]))
    files.save_images(returned_images([image_part()]))
    # Responses without an image do not use up a file number.
    assert numbered(image.path for image in files.images) == ["1.png", "2.png", "3.png"]
    assert [image.position for image in files.images] == [1, 2, 1]


def test_each_image_file_is_announced_as_it_is_saved(tmp_path):
    announced: list[Path] = []
    files = RunFiles(tmp_path, None, {}, name="tabby", record={}, on_saved=announced.append)
    files.save_images(returned_images([jpeg_part(), svg_part(), image_part()]))
    assert [path.name for path in announced] == ["tabby_1.jpg", "tabby_2.svg", "tabby_2.png"]


def test_thoughts_and_text_are_not_saved(tmp_path):
    thought_image = blob_part(png_bytes("yellow"))
    thought_image.thought = True
    files = RunFiles(tmp_path, "png", {})
    files.save_images(
        returned_images(
            [
                types.Part(thought=True, text="planning layout..."),
                thought_image,
                types.Part(text="Here is your square."),
                types.Part(text=""),
                image_part("blue"),
            ]
        )
    )
    assert numbered(saved(files)) == ["1.png"]


def test_runs_started_in_the_same_second_do_not_overwrite_each_other(tmp_path):
    first = RunFiles(tmp_path, "png", {}, started=SAME_SECOND)
    first.save_images(returned_images([image_part("red")]))
    second = RunFiles(tmp_path, "png", {}, started=SAME_SECOND)
    second.save_images(returned_images([image_part("blue")]))
    assert [p.name for p in saved(first)] == ["gemini_20261219_213550_1.png"]
    assert [p.name for p in saved(second)] == ["gemini_20261219_213550-2_1.png"]
    with Image.open(saved(first)[0]) as img:
        assert img.getpixel((0, 0)) == (255, 0, 0)


def test_files_take_the_name_they_are_given(tmp_path):
    files = RunFiles(tmp_path, None, {}, name="tabby")
    files.save_images(returned_images([jpeg_part(), svg_part(), image_part()]))
    assert [p.name for p in saved(files)] == ["tabby_1.jpg", "tabby_2.svg", "tabby_2.png"]


def test_each_image_names_its_preview_and_its_sidecar(tmp_path):
    files = RunFiles(tmp_path, None, {}, name="tabby", record={"prompt": "a cat", "inputs": []})
    files.save_images(returned_images([jpeg_part(), svg_part(), image_part()]))
    photo, drawing = files.images
    assert (photo.path.name, photo.preview, photo.sidecar) == (
        "tabby_1.jpg",
        None,
        tmp_path / "tabby_1.json",
    )
    assert (drawing.path.name, drawing.preview, drawing.sidecar) == (
        "tabby_2.svg",
        tmp_path / "tabby_2.png",
        tmp_path / "tabby_2.json",
    )
    photo_data = (tmp_path / "tabby_1.jpg").read_bytes()
    assert json.loads((tmp_path / "tabby_1.json").read_text(encoding="utf-8")) == {
        "prompt": "a cat",
        "inputs": [],
        "image": {
            "file": "tabby_1.jpg",
            "bytes": len(photo_data),
            "sha256": hashlib.sha256(photo_data).hexdigest(),
            "position": 1,
            "returned": 2,
            "source": None,
            "converted": False,
            "preview": None,
        },
    }
    of_the_drawing = json.loads((tmp_path / "tabby_2.json").read_text(encoding="utf-8"))["image"]
    preview_data = (tmp_path / "tabby_2.png").read_bytes()
    assert (of_the_drawing["file"], of_the_drawing["position"]) == ("tabby_2.svg", 2)
    assert of_the_drawing["preview"] == {
        "file": "tabby_2.png",
        "bytes": len(preview_data),
        "sha256": hashlib.sha256(preview_data).hexdigest(),
    }


def test_an_image_whose_sidecar_could_not_be_written_names_none(tmp_path):
    files = RunFiles(tmp_path, None, {}, name="tabby", record={"prompt": "a cat"})
    (tmp_path / "tabby_1.json").mkdir()
    with pytest.raises(WriteError, match="File exists"):
        files.save_images(returned_images([jpeg_part()]))
    (image,) = files.images
    assert (image.path, image.sidecar) == (tmp_path / "tabby_1.jpg", None)


def test_no_sidecar_is_written_unless_a_record_is_given(tmp_path):
    RunFiles(tmp_path, None, {"prompt": "a cat"}).save_images(returned_images([jpeg_part()]))
    assert list(tmp_path.glob("*.json")) == []


def test_a_name_that_is_taken_gains_a_suffix(tmp_path):
    for _ in range(3):
        RunFiles(tmp_path, "png", {}, name="tabby").save_images(returned_images([image_part()]))
    assert left_in(tmp_path) == ["tabby-2_1.png", "tabby-3_1.png", "tabby_1.png"]


def test_a_name_is_claimed_before_any_file_is_written_under_it(tmp_path):
    # Two simultaneous runs, one saving a JPEG and the other a PNG. These files would not
    # collide, but their sidecars would, so the name itself has to be claimed.
    with (
        RunFiles(tmp_path, None, {}, name="pair", record={"prompt": "one"}) as first,
        RunFiles(tmp_path, None, {}, name="pair", record={"prompt": "two"}) as second,
    ):
        second.save_images(returned_images([image_part()]))
        first.save_images(returned_images([jpeg_part()]))
    assert left_in(tmp_path) == ["pair-2_1.json", "pair-2_1.png", "pair_1.jpg", "pair_1.json"]
    recorded = json.loads((tmp_path / "pair-2_1.json").read_text(encoding="utf-8"))
    assert (recorded["prompt"], recorded["image"]["file"]) == ("two", "pair-2_1.png")


def test_the_claim_on_a_name_ends_with_the_run(tmp_path):
    with RunFiles(tmp_path, None, {}, name="tabby"):
        assert [path.name for path in tmp_path.iterdir()] == [".tabby.claimed"]
    assert list(tmp_path.iterdir()) == []
    # Nothing was saved under the name, so it is free again.
    with RunFiles(tmp_path, None, {}, name="tabby") as again:
        again.save_images(returned_images([jpeg_part()]))
    assert left_in(tmp_path) == ["tabby_1.jpg"]


def test_a_name_is_taken_literally_when_looking_for_earlier_files(tmp_path):
    # As a glob pattern, [ab] would match a_1.png and not its own files.
    (tmp_path / "a_1.png").write_bytes(b"another run's")
    for _ in range(2):
        RunFiles(tmp_path, "png", {}, name="[ab]").save_images(returned_images([image_part()]))
    assert left_in(tmp_path) == ["[ab]-2_1.png", "[ab]_1.png", "a_1.png"]


def test_a_run_keeps_one_name_for_all_its_files(tmp_path):
    # Only the second run's preview would collide with the first run's file, but the
    # SVG and its preview must have the same name.
    first = RunFiles(tmp_path, "png", {}, started=SAME_SECOND)
    second = RunFiles(tmp_path, "png", {}, started=SAME_SECOND)
    first.save_images(returned_images([image_part()]))
    second.save_images(returned_images([svg_part(), image_part()]))
    first.save_images(returned_images([image_part()]))
    assert [p.name for p in saved(first)] == [
        "gemini_20261219_213550_1.png",
        "gemini_20261219_213550_2.png",
    ]
    assert [p.name for p in saved(second)] == [
        "gemini_20261219_213550-2_1.svg",
        "gemini_20261219_213550-2_1.png",
    ]


def test_a_file_that_appears_under_the_runs_name_is_not_overwritten(tmp_path):
    files = RunFiles(tmp_path, "png", {}, started=SAME_SECOND)
    files.save_images(returned_images([image_part()]))
    intruder = tmp_path / "gemini_20261219_213550_2.png"
    intruder.write_bytes(b"someone else's")
    # The run owns the name, so something else wrote this file. The run fails instead of
    # overwriting the file or changing its own name.
    with pytest.raises(WriteError, match="File exists"):
        files.save_images(returned_images([image_part()]))
    assert intruder.read_bytes() == b"someone else's"
    assert [p.name for p in saved(files)] == ["gemini_20261219_213550_1.png"]


def test_the_directory_is_created_and_checked_when_the_files_are_set_up(tmp_path):
    RunFiles(tmp_path / "a" / "b", None, {})
    assert (tmp_path / "a" / "b").is_dir()
    assert left_in(tmp_path / "a" / "b") == []
    blocker = tmp_path / "a_file"
    blocker.write_text("in the way")
    with pytest.raises(OSError, match="a_file"):
        RunFiles(blocker / "out", None, {})


@pytest.mark.parametrize(
    "failure", [OSError(28, "No space left on device"), KeyboardInterrupt("No space left")]
)
def test_a_file_that_is_not_written_in_full_is_not_left_behind(tmp_path, monkeypatch, failure):
    files = RunFiles(tmp_path, None, {})
    real_open = Path.open

    def open_a_file_that_fills_the_disk(self, mode="r", *args, **kwargs):
        opened = real_open(self, mode, *args, **kwargs)
        if "x" in mode:

            def write(data):
                type(opened).write(opened, data[:3])
                raise failure

            monkeypatch.setattr(opened, "write", write, raising=False)
        return opened

    monkeypatch.setattr(Path, "open", open_a_file_that_fills_the_disk)
    with pytest.raises(type(failure), match="No space left"):
        files.save_images(returned_images([jpeg_part()]))
    assert files.images == ()
    assert left_in(tmp_path) == []


class _FailsOnClose:
    """A file that can be written to but fails when it is closed, as on a full disk."""

    def __init__(self, opened):
        self._opened = opened

    def write(self, data):
        return self._opened.write(data[:5])

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._opened.close()
        raise OSError(27, "File too large")


@pytest.mark.parametrize("ending", ["_1.jpg", "_1.json"])
def test_a_file_that_fails_as_it_is_closed_is_not_left_behind(tmp_path, monkeypatch, ending):
    real_open = Path.open

    def open_(self, mode="r", *args, **kwargs):
        opened = real_open(self, mode, *args, **kwargs)
        return _FailsOnClose(opened) if self.name.endswith(ending) else opened

    monkeypatch.setattr(Path, "open", open_)
    files = RunFiles(tmp_path, None, {}, name="tabby", record={"prompt": "a cat"})
    with pytest.raises(OSError, match="File too large"):
        files.save_images(returned_images([jpeg_part()]))
    assert all(not name.endswith(ending) for name in left_in(tmp_path))


def test_a_file_in_the_way_is_not_removed(tmp_path):
    files = RunFiles(tmp_path, None, {}, name="tabby")
    (tmp_path / "tabby_1.jpg").write_bytes(b"someone else's")
    with pytest.raises(WriteError, match="File exists"):
        files.save_images(returned_images([jpeg_part()]))
    assert (tmp_path / "tabby_1.jpg").read_bytes() == b"someone else's"


def test_names_that_differ_only_in_case_are_one_name(tmp_path):
    # On a case-insensitive disk, Sun_1.json would also be the sidecar of sun_1.png.
    with RunFiles(tmp_path, None, {}, name="Sun", record={"prompt": "red"}) as first:
        first.save_images(returned_images([jpeg_part()]))
    with RunFiles(tmp_path, None, {}, name="sun") as second:
        second.save_images(returned_images([image_part()]))
    with RunFiles(tmp_path, None, {}, name="SUN") as third:
        third.save_images(returned_images([jpeg_part()]))
    assert left_in(tmp_path) == ["SUN-3_1.jpg", "Sun_1.jpg", "Sun_1.json", "sun-2_1.png"]


def test_a_claim_that_cannot_be_removed_is_warned_about(tmp_path, monkeypatch, caplog):
    def unlink(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    with RunFiles(tmp_path, None, {}, name="tabby") as files:
        files.save_images(returned_images([jpeg_part()]))
        monkeypatch.setattr(Path, "unlink", unlink)
    assert f"Could not remove {tmp_path / '.tabby.claimed'}: Permission denied." in caplog.text


def test_an_empty_preview_is_still_the_svgs_preview(tmp_path, caplog):
    files = RunFiles(tmp_path, "png", {})
    files.save_images(returned_images([svg_part(), blob_part(b"", "image/png"), image_part()]))
    assert numbered(saved(files)) == ["1.svg", "2.png"]
    assert files.images[0].preview is None
    assert "(SVG preview)" not in caplog.text


def test_two_spellings_of_one_name_do_not_share_a_sidecar(tmp_path):
    # An é as one code point and as two. To macOS, both are the same name.
    composed = "Caf\N{LATIN SMALL LETTER E WITH ACUTE}"
    decomposed = "Cafe\N{COMBINING ACUTE ACCENT}"
    record = record_of(ImageRequest("first"))
    with RunFiles(tmp_path, None, {}, name=composed, record=record) as first:
        first.save_images(returned_images([jpeg_part()]))
    second_request = ImageRequest("second", output_format="png")
    with RunFiles(tmp_path, "png", second_request.metadata(), name=decomposed) as second:
        second.save_images(returned_images([image_part()]))
    (image,) = second.images
    # The second run keeps its spelling, and gets a suffix.
    assert image.path.name == f"{decomposed}-2_1.png"
    assert read_record(image.path).options["prompt"] == "second"
    assert read_record(first.images[0].path).options["prompt"] == "first"


def test_names_that_differ_only_in_case_cannot_both_be_claimed(tmp_path):
    # This also holds on a case-sensitive disk, because the claim's name is normalised.
    with (
        RunFiles(tmp_path, None, {}, name="Sun") as first,
        RunFiles(tmp_path, None, {}, name="sun") as second,
    ):
        first.save_images(returned_images([jpeg_part()]))
        second.save_images(returned_images([jpeg_part()]))
    assert left_in(tmp_path) == ["Sun_1.jpg", "sun-2_1.jpg"]


@pytest.mark.parametrize(
    ("mode", "colour", "transparency"),
    [("RGB", (255, 0, 0), (255, 0, 0)), ("L", 200, 200), ("P", 3, 3)],
)
def test_webp_keeps_a_colour_marked_transparent_as_transparent(
    tmp_path, mode, colour, transparency
):
    image = Image.new(mode, (4, 4), colour)
    if mode == "P":
        image.putpalette([shade for shade in range(256) for _ in "RGB"])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", transparency=transparency)
    files = RunFiles(tmp_path, "webp", {})
    files.save_images(returned_images([blob_part(buffer.getvalue())]))
    with Image.open(saved(files)[0]) as img:
        assert img.format == "WEBP"
        assert img.convert("RGBA").getchannel("A").getpixel((0, 0)) == 0


def on_its_side_jpeg() -> bytes:
    """Return a JPEG stored as 2x4, whose EXIF orientation displays it as 4x2."""
    image = Image.new("RGB", (2, 4), "red")
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


@pytest.mark.parametrize("output_format", ["png", "webp"])
def test_a_converted_image_is_turned_the_way_the_original_is_displayed(tmp_path, output_format):
    files = RunFiles(tmp_path, output_format, {})
    files.save_images(returned_images([blob_part(on_its_side_jpeg(), "image/jpeg")]))
    with Image.open(saved(files)[0]) as img:
        assert img.size == (4, 2)
        assert img.getexif().get(0x0112, 1) == 1


def test_an_image_that_is_not_converted_keeps_its_orientation_data(tmp_path):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(on_its_side_jpeg(), "image/jpeg")]))
    assert saved(files)[0].read_bytes() == on_its_side_jpeg()


def test_an_image_is_announced_once_its_sidecar_is_there(tmp_path):
    seen: list[bool] = []

    def look(path: Path) -> None:
        seen.append(path.with_suffix(".json").exists())

    files = RunFiles(tmp_path, None, {}, name="tabby", record={}, on_saved=look)
    files.save_images(returned_images([jpeg_part(), svg_part(), image_part()]))
    assert seen == [True, True, True]


def test_an_image_whose_sidecar_could_not_be_written_is_not_announced(tmp_path):
    announced: list[Path] = []
    files = RunFiles(tmp_path, None, {}, name="tabby", record={}, on_saved=announced.append)
    (tmp_path / "tabby_1.json").mkdir()
    with pytest.raises(WriteError, match="File exists"):
        files.save_images(returned_images([jpeg_part()]))
    assert announced == []
    assert [image.path for image in files.images] == [tmp_path / "tabby_1.jpg"]


def test_a_claim_is_given_up_if_the_directory_cannot_be_looked_through(tmp_path, monkeypatch):
    claimed: list[str] = []

    def unreadable(self: Path) -> None:
        claimed.extend(path.name for path in os.scandir(self))
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "iterdir", unreadable)
    with pytest.raises(PermissionError):
        RunFiles(tmp_path, None, {}, name="tabby")
    monkeypatch.undo()
    # The claim existed while the directory was listed, and is gone now.
    assert claimed == [".tabby.claimed"]
    assert list(tmp_path.iterdir()) == []


def test_closing_twice_does_not_give_up_another_runs_claim(tmp_path):
    first = RunFiles(tmp_path, None, {}, name="tabby")
    first.close()
    with RunFiles(tmp_path, None, {}, name="tabby"):
        first.close()
        assert [path.name for path in tmp_path.iterdir()] == [".tabby.claimed"]


def test_a_name_must_leave_room_for_the_last_image_expected(tmp_path):
    # NAME_999.json has the maximum length on most disks, so NAME_1000.json is too long.
    name = "a" * 246
    with pytest.raises(OSError, match="too long"):
        RunFiles(tmp_path, None, {}, name=name, expected=1000)
    assert list(tmp_path.iterdir()) == []
    with RunFiles(tmp_path, None, {}, name=name, expected=999):
        assert [path.name for path in tmp_path.iterdir()] == [f".{name}.claimed"]


def test_asking_the_directory_for_room_survives_what_a_killed_run_left(tmp_path):
    left_behind = tmp_path / ".tabby_1.jso"
    left_behind.touch()
    with RunFiles(tmp_path, None, {}, name="tabby") as files:
        files.save_images(returned_images([jpeg_part()]))
    assert left_behind.exists()
    assert left_in(tmp_path) == ["tabby_1.jpg"]


def test_names_that_are_taken_cost_no_listing_of_the_directory_each(tmp_path, monkeypatch):
    for attempt in ("", *(f"-{number}" for number in range(2, 40))):
        (tmp_path / f"tabby{attempt}_1.jpg").touch()
    listings = []
    iterdir = Path.iterdir

    def format_count(self: Path) -> object:
        listings.append(self)
        return iterdir(self)

    monkeypatch.setattr(Path, "iterdir", format_count)
    with RunFiles(tmp_path, None, {}, name="tabby") as files:
        files.save_images(returned_images([jpeg_part()]))
    assert saved(files) == (tmp_path / "tabby-40_1.jpg",)
    # One listing under the first claim, one of all names, and one under the last claim.
    assert len(listings) == 3


def test_a_free_name_costs_one_listing_of_the_directory(tmp_path, monkeypatch):
    listings = []
    iterdir = Path.iterdir

    def counted(self: Path) -> object:
        listings.append(self)
        return iterdir(self)

    monkeypatch.setattr(Path, "iterdir", counted)
    with RunFiles(tmp_path, None, {}, name="tabby"):
        pass
    assert len(listings) == 1


def test_a_file_that_appears_as_a_name_is_claimed_still_costs_the_name(tmp_path, monkeypatch):
    (tmp_path / "tabby_1.jpg").touch()
    # Simulate a file that was written after the directory was first listed.
    monkeypatch.setattr(reservation, "_names_with_files", lambda _directory: set())
    with RunFiles(tmp_path, None, {}, name="tabby") as files:
        files.save_images(returned_images([jpeg_part()]))
    assert saved(files) == (tmp_path / "tabby-2_1.jpg",)


def test_a_file_is_named_for_what_it_holds_not_what_it_is_called(tmp_path):
    files = RunFiles(tmp_path, None, {})
    png = png_bytes()
    files.save_images(returned_images([blob_part(png, "image/jpeg"), blob_part(png, "audio/wav")]))
    assert numbered(saved(files)) == ["1.png", "2.png"]
    assert [path.read_bytes() for path in saved(files)] == [png, png]
    assert [image.converted for image in files.images] == [False, False]


def test_an_image_says_whether_it_was_converted(tmp_path):
    files = RunFiles(tmp_path, "webp", {})
    files.save_images(returned_images([image_part()]))
    assert [image.converted for image in files.images] == [True]


@pytest.mark.parametrize("text", [b"Bad gateway", b""])
def test_what_is_called_an_svg_and_is_not_one_is_not_saved(tmp_path, caplog, text):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(text, "image/svg+xml"), jpeg_part()]))
    # Without an SVG, the raster is an image of its own and not a preview.
    assert numbered(saved(files)) == ["1.jpg"]
    assert [image.position for image in files.unsaved] == [1]
    assert "(SVG preview)" not in caplog.text


def test_an_svg_in_utf_16_is_an_svg(tmp_path):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part("<svg/>".encode("utf-16"), "image/svg+xml")]))
    assert numbered(saved(files)) == ["1.svg"]


def _cmyk_tiff() -> bytes:
    buffer = io.BytesIO()
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("CMYK", (4, 4), (0, 255, 255, 0)).save(buffer, format="TIFF", icc_profile=profile)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("output_format", "suffix"), [(None, "png"), ("png", "png"), ("jpeg", "jpg"), ("webp", "webp")]
)
def test_an_image_in_another_colour_space_is_converted_whatever_the_format(
    tmp_path, output_format, suffix
):
    files = RunFiles(tmp_path, output_format, {})
    files.save_images(returned_images([blob_part(_cmyk_tiff(), "image/tiff")]))
    assert numbered(saved(files)) == [f"1.{suffix}"]
    with Image.open(saved(files)[0]) as image:
        assert image.mode == "RGB"
        # The profile described the original colours, not the converted ones.
        assert "icc_profile" not in image.info
        red, green, blue = image.tobytes()[:3]
    assert red > 200
    assert green < 60
    assert blue < 60


def test_an_image_that_was_read_and_cannot_be_encoded_is_saved_as_it_came(
    tmp_path, monkeypatch, caplog
):
    def encode(_image: Image.Image, _metadata: object) -> bytes:
        raise OSError("encoder error -2")

    monkeypatch.setattr(formats, "FALLBACK_FORMAT", formats.FALLBACK_FORMAT._replace(encode=encode))
    monkeypatch.setattr("gemini_imagegen.output.FALLBACK_FORMAT", formats.FALLBACK_FORMAT)
    tiff = _cmyk_tiff()
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(tiff, "image/tiff")]))
    assert numbered(saved(files)) == ["1.tiff"]
    assert saved(files)[0].read_bytes() == tiff
    assert "could not be converted (encoder error -2)" in caplog.text
    assert files.unsaved == ()


def test_nothing_is_written_once_the_files_are_closed(tmp_path):
    files = RunFiles(tmp_path, None, {}, name="tabby")
    files.close()
    with pytest.raises(RuntimeError, match="given up"):
        files.save_images(returned_images([jpeg_part()]))
    assert list(tmp_path.iterdir()) == []


def test_a_write_that_fails_is_reported_though_its_file_cannot_be_removed(tmp_path, monkeypatch):
    class Full(io.BytesIO):
        def write(self, _data: object) -> int:
            raise OSError(28, "No space left on device")

    monkeypatch.chdir(tmp_path)
    files = RunFiles(Path("out"), None, {}, name="tabby")
    monkeypatch.setattr(Path, "open", lambda _self, *_args, **_kwargs: Full())
    monkeypatch.setattr(Path, "unlink", Mock(side_effect=PermissionError("locked")))
    with pytest.raises(WriteError, match="No space left on device") as exc:
        files.save_images(returned_images([jpeg_part()]))
    assert exc.value.filename == "out/tabby_1.jpg"


@pytest.mark.parametrize(
    "document",
    [
        b"<svg/>",
        b'<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"></svg>',
        b"\xef\xbb\xbf<!-- made here -->\n<svg\n width='4'/>",
        b'<?xml version="1.0"?><!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "x.dtd" '
        b'[<!ENTITY a "b">]>'
        b"<svg:svg xmlns:svg='http://www.w3.org/2000/svg'/>",
    ],
)
def test_a_document_whose_root_is_svg_is_an_svg(tmp_path, document):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(document, "image/svg+xml"), jpeg_part()]))
    assert numbered(saved(files)) == ["1.svg", "1.jpg"]
    assert saved(files)[0].read_bytes() == document


@pytest.mark.parametrize(
    "document",
    [
        b"<html><body><svg/></body></html>",
        b"<svgish>oops",
        b"<!-- <svg -->",
        b"Bad gateway <svg",
    ],
)
def test_a_document_that_only_mentions_svg_is_not_one(tmp_path, document):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(document, "image/svg+xml")]))
    assert saved(files) == ()
    assert [image.position for image in files.unsaved] == [1]


def test_a_raster_called_an_svg_is_saved_as_the_raster_it_is(tmp_path):
    files = RunFiles(tmp_path, None, {})
    png = png_bytes()
    files.save_images(returned_images([blob_part(png, "image/svg+xml"), jpeg_part()]))
    assert numbered(saved(files)) == ["1.png", "2.jpg"]
    assert saved(files)[0].read_bytes() == png


def test_an_svg_after_an_svg_is_not_its_preview(tmp_path):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([svg_part(), blob_part(b"", "image/svg+xml"), jpeg_part()]))
    assert numbered(saved(files)) == ["1.svg", "2.jpg"]
    assert [image.position for image in files.images] == [1, 3]
    assert [image.position for image in files.unsaved] == [2]


@pytest.mark.parametrize(
    "document",
    [
        b"<!-- header --><html><body><!-- icon --><svg/></body></html>",
        b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><svg/></html>',
        b'<svg xmlns="http://www.w3.org/1999/xhtml"/>',
    ],
)
def test_a_document_whose_root_is_something_else_is_not_an_svg(tmp_path, document):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(document, "image/svg+xml")]))
    assert saved(files) == ()


def test_an_svg_may_name_its_namespace_as_it_likes(tmp_path):
    document = b'<my-ns:svg xmlns:my-ns="http://www.w3.org/2000/svg"/>'
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(document, "image/svg+xml")]))
    assert numbered(saved(files)) == ["1.svg"]


def test_an_svg_need_not_be_well_formed_past_its_root(tmp_path):
    files = RunFiles(tmp_path, None, {})
    files.save_images(returned_images([blob_part(b"<svg><g></svg>", "image/svg+xml")]))
    assert numbered(saved(files)) == ["1.svg"]


def test_a_raster_after_an_svg_is_its_preview_whatever_it_is_called(tmp_path):
    files = RunFiles(tmp_path, None, {}, record={"prompt": "a logo"})
    files.save_images(returned_images([svg_part(), blob_part(png_bytes(), "image/svg+xml")]))
    assert numbered(saved(files)) == ["1.svg", "1.png"]
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_what_on_saved_raises_is_for_whoever_passed_it(tmp_path):
    def told(_path: Path) -> None:
        raise LookupError("nowhere to say so")

    files = RunFiles(tmp_path, None, {}, name="tabby", on_saved=told)
    with pytest.raises(LookupError):
        files.save_images(returned_images([jpeg_part(), jpeg_part()]))
    assert [image.path.name for image in files.images] == ["tabby_1.jpg"]
    assert [image.position for image in files.unsaved] == [2]


@pytest.mark.parametrize("encoding", ["x-bad-encoding", "shift_jis"])
def test_an_svg_in_an_encoding_that_cannot_be_read_does_not_stop_the_others(tmp_path, encoding):
    document = f'<?xml version="1.0" encoding="{encoding}"?><svg/>'.encode("ascii")
    files = RunFiles(tmp_path, None, {})
    files.save_images(
        returned_images([image_part(), blob_part(document, "image/svg+xml"), image_part()])
    )
    assert numbered(saved(files)) == ["1.png", "2.png"]
    assert [image.position for image in files.images] == [1, 3]
    assert [image.position for image in files.unsaved] == [2]


@pytest.mark.parametrize("image_format", ["TIFF", "GIF", "BMP"])
def test_any_raster_after_an_svg_is_its_preview_whatever_it_is_called(tmp_path, image_format):
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format=image_format)
    files = RunFiles(tmp_path, None, {}, record={"prompt": "a logo"})
    files.save_images(returned_images([svg_part(), blob_part(buffer.getvalue(), "image/svg+xml")]))
    assert numbered(saved(files)) == ["1.svg", "1.png"]
    assert len(list(tmp_path.glob("*.json"))) == 1
