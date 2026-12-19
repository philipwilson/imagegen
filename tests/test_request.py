"""ImageRequest: validation against the model table, and the checks on input files."""

import dataclasses
from pathlib import Path

import pytest
from PIL import Image

from gemini_imagegen import RequestError, models
from gemini_imagegen.request import ImageRequest, LocalFile, YouTubeVideo
from helpers import mask_files


def check(*args, **kwargs):
    """Run the two checks generate() makes before it creates a client."""
    request = ImageRequest(*args, **kwargs)
    request.check_files()
    return request


def test_aspect_ratio_defaults_to_square():
    request = ImageRequest(prompt="a cat")
    assert request.aspect_ratio is None
    assert request.effective_aspect_ratio == "1:1"


def test_thinking_level_is_lower_cased():
    request = ImageRequest(prompt="a cat", model="nb21", thinking_level="HIGH")
    assert request.thinking_level == "high"


def test_custom_dimensions_leave_the_aspect_ratio_to_the_api():
    request = ImageRequest(prompt="a cat", model="nb3", image_size="1280x720")
    assert request.effective_aspect_ratio is None


def test_a_changed_copy_is_checked_again():
    request = ImageRequest(prompt="a cat", model="nb3")
    assert dataclasses.replace(request, image_size="1280x720").effective_aspect_ratio is None
    with pytest.raises(RequestError, match="Image size '8K' is not supported"):
        dataclasses.replace(request, model="pro", image_size="8K")


def test_request_is_immutable():
    request = ImageRequest(prompt="a cat")
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.prompt = "a dog"  # type: ignore[misc]


def test_model_properties():
    request = ImageRequest(prompt="a cat", model="pro")
    assert request.model_id == "gemini-3-pro-image"
    assert request.label == "'pro' (gemini-3-pro-image)"
    assert request.spec.thinking_levels == ("low", "high")


@pytest.mark.parametrize("kwargs", [{}, {"prompt": ""}, {"prompt": "   "}])
def test_prompt_required_unless_upscaling(kwargs):
    with pytest.raises(RequestError, match="A prompt is required"):
        ImageRequest(**kwargs)


def test_upscale_request_names_no_prompt():
    request = ImageRequest(inputs=["photo.jpg"], upscale=True, image_size="4K")
    assert request.prompt == ""
    assert "prompt" not in request.metadata()


def test_choices_are_listed_in_plain_words():
    with pytest.raises(RequestError, match=r"Choose from: png, webp, jpeg$"):
        ImageRequest("a cat", output_format="gif")
    with pytest.raises(RequestError, match=r"Choose from: low, high$"):
        ImageRequest("a cat", model="pro", thinking_level="medium")


def test_unknown_model_raises():
    with pytest.raises(RequestError, match="Unknown model 'nope'"):
        check("a cat", model="nope")


def test_invalid_output_format_raises():
    with pytest.raises(RequestError, match="Unknown output format 'gif'"):
        check("a cat", output_format="gif")


def test_non_positive_number_raises():
    with pytest.raises(RequestError, match="at least 1"):
        check("a cat", number=0)


@pytest.mark.parametrize("model", ["flash2", "flash-lite", "pro", "nb21"])
def test_8k_rejected_for_models_without_it(model):
    with pytest.raises(RequestError, match="Image size '8K' is not supported"):
        check("a cat", model=model, image_size="8K")


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_panoramic_aspect_ratio_rejected_for_unsupported_models(model):
    with pytest.raises(RequestError, match="Aspect ratio '8:1' is not supported"):
        check("a skyline", model=model, aspect_ratio="8:1")


def test_image_size_rejected_for_flash():
    with pytest.raises(RequestError, match="Image sizes are not supported"):
        check("a cat", model="flash", image_size="2K")


def test_invalid_image_size_rejected():
    with pytest.raises(RequestError, match="Image size '16K' is not supported"):
        check("a cat", model="nb3", image_size="16K")


def test_too_many_inputs_rejected(tmp_path):
    refs = [tmp_path / f"img_{i}.png" for i in range(models.MAX_INPUTS + 1)]
    with pytest.raises(RequestError, match="At most 14 inputs are accepted, not 15"):
        check("a cat", inputs=refs)


@pytest.mark.parametrize("temp", [-0.1, 2.1])
def test_temperature_out_of_range_rejected(temp):
    with pytest.raises(RequestError, match="Temperature must be between"):
        check("a cat", temperature=temp)


def test_thinking_rejected_for_flash():
    with pytest.raises(RequestError, match="Thinking levels are not supported"):
        check("a cat", model="flash", thinking_level="high")


@pytest.mark.parametrize(
    ("model", "level"),
    [
        ("nb21", "low"),
        ("nb3", "low"),
        ("pro", "minimal"),
        ("pro", "medium"),
        ("flash2", "medium"),
        ("flash-lite", "low"),
    ],
)
def test_unsupported_thinking_level_rejected(model, level):
    with pytest.raises(RequestError, match=f"Thinking level '{level}' is not supported"):
        check("a cat", model=model, thinking_level=level)


@pytest.mark.parametrize("model", ["flash", "flash-lite"])
def test_google_search_rejected_for_unsupported_models(model):
    with pytest.raises(RequestError, match="Google Search grounding is not supported"):
        check("today's weather", model=model, google_search=True)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_transparent_and_svg_rejected_for_unsupported_models(model):
    with pytest.raises(RequestError, match="Transparent backgrounds are not supported"):
        check("a sticker", model=model, transparent=True)
    with pytest.raises(RequestError, match="SVG output is not supported"):
        check("a logo", model=model, svg=True)


def test_svg_rejects_search_and_large_sizes():
    with pytest.raises(RequestError, match="SVG output cannot be combined with Google Search"):
        check("a logo", model="nb3", svg=True, google_search=True)
    with pytest.raises(RequestError, match="Image size '4K' is not supported with SVG output"):
        check("a logo", model="nb3", svg=True, image_size="4K")


def test_jpeg_rejected_with_transparent():
    with pytest.raises(
        RequestError, match="JPEG output cannot be combined with a transparent background"
    ):
        check("a sticker", model="nb3", output_format="jpeg", transparent=True)


def test_custom_dimensions_rejected_with_aspect_ratio():
    with pytest.raises(RequestError, match="cannot be combined with an aspect ratio"):
        check("a cat", model="nb3", image_size="1024x768", aspect_ratio="4:3")


@pytest.mark.parametrize("size", ["511x1024", "1024x511", "2049x1024", "1024x2049"])
def test_custom_dimensions_out_of_range_rejected(size):
    with pytest.raises(RequestError, match="out of range"):
        check("a cat", model="nb3", image_size=size)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_custom_dimensions_rejected_for_unsupported_models(model):
    with pytest.raises(RequestError, match="Custom dimensions are not supported"):
        check("a cat", model=model, image_size="1024x768")


def test_custom_dimensions_rejected_with_svg():
    with pytest.raises(RequestError, match="'1024x768' is not supported with SVG output"):
        check("a logo", model="nb3", svg=True, image_size="1024x768")


def test_mask_requirements(tmp_path):
    base, mask = mask_files(tmp_path)
    with pytest.raises(RequestError, match="Mask not found"):
        check("x", model="nb3", inputs=[base], mask=tmp_path / "nope.png")
    with pytest.raises(RequestError, match="Mask editing needs an image"):
        check("x", model="nb3", mask=mask)
    with pytest.raises(RequestError, match="Mask editing needs an image"):
        check("x", model="nb3", inputs=["https://youtu.be/abc123", base], mask=mask)
    with pytest.raises(RequestError, match="Mask editing cannot be combined with upscaling"):
        check("", model="nb3", inputs=[base], mask=mask, upscale=True)
    with pytest.raises(RequestError, match="Mask editing cannot be combined with SVG output"):
        check("x", model="nb3", inputs=[base], mask=mask, svg=True)


def test_mask_rejects_base_with_transparent_pixels(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 0)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    with pytest.raises(RequestError, match="transparent pixels"):
        check("x", model="nb3", inputs=[base], mask=mask)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_mask_and_upscale_rejected_for_unsupported_models(tmp_path, model):
    base, mask = mask_files(tmp_path)
    with pytest.raises(RequestError, match="Mask editing is not supported"):
        check("x", model=model, inputs=[base], mask=mask)
    with pytest.raises(RequestError, match="Upscaling is not supported"):
        check("", model=model, inputs=[base], upscale=True)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"prompt": "sharpen it"}, "takes no prompt"),
        ({"inputs": []}, "needs one or more image inputs"),
        ({"inputs": ["https://youtu.be/abc123"]}, "needs one or more image inputs"),
        ({"image_size": None}, "needs an image size"),
        ({"image_size": "1K"}, "needs an image size"),
        ({"image_size": "1024x1024"}, "needs an image size"),
        ({"aspect_ratio": "16:9"}, "cannot be combined with an aspect ratio"),
        ({"google_search": True}, "cannot be combined with Google Search"),
        ({"svg": True}, "cannot be combined with SVG output"),
        ({"transparent": True}, "cannot be combined with a transparent background"),
        ({"number": 2}, "number must be 1"),
    ],
)
def test_upscale_invalid_combinations_rejected(tmp_path, kwargs, message):
    ref = tmp_path / "a.png"
    Image.new("RGB", (4, 4), "green").save(ref)
    args = {"prompt": "", "model": "nb3", "inputs": [ref], "upscale": True, "image_size": "2K"}
    args.update(kwargs)
    with pytest.raises(RequestError, match=message):
        check(**args)


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_video_rejected_for_unsupported_models(tmp_path, model):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    with pytest.raises(RequestError, match="Video inputs are not supported"):
        check("a poster", model=model, inputs=[clip])
    with pytest.raises(RequestError, match="Video inputs are not supported"):
        check("a poster", model=model, inputs=["https://youtu.be/abc123"])


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/cat.png",
        "https://notyoutube.com/watch?v=a",
        "https://youtube.com.evil.test/a",
    ],
)
def test_non_youtube_url_rejected(url):
    with pytest.raises(RequestError, match="Only YouTube URLs are accepted"):
        check("a poster", model="nb3", inputs=[url])


@pytest.mark.parametrize(
    ("name", "message"), [("gone.mp4", "Video not found"), ("gone.pdf", "PDF not found")]
)
def test_missing_video_or_pdf_named_correctly(tmp_path, name, message):
    with pytest.raises(RequestError, match=message):
        check("a poster", model="nb3", inputs=[tmp_path / name])


def test_building_a_request_reads_nothing_from_disk(tmp_path):
    request = ImageRequest(
        "add a balloon", model="nb3", inputs=[tmp_path / "gone.jpg"], mask=tmp_path / "gone.png"
    )  # no file exists, and none is needed
    with pytest.raises(RequestError, match="Image not found"):
        request.check_files()


def test_inputs_are_classified_by_name():
    url = "https://youtu.be/abc123"
    request = ImageRequest("a poster", inputs=["a.png", Path("b.PDF"), "c.MOV", url])
    assert request.inputs == ("a.png", Path("b.PDF"), "c.MOV", url)
    assert request.parsed_inputs == (
        LocalFile(Path("a.png"), "image", None),
        LocalFile(Path("b.PDF"), "pdf", "application/pdf"),
        LocalFile(Path("c.MOV"), "video", "video/quicktime"),
        YouTubeVideo(url),
    )
    assert ImageRequest("a cat").parsed_inputs == ()


@pytest.mark.parametrize("name", ["no_extension", "notes.txt", "photo.heic", "clip.unknown"])
def test_any_other_name_is_taken_for_an_image(name):
    assert ImageRequest("a cat", inputs=[name]).parsed_inputs == (
        LocalFile(Path(name), "image", None),
    )


def test_inputs_may_be_any_iterable():
    request = ImageRequest("a cat", inputs=iter(["a.png", "b.png"]))
    assert request.inputs == ("a.png", "b.png")
    assert len(request.parsed_inputs) == 2


def test_custom_dimensions_are_ascii_digits():
    assert ImageRequest("a cat", image_size="1024x768").custom_dimensions == (1024, 768)
    with pytest.raises(RequestError, match="is not supported"):
        # Arabic-Indic digits, which int() would read as 1024 and 768.
        ImageRequest("a cat", image_size="\u0661\u0660\u0662\u0664x\u0667\u0666\u0668")


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abc123",
        "https://www.youtube.com/shorts/abc123",
        "https://youtube.com/live/abc123",
        "https://music.youtube.com/watch?v=abc123",
        "HTTPS://WWW.YOUTUBE.COM/watch?v=abc123",
        "https://youtu.be/abc123",
    ],
)
def test_youtube_url_forms_accepted(url):
    assert ImageRequest("a poster", inputs=[url]).parsed_inputs == (YouTubeVideo(url),)


def test_request_errors_are_value_errors():
    with pytest.raises(ValueError, match="Unknown model"):
        ImageRequest("a cat", model="nope")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"inputs": "photo.jpg"}, "inputs must be a list"),
        ({"inputs": Path("photo.jpg")}, "inputs must be a list"),
        ({"inputs": None}, "inputs must be a list"),
        ({"inputs": [3]}, "An input must be a path or a URL, not int"),
        ({"mask": 3}, "An input must be a path or a URL, not int"),
        ({"number": 1.5}, "number must be a whole number"),
        ({"number": "2"}, "number must be a whole number"),
        ({"number": True}, "number must be a whole number"),
        ({"temperature": "hot"}, "temperature must be a number"),
        ({"temperature": True}, "temperature must be a number"),
        ({"thinking_level": 3}, "thinking_level must be a string, not int"),
        ({"model": []}, "model must be a string, not list"),
        ({"image_size": 1024}, "image_size must be a string, not int"),
        ({"prompt": 7}, "prompt must be a string, not int"),
        ({"prompt": None}, "prompt must be a string, not NoneType"),
        ({"model": None}, "model must be a string, not NoneType"),
    ],
)
def test_wrongly_typed_option_is_a_request_error(kwargs, message):
    with pytest.raises(RequestError, match=message):
        ImageRequest(**{"prompt": "a cat", **kwargs})


@pytest.mark.parametrize("size", ["512x512", "2048x2048"])
def test_custom_dimensions_range_is_inclusive(size):
    assert ImageRequest("a cat", image_size=size).custom_dimensions is not None


# --- check_files ---


def test_file_that_is_not_an_image_rejected(tmp_path):
    fake = tmp_path / "notes.txt"
    fake.write_text("not a picture")
    with pytest.raises(RequestError, match=r"notes.txt as an image. Inputs are images, PDFs"):
        check("a cat", inputs=[fake])


def test_directory_is_not_an_input(tmp_path):
    with pytest.raises(RequestError, match="Image not found"):
        check("a cat", inputs=[tmp_path])


def test_image_too_large_to_open_rejected(tmp_path, monkeypatch):
    big = tmp_path / "big.png"
    Image.new("RGB", (8, 8), "green").save(big)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(RequestError, match="Cannot read image"):
        check("a cat", inputs=[big])


def test_unreadable_mask_is_named(tmp_path):
    base, mask = mask_files(tmp_path)
    mask.write_text("not a picture")
    with pytest.raises(RequestError, match=r"Cannot read mask .*mask\.png"):
        check("add a balloon", inputs=[base], mask=mask)


def test_mask_size_is_compared_after_exif_rotation(tmp_path):
    base = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 8x4, displayed 4x8
    Image.new("RGB", (8, 4), "blue").save(base, exif=exif)
    mask = tmp_path / "mask.png"
    Image.new("L", (4, 8), 255).save(mask)
    check("add a balloon", inputs=[base], mask=mask)


def test_mask_accepts_an_opaque_rgba_base_and_transparent_output(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 255)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    check("x", inputs=[base], mask=mask, transparent=True)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mask_format": "JPEG"}, "must be a PNG file"),
        ({"mask_size": (8, 4)}, "they must match exactly"),
        ({"white": False}, "no white pixels"),
    ],
)
def test_mask_that_does_not_fit_its_base_image_rejected(tmp_path, kwargs, message):
    base, mask = mask_files(tmp_path, **kwargs)
    with pytest.raises(RequestError, match=message):
        check("add a balloon", inputs=[base], mask=mask)


def test_metadata_lists_only_the_options_in_use(tmp_path):
    assert ImageRequest("a cat").metadata() == {
        "prompt": "a cat",
        "model": "gemini-nano-banana-3",
        "aspect_ratio": "1:1",
    }
    base, mask = mask_files(tmp_path)
    request = ImageRequest("add a balloon", inputs=[base], mask=mask, transparent=True)
    assert request.metadata() == {
        "prompt": "add a balloon",
        "model": "gemini-nano-banana-3",
        "background": "transparent",
        "mask_edit": "true",
    }
