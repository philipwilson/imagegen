"""ImageRequest: validation against the model table, and the checks on input files."""

import dataclasses
from pathlib import Path

import pytest
from helpers import mask_files
from PIL import Image

from gemini_imagegen import models
from gemini_imagegen.request import ImageRequest, LocalFile, YouTubeVideo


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
    with pytest.raises(ValueError, match="Image size '8K' is not supported"):
        dataclasses.replace(request, model="pro", image_size="8K")


def test_request_is_immutable():
    request = ImageRequest(prompt="a cat")
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.prompt = "a dog"


def test_model_properties():
    request = ImageRequest(prompt="a cat", model="pro")
    assert request.model_id == "gemini-3-pro-image"
    assert request.label == "'pro' (gemini-3-pro-image)"
    assert request.spec.thinking_levels == ("low", "high")


@pytest.mark.parametrize("prompt", ["", "   ", None])
def test_prompt_required_unless_upscaling(prompt):
    with pytest.raises(ValueError, match="A prompt is required"):
        ImageRequest(prompt=prompt)


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model 'nope'"):
        check("a cat", model="nope")


def test_invalid_output_format_raises():
    with pytest.raises(ValueError, match="Invalid output format"):
        check("a cat", output_format="gif")


def test_non_positive_number_raises():
    with pytest.raises(ValueError, match="at least 1"):
        check("a cat", number=0)


@pytest.mark.parametrize("model", ["flash2", "flash-lite", "pro", "nb21"])
def test_8k_rejected_for_models_without_it(model):
    with pytest.raises(ValueError, match="Image size '8K' is not supported"):
        check("a cat", model=model, image_size="8K")


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_panoramic_aspect_ratio_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="Aspect ratio '8:1' is not supported"):
        check("a skyline", model=model, aspect_ratio="8:1")


def test_image_size_rejected_for_flash():
    with pytest.raises(ValueError, match="--image-size is not supported"):
        check("a cat", model="flash", image_size="2K")


def test_invalid_image_size_rejected():
    with pytest.raises(ValueError, match="Image size '16K' is not supported"):
        check("a cat", model="nb3", image_size="16K")


def test_too_many_reference_images_rejected(tmp_path):
    refs = [tmp_path / f"img_{i}.png" for i in range(models.MAX_REFERENCE_IMAGES + 1)]
    with pytest.raises(ValueError, match="at most 14 reference images"):
        check("a cat", images=refs)


@pytest.mark.parametrize("temp", [-0.1, 2.1])
def test_temperature_out_of_range_rejected(temp):
    with pytest.raises(ValueError, match="Temperature must be between"):
        check("a cat", temperature=temp)


def test_thinking_rejected_for_flash():
    with pytest.raises(ValueError, match="--thinking is not supported"):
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
    with pytest.raises(ValueError, match=f"Thinking level '{level}' is not supported"):
        check("a cat", model=model, thinking_level=level)


@pytest.mark.parametrize("model", ["flash", "flash-lite"])
def test_google_search_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="--search is not supported"):
        check("today's weather", model=model, google_search=True)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_transparent_and_svg_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="--transparent is not supported"):
        check("a sticker", model=model, transparent=True)
    with pytest.raises(ValueError, match="--svg is not supported"):
        check("a logo", model=model, svg=True)


def test_svg_rejects_search_and_large_sizes():
    with pytest.raises(ValueError, match="--svg cannot be combined with --search"):
        check("a logo", model="nb3", svg=True, google_search=True)
    with pytest.raises(ValueError, match="Image size '4K' is not supported with --svg"):
        check("a logo", model="nb3", svg=True, image_size="4K")


def test_jpeg_rejected_with_transparent():
    with pytest.raises(ValueError, match="jpeg cannot be combined with --transparent"):
        check("a sticker", model="nb3", output_format="jpeg", transparent=True)


def test_custom_dimensions_rejected_with_aspect_ratio():
    with pytest.raises(ValueError, match="cannot be combined with --aspect"):
        check("a cat", model="nb3", image_size="1024x768", aspect_ratio="4:3")


@pytest.mark.parametrize("size", ["511x1024", "1024x511", "2049x1024", "1024x2049"])
def test_custom_dimensions_out_of_range_rejected(size):
    with pytest.raises(ValueError, match="out of range"):
        check("a cat", model="nb3", image_size=size)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_custom_dimensions_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="Custom dimensions are not supported"):
        check("a cat", model=model, image_size="1024x768")


def test_custom_dimensions_rejected_with_svg():
    with pytest.raises(ValueError, match="'1024x768' is not supported with --svg"):
        check("a logo", model="nb3", svg=True, image_size="1024x768")


def test_mask_requirements(tmp_path):
    base, mask = mask_files(tmp_path)
    with pytest.raises(ValueError, match="Mask not found"):
        check("x", model="nb3", images=[base], mask=tmp_path / "nope.png")
    with pytest.raises(ValueError, match="--mask needs a base image"):
        check("x", model="nb3", mask=mask)
    with pytest.raises(ValueError, match="--mask needs a base image"):
        check("x", model="nb3", images=["https://youtu.be/abc123", base], mask=mask)
    with pytest.raises(ValueError, match="--mask cannot be combined with --upscale"):
        check("", model="nb3", images=[base], mask=mask, upscale=True)
    with pytest.raises(ValueError, match="--mask cannot be combined with --svg"):
        check("x", model="nb3", images=[base], mask=mask, svg=True)


def test_mask_rejects_base_with_transparent_pixels(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 0)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    with pytest.raises(ValueError, match="transparent pixels"):
        check("x", model="nb3", images=[base], mask=mask)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_mask_and_upscale_rejected_for_unsupported_models(tmp_path, model):
    base, mask = mask_files(tmp_path)
    with pytest.raises(ValueError, match="--mask is not supported"):
        check("x", model=model, images=[base], mask=mask)
    with pytest.raises(ValueError, match="--upscale is not supported"):
        check("", model=model, images=[base], upscale=True)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"prompt": "sharpen it"}, "takes no prompt"),
        ({"images": None}, "needs one or more image inputs"),
        ({"images": ["https://youtu.be/abc123"]}, "needs one or more image inputs"),
        ({"image_size": None}, "needs --image-size"),
        ({"image_size": "1K"}, "needs --image-size"),
        ({"image_size": "1024x1024"}, "needs --image-size"),
        ({"aspect_ratio": "16:9"}, "cannot be combined with --aspect"),
        ({"google_search": True}, "cannot be combined with --search"),
        ({"svg": True}, "cannot be combined with --svg"),
        ({"transparent": True}, "cannot be combined with --transparent"),
        ({"number": 2}, "--number must be 1"),
    ],
)
def test_upscale_invalid_combinations_rejected(tmp_path, kwargs, message):
    ref = tmp_path / "a.png"
    Image.new("RGB", (4, 4), "green").save(ref)
    args = {"prompt": "", "model": "nb3", "images": [ref], "upscale": True, "image_size": "2K"}
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        check(**args)


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_video_rejected_for_unsupported_models(tmp_path, model):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    with pytest.raises(ValueError, match="Video inputs are not supported"):
        check("a poster", model=model, images=[clip])
    with pytest.raises(ValueError, match="Video inputs are not supported"):
        check("a poster", model=model, images=["https://youtu.be/abc123"])


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/cat.png",
        "https://notyoutube.com/watch?v=a",
        "https://youtube.com.evil.test/a",
    ],
)
def test_non_youtube_url_rejected(url):
    with pytest.raises(ValueError, match="Only YouTube URLs are accepted"):
        check("a poster", model="nb3", images=[url])


@pytest.mark.parametrize(
    ("name", "message"), [("gone.mp4", "Video not found"), ("gone.pdf", "PDF not found")]
)
def test_missing_video_or_pdf_named_correctly(tmp_path, name, message):
    with pytest.raises(ValueError, match=message):
        check("a poster", model="nb3", images=[tmp_path / name])


def test_building_a_request_reads_nothing_from_disk(tmp_path):
    request = ImageRequest(
        "add a balloon", model="nb3", images=[tmp_path / "gone.jpg"], mask=tmp_path / "gone.png"
    )  # no file exists, and none is needed
    with pytest.raises(ValueError, match="Image not found"):
        request.check_files()


def test_inputs_are_classified_by_name():
    url = "https://youtu.be/abc123"
    request = ImageRequest("a poster", images=["a.png", Path("b.pdf"), "c.mov", url])
    assert request.images == ("a.png", Path("b.pdf"), "c.mov", url)
    assert request.inputs == (
        LocalFile(Path("a.png"), "image", None),
        LocalFile(Path("b.pdf"), "pdf", "application/pdf"),
        LocalFile(Path("c.mov"), "video", "video/quicktime"),
        YouTubeVideo(url),
    )
    assert ImageRequest("a cat", images=None).inputs == ()


def test_metadata_lists_only_the_options_in_use(tmp_path):
    assert ImageRequest("a cat").metadata() == {
        "prompt": "a cat",
        "model": "gemini-nano-banana-3",
        "aspect_ratio": "1:1",
    }
    base, mask = mask_files(tmp_path)
    request = ImageRequest("add a balloon", images=[base], mask=mask, transparent=True)
    assert request.metadata() == {
        "prompt": "add a balloon",
        "model": "gemini-nano-banana-3",
        "background": "transparent",
        "mask_edit": "true",
    }
