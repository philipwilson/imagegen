"""Tests of the requests and their validation."""

import dataclasses
import inspect
from pathlib import Path
from typing import Any, get_type_hints

import pytest

from gemini_imagegen import ImageOptions, ImageRequest, RequestError, UpscaleRequest, models
from gemini_imagegen.inputs import ImageFile, PdfFile, VideoFile, YouTubeVideo
from gemini_imagegen.request import CONFLICTS
from tests.helpers import mask_files


def test_aspect_ratio_defaults_to_square():
    request = ImageRequest(prompt="a cat")
    assert request.aspect_ratio is None
    assert request.effective_aspect_ratio == "1:1"


@pytest.mark.parametrize(("given", "stored"), [("4k", "4K"), ("1280X720", "1280x720")])
def test_image_size_is_stored_in_one_case(given, stored):
    assert ImageRequest("a cat", image_size=given).image_size == stored


@pytest.mark.parametrize("item", [ImageFile, PdfFile, lambda path: VideoFile(path, "video/mp4")])
def test_a_classified_input_built_by_hand_needs_a_path(item):
    with pytest.raises(RequestError, match="takes a Path, not str"):
        item("cat.png")
    with pytest.raises(RequestError, match="takes a URL, not int"):
        YouTubeVideo(3)  # type: ignore[arg-type]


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
    assert request.spec.thinking_levels == ("low", "high")


@pytest.mark.parametrize("prompt", ["", "   "])
def test_a_prompt_is_required(prompt):
    with pytest.raises(RequestError, match="A prompt is required"):
        ImageRequest(prompt)


def test_choices_are_listed_in_plain_words():
    with pytest.raises(RequestError, match=r"Choose from: png, webp, jpeg$"):
        ImageRequest("a cat", output_format="gif")
    with pytest.raises(RequestError, match=r"Choose from: low, high$"):
        ImageRequest("a cat", model="pro", thinking_level="medium")


def test_unknown_model_raises():
    with pytest.raises(RequestError, match="Unknown model 'nope'"):
        ImageRequest("a cat", model="nope")


def test_invalid_output_format_raises():
    with pytest.raises(RequestError, match="Unknown output format 'gif'"):
        ImageRequest("a cat", output_format="gif")


@pytest.mark.parametrize("model", ["flash-lite", "pro", "nb21"])
def test_8k_rejected_for_models_without_it(model):
    with pytest.raises(RequestError, match="Image size '8K' is not supported"):
        ImageRequest("a cat", model=model, image_size="8K")


def test_panoramic_aspect_ratio_rejected_for_pro():
    with pytest.raises(RequestError, match="Aspect ratio '8:1' is not supported"):
        ImageRequest("a skyline", model="pro", aspect_ratio="8:1")


def test_invalid_image_size_rejected():
    message = "Image size '16K' is not supported.* Choose from: 1K, 2K, 4K, 8K, or WIDTHxHEIGHT"
    with pytest.raises(RequestError, match=message):
        ImageRequest("a cat", model="nb3", image_size="16K")
    with pytest.raises(RequestError, match=r"Choose from: 1K, 2K, 4K$"):
        ImageRequest("a cat", model="pro", image_size="16K")


def test_the_number_of_inputs_is_left_to_the_api(tmp_path):
    # Google's docs say 14 at most, but the API accepted 15 (December 2026).
    refs = [tmp_path / f"img_{i}.png" for i in range(15)]
    assert len(ImageRequest("a cat", inputs=refs).inputs) == 15


def test_with_no_output_format_images_are_kept_as_the_model_returns_them():
    assert ImageRequest("a cat").output_format is None
    assert ImageRequest("a cat", transparent=True).output_format is None


def test_an_absurdly_long_size_is_a_request_error():
    with pytest.raises(RequestError, match="is not supported"):
        ImageRequest("a cat", image_size="1" * 5000 + "x1")


def test_the_options_are_the_requests_fields_other_than_its_prompt():
    # ImageOptions has the types that are accepted, and the fields those that are stored.
    # They differ only for inputs and mask.
    stored = get_type_hints(ImageRequest)
    del stored["prompt"]
    accepted = get_type_hints(ImageOptions)
    assert list(accepted) == list(stored)
    assert {name for name in stored if accepted[name] != stored[name]} == {"inputs", "mask"}


def test_the_options_are_the_keywords_the_request_takes():
    # The signature repeats ImageOptions, so check that they agree.
    taken = get_type_hints(ImageRequest.__init__)
    del taken["prompt"], taken["return"]
    assert taken == get_type_hints(ImageOptions)
    assert list(taken) == list(get_type_hints(ImageOptions))
    keywords = inspect.signature(ImageRequest).parameters
    assert all(keywords[name].kind is inspect.Parameter.KEYWORD_ONLY for name in taken)


def test_an_option_that_is_not_a_field_is_refused_as_python_refuses_a_keyword():
    with pytest.raises(TypeError, match="unexpected keyword argument 'aspect'"):
        ImageRequest("a cat", aspect="16:9")  # type: ignore[call-arg]


def test_a_request_can_be_copied_with_one_option_changed():
    request = ImageRequest("a cat", inputs=["a.png"], mask="m.png", image_size="4k")
    assert dataclasses.replace(request, temperature=0.5) == ImageRequest(
        "a cat", inputs=["a.png"], mask="m.png", image_size="4K", temperature=0.5
    )


@pytest.mark.parametrize(
    ("option", "given", "stored"),
    [
        ("model", "NB21", "nb21"),
        ("output_format", "PNG", "png"),
        ("thinking_level", "High", "high"),
    ],
)
def test_a_named_value_is_stored_in_lower_case(option, given, stored):
    assert getattr(ImageRequest("a cat", **{option: given}), option) == stored


@pytest.mark.parametrize(
    ("option", "given"),
    [
        ("model", "Nope"),
        ("output_format", "Nope"),
        ("thinking_level", "Nope"),
        ("image_size", "Nope"),
    ],
)
def test_a_message_quotes_a_value_as_it_was_given(option, given):
    with pytest.raises(RequestError, match="'Nope'"):
        ImageRequest("a cat", **{option: given})


def test_a_video_built_by_hand_needs_a_video_mime_type():
    with pytest.raises(RequestError, match="VideoFile takes a video MIME type, not 'text/plain'"):
        VideoFile(Path("clip.mp4"), "text/plain")


def test_a_youtube_video_built_by_hand_needs_a_youtube_url():
    with pytest.raises(RequestError, match="Not a YouTube URL: ftp://nope"):
        YouTubeVideo("ftp://nope")


def test_custom_dimensions_are_stored_without_leading_zeros():
    assert ImageRequest("a cat", image_size="0640X0512").image_size == "640x512"


def test_a_video_built_by_hand_needs_a_mime_type_in_words():
    with pytest.raises(RequestError, match="VideoFile takes a MIME type, not int"):
        VideoFile(Path("clip.mp4"), 5)  # type: ignore[arg-type]


@pytest.mark.parametrize("temp", models.TEMPERATURE_RANGE)
def test_both_ends_of_the_temperature_range_are_accepted(temp):
    assert ImageRequest("a cat", temperature=temp).temperature == temp


def test_an_empty_input_is_refused_not_taken_for_the_working_directory():
    with pytest.raises(RequestError, match="not an empty string"):
        ImageRequest("a cat", inputs=[""])


@pytest.mark.parametrize("temp", [-0.1, 2.1])
def test_temperature_out_of_range_rejected(temp):
    with pytest.raises(RequestError, match="Temperature must be between"):
        ImageRequest("a cat", temperature=temp)


@pytest.mark.parametrize(
    ("model", "level"),
    [
        ("nb21", "low"),
        ("nb3", "low"),
        ("pro", "minimal"),
        ("pro", "medium"),
        ("flash-lite", "medium"),
        ("flash-lite", "low"),
    ],
)
def test_unsupported_thinking_level_rejected(model, level):
    with pytest.raises(RequestError, match=f"Thinking level '{level}' is not supported"):
        ImageRequest("a cat", model=model, thinking_level=level)


def test_google_search_rejected_for_flash_lite():
    with pytest.raises(RequestError, match="Google Search grounding is not supported"):
        ImageRequest("today's weather", model="flash-lite", google_search=True)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_transparent_and_svg_rejected_for_unsupported_models(model):
    with pytest.raises(RequestError, match="Transparent backgrounds are not supported"):
        ImageRequest("a sticker", model=model, transparent=True)
    with pytest.raises(RequestError, match="SVG output is not supported"):
        ImageRequest("a logo", model=model, svg=True)


def test_svg_rejects_search_and_8k():
    with pytest.raises(RequestError, match="SVG output cannot be combined with Google Search"):
        ImageRequest("a logo", model="nb3", svg=True, google_search=True)
    with pytest.raises(RequestError, match="Image size '8K' is not supported with SVG output"):
        ImageRequest("a logo", model="nb3", svg=True, image_size="8k")


def test_jpeg_rejected_with_transparent():
    with pytest.raises(
        RequestError, match="'jpeg' cannot be combined with a transparent background"
    ):
        ImageRequest("a sticker", model="nb3", output_format="jpeg", transparent=True)


def test_custom_dimensions_rejected_with_aspect_ratio():
    with pytest.raises(RequestError, match="cannot be combined with an aspect ratio"):
        ImageRequest("a cat", model="nb3", image_size="1024x768", aspect_ratio="4:3")


@pytest.mark.parametrize("size", ["511x1024", "1024x511", "2049x1024", "1024x2049"])
def test_custom_dimensions_out_of_range_rejected(size):
    with pytest.raises(RequestError, match="out of range"):
        ImageRequest("a cat", model="nb3", image_size=size)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_custom_dimensions_rejected_for_unsupported_models(model):
    with pytest.raises(RequestError, match="Custom dimensions are not supported"):
        ImageRequest("a cat", model=model, image_size="1024x768")


@pytest.mark.parametrize("size", ["1K", "4K", "1024x768"])
def test_svg_takes_every_size_the_api_was_seen_to_take(size):
    assert ImageRequest("a logo", model="nb3", svg=True, image_size=size).image_size == size


def test_mask_requirements(tmp_path):
    base, mask = mask_files(tmp_path)
    with pytest.raises(RequestError, match="Mask editing needs an image"):
        ImageRequest("x", model="nb3", mask=mask)
    with pytest.raises(RequestError, match="Mask editing needs an image"):
        ImageRequest("x", model="nb3", inputs=["https://youtu.be/abc123", base], mask=mask)
    with pytest.raises(RequestError, match="Mask editing cannot be combined with SVG output"):
        ImageRequest("x", model="nb3", inputs=[base], mask=mask, svg=True)


@pytest.mark.parametrize("model", [m for m in models.MODEL_SPECS if m != "nb3"])
def test_mask_and_upscale_rejected_for_unsupported_models(tmp_path, model):
    base, mask = mask_files(tmp_path)
    with pytest.raises(RequestError, match="Mask editing is not supported"):
        ImageRequest("x", model=model, inputs=[base], mask=mask)
    with pytest.raises(RequestError, match="Upscaling is not supported"):
        UpscaleRequest([base], "4K", model=model)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"inputs": []}, "needs one or more image inputs"),
        ({"inputs": ["https://youtu.be/abc123"]}, "needs one or more image inputs"),
        ({"inputs": ["a.png", "b.pdf"]}, "needs one or more image inputs"),
        ({"inputs": "a.png"}, "inputs must be a list"),
        ({"image_size": None}, "needs an image size. Choose from: 2K, 4K, 8K"),
        ({"image_size": "1K"}, "'1K' is not supported for upscaling. Choose from: 2K, 4K, 8K"),
        ({"image_size": "1024x1024"}, "'1024x1024' is not supported for upscaling"),
        ({"temperature": 9}, "Temperature must be between"),
        ({"thinking_level": "low"}, "Thinking level 'low' is not supported"),
        ({"output_format": "gif"}, "Unknown output format"),
    ],
)
def test_an_unusable_upscale_is_an_error(options, message):
    with pytest.raises(RequestError, match=message) as raised:
        UpscaleRequest(**{"inputs": ["a.png"], "image_size": "2K", **options})
    assert set(options) <= set(raised.value.options)


def test_an_upscale_is_stored_in_one_form_however_it_was_given():
    request = UpscaleRequest(iter(["a.png"]), "4k", model="NB3", output_format="PNG")
    assert request == UpscaleRequest([ImageFile(Path("a.png"))], "4K", output_format="png")
    assert dataclasses.replace(request, image_size="8K").image_size == "8K"


@pytest.mark.parametrize("field", dataclasses.fields(UpscaleRequest), ids=lambda field: field.name)
def test_every_field_of_an_upscale_is_checked_for_its_type(field):
    options: dict[str, Any] = {"inputs": ["a.png"], "image_size": "4K", field.name: object()}
    with pytest.raises(RequestError):
        UpscaleRequest(**options)


# --- options that cannot be combined ---

# For each option of a conflict, a value that conflicts and is valid otherwise.
CONFLICTING: dict[tuple[str, str], dict[str, Any]] = {
    ("image_size", "aspect_ratio"): {"image_size": "1024x768", "aspect_ratio": "4:3"},
    ("output_format", "transparent"): {"output_format": "jpeg", "transparent": True},
    ("svg", "google_search"): {"svg": True, "google_search": True},
    ("image_size", "svg"): {"image_size": "8K", "svg": True},
    ("mask", "svg"): {"mask": "m.png", "svg": True},
}


@pytest.mark.parametrize("conflict", CONFLICTS, ids=lambda conflict: "-".join(conflict.options))
def test_each_conflict_is_between_two_options_that_work_alone(conflict):
    values: dict[str, Any] = CONFLICTING[conflict.options]
    for name in conflict.options:
        ImageRequest("a cat", inputs=["a.png"], **{name: values[name]})
        # An option that is not set has no conflict, however that is written.
        assert not conflict.applies({**values, name: None})
    with pytest.raises(RequestError, match="with") as raised:
        ImageRequest("a cat", inputs=["a.png"], **values)
    assert raised.value.options == conflict.options
    assert set(conflict.gives_way) <= set(conflict.options)
    assert set(conflict.only) <= set(conflict.options)


def test_a_conflict_is_found_between_values_as_they_were_typed():
    # settings.py looks for conflicts before the values are checked and normalised.
    def found(**values: object) -> list[tuple[str, str]]:
        return [conflict.options for conflict in CONFLICTS if conflict.applies(values)]

    assert found(image_size="01024X768", aspect_ratio=43) == [("image_size", "aspect_ratio")]
    assert found(output_format="JPEG", transparent=True) == [("output_format", "transparent")]
    assert found(image_size=["8K"], svg=True) == []


def test_video_rejected_for_pro(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    with pytest.raises(RequestError, match="Video inputs are not supported"):
        ImageRequest("a poster", model="pro", inputs=[clip])
    with pytest.raises(RequestError, match="Video inputs are not supported"):
        ImageRequest("a poster", model="pro", inputs=["https://youtu.be/abc123"])


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/cat.png",
        "https://notyoutube.com/watch?v=a",
        "https://youtube.com.evil.test/a",
        "gs://bucket/cat.png",
        "file:///tmp/cat.png",
    ],
)
def test_url_that_is_not_youtube_rejected(url):
    with pytest.raises(RequestError, match="Only YouTube URLs are accepted"):
        ImageRequest("a poster", model="nb3", inputs=[url])


def test_a_windows_drive_is_not_a_url():
    assert ImageRequest("a cat", inputs=["C:/photos/cat.png"]).inputs == (
        ImageFile(Path("C:/photos/cat.png")),
    )


def test_building_a_request_reads_nothing_from_disk(tmp_path):
    ImageRequest(
        "add a balloon", model="nb3", inputs=[tmp_path / "gone.jpg"], mask=tmp_path / "gone.png"
    )  # no file exists, and none is needed


def test_inputs_are_classified_by_name():
    url = "https://youtu.be/abc123"
    request = ImageRequest("a poster", inputs=["a.png", Path("b.PDF"), "c.MOV", url])
    assert request.inputs == (
        ImageFile(Path("a.png")),
        PdfFile(Path("b.PDF")),
        VideoFile(Path("c.MOV"), "video/quicktime"),
        YouTubeVideo(url),
    )
    assert ImageRequest("a cat").inputs == ()


@pytest.mark.parametrize("name", ["no_extension", "notes.txt", "photo.heic", "clip.unknown"])
def test_any_other_name_is_taken_for_an_image(name):
    assert ImageRequest("a cat", inputs=[name]).inputs == (ImageFile(Path(name)),)


def test_inputs_may_be_any_iterable():
    request = ImageRequest("a cat", inputs=iter(["a.png", "b.png"]))
    assert request.inputs == (ImageFile(Path("a.png")), ImageFile(Path("b.png")))


def test_inputs_and_mask_are_stored_in_one_form_however_they_were_given():
    as_text = ImageRequest("add a balloon", inputs=["a.png"], mask="sky.png")
    as_paths = ImageRequest("add a balloon", inputs=[Path("a.png")], mask=Path("sky.png"))
    as_inputs = ImageRequest("add a balloon", inputs=as_text.inputs, mask="sky.png")
    assert as_text == as_paths == as_inputs
    assert as_text.mask == Path("sky.png")


@pytest.mark.parametrize("field", dataclasses.fields(ImageRequest), ids=lambda field: field.name)
def test_every_field_is_checked_for_its_type(field):
    # This fails for a new field whose type is not checked.
    options: dict[str, Any] = {"prompt": "a cat", field.name: object()}
    with pytest.raises(RequestError):
        ImageRequest(**options)


def test_custom_dimensions_are_ascii_digits():
    assert ImageRequest("a cat", image_size="1024x768").image_size == "1024x768"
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
    assert ImageRequest("a poster", inputs=[url]).inputs == (YouTubeVideo(url),)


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
        ({"mask": 3}, "mask must be a path, not int"),
        ({"temperature": "hot"}, "temperature must be a number"),
        ({"temperature": True}, "temperature must be a number"),
        ({"svg": "no"}, "svg must be True or False, not str"),
        ({"google_search": 1}, "google_search must be True or False, not int"),
        ({"transparent": None}, "transparent must be True or False, not NoneType"),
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
    assert ImageRequest("a cat", image_size=size).image_size == size


# --- the options that an error names ---


@pytest.mark.parametrize(
    ("options", "at_fault"),
    [
        ({"model": "nope"}, ("model",)),
        ({"aspect_ratio": "7:3"}, ("aspect_ratio", "model")),
        ({"image_size": "1280x720", "aspect_ratio": "16:9"}, ("image_size", "aspect_ratio")),
        ({"transparent": True, "output_format": "jpeg"}, ("output_format", "transparent")),
        ({"inputs": [""]}, ("inputs",)),
        ({"temperature": 9.0}, ("temperature",)),
        ({"google_search": "yes"}, ("google_search",)),
    ],
)
def test_an_error_names_the_options_at_fault(options, at_fault):
    with pytest.raises(RequestError) as raised:
        ImageRequest("a cat", **options)
    assert raised.value.options == at_fault
