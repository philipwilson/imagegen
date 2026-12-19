"""generate() against a fake client: what is sent, what comes back, and how a run fails."""

import io

import pytest
from google.genai import errors, types
from PIL import Image

from gemini_imagegen import (
    GenerationError,
    ImageRequest,
    RequestError,
    core,
    generate,
    generate_image,
    models,
)
from helpers import image_part, mask_files, numbered, response


def test_request_is_translated_into_model_contents_and_config(tmp_path, fake_api):
    calls = fake_api()
    request = ImageRequest(
        "a golden mountain",
        model="nb21",
        aspect_ratio="16:9",
        temperature=0.7,
        image_size="4K",
        thinking_level="HIGH",
        google_search=True,
    )
    saved = generate(request, tmp_path)

    assert numbered(saved) == ["1.png"]
    assert calls[0]["model"] == "gemini-nano-banana-2.1"
    assert calls[0]["contents"] == ["a golden mountain"]
    config = calls[0]["config"]
    assert config.image_config.aspect_ratio == "16:9"
    assert config.image_config.image_size == "4K"
    assert config.image_config.background is None
    assert config.image_config.task is None
    assert config.temperature == 0.7
    assert config.thinking_config.thinking_level == types.ThinkingLevel.HIGH
    assert config.tools[0].google_search is not None
    assert config.http_options is None


def test_the_requests_metadata_is_embedded_in_the_png(tmp_path, fake_api):
    fake_api()
    request = ImageRequest("a golden mountain", model="nb21", temperature=0.7)
    saved = generate(request, tmp_path)
    with Image.open(saved[0]) as img:
        assert {key: img.info[key] for key in request.metadata()} == request.metadata()


def test_generate_image_builds_the_request_from_keywords(tmp_path, fake_api):
    calls = fake_api()
    saved = generate_image("a cat", model="pro", aspect_ratio="4:3", output_dir=tmp_path)
    assert numbered(saved) == ["1.png"]
    assert calls[0]["model"] == "gemini-3-pro-image"
    assert calls[0]["config"].image_config.aspect_ratio == "4:3"


def test_generating_prints_nothing(tmp_path, fake_api, capsys):
    fake_api()
    generate(ImageRequest("a cat", model="flash"), tmp_path)
    assert capsys.readouterr() == ("", "")


def test_input_files_are_checked_before_a_client_is_created(tmp_path, monkeypatch):
    def no_client():
        raise AssertionError("a client was created")

    monkeypatch.setattr(core, "create_client", no_client)
    request = ImageRequest("a cat", inputs=[tmp_path / "does_not_exist.png"])
    out_dir = tmp_path / "should_not_be_created"
    with pytest.raises(RequestError, match="Image not found"):
        generate(request, out_dir)
    assert not out_dir.exists()


@pytest.mark.parametrize("model", models.MODEL_SPECS)
def test_each_model_requests_its_specs_response_modalities(tmp_path, fake_api, model):
    calls = fake_api()
    generate(ImageRequest("a cat", model=model), tmp_path)
    expected = list(models.MODEL_SPECS[model].response_modalities)
    assert calls[0]["config"].response_modalities == expected


def test_nb21_requests_image_only():
    # With TEXT requested, nb21 returns every image twice (October 2026).
    assert models.MODEL_SPECS["nb21"].response_modalities == ("IMAGE",)


@pytest.mark.parametrize("level", ["minimal", "medium"])
def test_thinking_level_emits_no_sdk_warning(tmp_path, fake_api, recwarn, level):
    calls = fake_api()
    generate(ImageRequest("a lighthouse", model="nb21", thinking_level=level), tmp_path)
    assert not recwarn
    assert calls[0]["config"].thinking_config.thinking_level.value == level.upper()


def test_aspect_ratio_defaults_to_square(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a cat"), tmp_path)
    assert calls[0]["config"].image_config.aspect_ratio == "1:1"


def test_custom_dimensions_are_sent_without_an_aspect_ratio(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a thumbnail", image_size="1280x720"), tmp_path)
    image_config = calls[0]["config"].image_config
    assert image_config.image_size == "1280x720"
    assert image_config.aspect_ratio is None


# --- options that need the preview API version with an API key ---


def test_transparent_sets_the_background_and_the_preview_api_version(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a sticker", transparent=True), tmp_path)
    config = calls[0]["config"]
    assert config.image_config.background == types.Background.TRANSPARENT
    assert config.http_options.api_version == "v1alpha"


def test_vertex_keeps_its_default_api_version(tmp_path, fake_api):
    calls = fake_api(vertexai=True)
    generate(ImageRequest("a sticker", transparent=True), tmp_path)
    assert calls[0]["config"].http_options is None


def test_svg_sets_the_layering_task(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a logo", svg=True), tmp_path)
    config = calls[0]["config"]
    assert config.image_config.task == types.ImageTask.SVG_LAYERING
    assert config.http_options.api_version == "v1alpha"


def test_mask_edit_labels_the_base_image_and_the_mask(tmp_path, fake_api):
    base, mask = mask_files(tmp_path)
    extra = tmp_path / "extra.png"
    Image.new("RGB", (4, 4), "green").save(extra)
    calls = fake_api()
    request = ImageRequest("add a balloon", inputs=[base, extra], mask=mask)
    generate(request, tmp_path / "out")

    prompt, base_part, mask_part, reference = calls[0]["contents"]
    assert prompt == "add a balloon"
    assert base_part.image_metadata.reference_type == types.ImageReferenceType.BASE_IMAGE
    assert base_part.inline_data.data == base.read_bytes()
    assert base_part.inline_data.mime_type == "image/jpeg"
    assert mask_part.image_metadata.reference_type == types.ImageReferenceType.MASK
    assert mask_part.inline_data.data == mask.read_bytes()
    assert mask_part.inline_data.mime_type == "image/png"
    assert reference.inline_data.data == extra.read_bytes()
    assert reference.image_metadata is None
    config = calls[0]["config"]
    assert config.http_options.api_version == "v1alpha"
    assert config.image_config.aspect_ratio is None


def test_upscale_sends_the_images_without_a_prompt(tmp_path, fake_api):
    refs = [tmp_path / "a.png", tmp_path / "b.png"]
    for ref in refs:
        Image.new("RGB", (4, 4), "green").save(ref)
    calls = fake_api([response(image_part("red"), image_part("blue"))])
    request = ImageRequest(inputs=refs, upscale=True, image_size="4K")
    saved = generate(request, tmp_path / "out")

    contents = calls[0]["contents"]
    assert [part.inline_data.data for part in contents] == [ref.read_bytes() for ref in refs]
    config = calls[0]["config"]
    assert config.image_config.task == types.ImageTask.UPSCALE
    assert config.image_config.image_size == "4K"
    assert config.image_config.aspect_ratio is None
    assert config.http_options.api_version == "v1alpha"
    assert numbered(saved) == ["1.png", "2.png"]


# --- inputs ---


def test_youtube_url_is_sent_as_file_data(tmp_path, fake_api):
    url = "https://www.youtube.com/watch?v=abc123"
    calls = fake_api()
    generate(ImageRequest("a poster", inputs=[url]), tmp_path)
    part = calls[0]["contents"][1]
    assert part.file_data.file_uri == url
    assert part.file_data.mime_type == "video/mp4"
    assert calls[0]["config"].http_options is None


@pytest.mark.parametrize(
    ("name", "mime_type", "model"),
    [
        ("clip.mp4", "video/mp4", "nb21"),
        ("clip.mov", "video/quicktime", "flash-lite"),
        ("report.pdf", "application/pdf", "flash"),
        ("report.pdf", "application/pdf", "pro"),
    ],
)
def test_local_video_and_pdf_are_sent_inline(tmp_path, fake_api, name, mime_type, model):
    media = tmp_path / name
    media.write_bytes(b"not really media")
    calls = fake_api()
    generate(ImageRequest("a poster", model=model, inputs=[media]), tmp_path)
    part = calls[0]["contents"][1]
    assert part.inline_data.data == b"not really media"
    assert part.inline_data.mime_type == mime_type


def test_reference_image_is_sent_as_the_files_own_bytes(tmp_path, fake_api):
    # Re-encoding would drop the EXIF orientation and send a phone photo sideways.
    photo = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (8, 4), "blue").save(photo, exif=exif)
    webp = tmp_path / "no_extension"
    Image.new("RGB", (4, 4), "green").save(webp, format="WEBP")
    calls = fake_api()
    generate(ImageRequest("edit this", inputs=[photo, webp]), tmp_path / "out")
    _, photo_part, webp_part = calls[0]["contents"]
    assert photo_part.inline_data.data == photo.read_bytes()
    assert photo_part.inline_data.mime_type == "image/jpeg"
    assert photo_part.image_metadata is None
    assert webp_part.inline_data.data == webp.read_bytes()
    assert webp_part.inline_data.mime_type == "image/webp"


def test_reference_image_in_another_format_is_sent_as_png_the_way_it_is_displayed(
    tmp_path, fake_api
):
    scan = tmp_path / "scan.tiff"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 8x4, displayed 4x8
    Image.new("RGB", (8, 4), "blue").save(scan, exif=exif)
    calls = fake_api()
    generate(ImageRequest("edit this", inputs=[scan]), tmp_path / "out")
    blob = calls[0]["contents"][1].inline_data
    assert blob.mime_type == "image/png"
    with Image.open(io.BytesIO(blob.data)) as sent:
        assert sent.format == "PNG"
        assert sent.size == (4, 8)


# --- runs of several requests, and failures ---


def _server_error():
    return errors.ServerError(503, {"error": {"message": "overloaded"}})


def test_number_sends_the_request_that_many_times(tmp_path, fake_api, caplog):
    calls = fake_api()
    saved = generate(ImageRequest("two suns", model="flash2", number=2), tmp_path)
    assert len(calls) == 2
    assert numbered(saved) == ["1.png", "2.png"]
    assert "Generating image 2/2" in caplog.text
    assert "deprecated by Google" in caplog.text


def test_a_response_without_an_image_saves_nothing_and_warns(tmp_path, fake_api, caplog):
    fake_api([response()])
    assert generate(ImageRequest("blocked prompt"), tmp_path) == []
    assert "No images were generated" in caplog.text


def test_failure_after_saving_reports_the_saved_files(tmp_path, fake_api):
    calls = fake_api([response(image_part()), response(image_part()), _server_error()])
    with pytest.raises(GenerationError, match="overloaded") as exc:
        generate(ImageRequest("three suns", number=3), tmp_path)
    assert len(calls) == 3
    assert numbered(exc.value.saved_files) == ["1.png", "2.png"]
    assert all(path.exists() for path in exc.value.saved_files)
    assert isinstance(exc.value.__cause__, errors.ServerError)


def test_failure_before_saving_reports_no_saved_files(tmp_path, fake_api):
    fake_api([_server_error()])
    with pytest.raises(GenerationError, match="overloaded") as exc:
        generate(ImageRequest("three suns", number=3), tmp_path)
    assert exc.value.saved_files == []
    assert isinstance(exc.value.__cause__, errors.ServerError)


def test_write_failure_mid_response_keeps_the_earlier_files(tmp_path, fake_api, monkeypatch):
    fake_api([response(image_part("red"), image_part("blue"))])
    real_save = Image.Image.save
    saves = []

    def failing_save(self, fp, *args, **kwargs):
        saves.append(fp)
        if len(saves) == 2:
            raise PermissionError("disk is read-only")
        return real_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", failing_save)
    with pytest.raises(GenerationError, match="read-only") as exc:
        generate(ImageRequest("two squares"), tmp_path)
    assert numbered(exc.value.saved_files) == ["1.png"]


def test_a_failure_without_a_message_is_named_by_its_type(tmp_path, fake_api):
    fake_api([TimeoutError()])
    with pytest.raises(GenerationError, match=r"^TimeoutError$"):
        generate(ImageRequest("a cat"), tmp_path)


def test_network_failure_is_a_generation_error(tmp_path, fake_api):
    httpx2 = pytest.importorskip("httpx2")  # the SDK's transport
    fake_api([httpx2.ConnectError("connection refused")])
    with pytest.raises(GenerationError, match="connection refused"):
        generate(ImageRequest("a cat"), tmp_path)


def test_unusable_output_directory_is_a_generation_error(tmp_path, fake_api):
    calls = fake_api()
    blocker = tmp_path / "a_file"
    blocker.write_text("in the way")
    with pytest.raises(GenerationError) as exc:
        generate(ImageRequest("a cat"), blocker / "out")
    assert isinstance(exc.value.__cause__, OSError)
    assert calls == []


def test_a_bug_is_not_dressed_up_as_a_generation_error(tmp_path, fake_api):
    fake_api([RuntimeError("a bug")])
    with pytest.raises(RuntimeError, match="a bug"):
        generate(ImageRequest("a cat"), tmp_path)
