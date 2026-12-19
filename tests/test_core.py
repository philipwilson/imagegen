"""generate_image() end to end against a fake client: requests built, responses saved, failures."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import errors, types
from helpers import blob_part, fake_client, image_part, jpeg_part, mask_files, png_bytes, svg_part
from PIL import Image

from gemini_imagegen import core, models, output
from gemini_imagegen.request import ImageRequest


def test_nb3_accepts_8k_panorama_with_thinking_and_search(tmp_path):
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "a skyline",
            model="nb3",
            aspect_ratio="8:1",
            image_size="8K",
            thinking_level="medium",
            google_search=True,
            output_dir=str(tmp_path),
        )
    assert len(saved) == 1
    assert calls[0]["model"] == "gemini-nano-banana-3"
    assert calls[0]["config"].image_config.image_size == "8K"


def test_missing_reference_image_rejected_before_client_creation(tmp_path):
    missing = tmp_path / "does_not_exist.png"
    out_dir = tmp_path / "should_not_be_created"
    with (
        patch.object(core, "create_client") as mock_client,
        pytest.raises(ValueError, match="Image not found"),
    ):
        core.generate_image("a cat", images=[missing], output_dir=str(out_dir))
    mock_client.assert_not_called()
    assert not out_dir.exists()


def test_transparent_sets_background_and_v1alpha_for_api_key_client(tmp_path):
    part = blob_part(png_bytes((255, 0, 0, 0), mode="RGBA"))
    client, calls = fake_client([SimpleNamespace(parts=[part])])
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "a sticker", model="nb3", transparent=True, output_dir=str(tmp_path)
        )
    config = calls[0]["config"]
    assert config.image_config.background == types.Background.TRANSPARENT
    assert config.image_config.task is None
    assert config.http_options.api_version == "v1alpha"
    with Image.open(saved[0]) as img:
        assert img.mode == "RGBA"
        assert img.getpixel((0, 0))[3] == 0
        assert img.info["background"] == "transparent"


def test_new_image_fields_keep_default_api_version_on_vertex(tmp_path):
    client, calls = fake_client(vertexai=True)
    with patch.object(core, "create_client", return_value=client):
        core.generate_image("a sticker", model="nb3", transparent=True, output_dir=str(tmp_path))
    assert calls[0]["config"].http_options is None


def test_plain_generation_does_not_change_api_version(tmp_path):
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image("a cat", model="nb3", output_dir=str(tmp_path))
    config = calls[0]["config"]
    assert config.http_options is None
    assert config.image_config.background is None
    assert config.image_config.task is None


def test_svg_saves_svg_and_preview_sharing_a_number(tmp_path):
    # Real responses lead with signature-only parts that carry neither text nor data.
    empty = types.Part()
    responses = [
        SimpleNamespace(parts=[empty, svg_part(), image_part()]),
        SimpleNamespace(parts=[svg_part(), image_part()]),
    ]
    client, calls = fake_client(responses)
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "a logo", model="nb3", svg=True, number=2, output_dir=str(tmp_path)
        )
    assert calls[0]["config"].image_config.task == types.ImageTask.SVG_LAYERING
    names = [p.name.split("_", 3)[3] for p in saved]
    assert names == ["1.svg", "1.png", "2.svg", "2.png"]
    assert saved[0].read_bytes().startswith(b"<?xml")
    with Image.open(saved[1]) as img:
        assert img.info["svg_preview"] == "true"


def test_svg_warns_when_model_returns_only_a_raster(tmp_path, caplog):
    client, _ = fake_client([SimpleNamespace(parts=[image_part()])])
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("a logo", model="nb3", svg=True, output_dir=str(tmp_path))
    assert [p.suffix for p in saved] == [".png"]
    assert "returned no SVG" in caplog.text


def test_jpeg_converts_non_jpeg_image(tmp_path):
    part = blob_part(png_bytes((255, 0, 0, 255), mode="RGBA"))
    client, _ = fake_client([SimpleNamespace(parts=[part])])
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("a cat", output_format="jpeg", output_dir=str(tmp_path))
    assert [p.suffix for p in saved] == [".jpg"]
    with Image.open(saved[0]) as img:
        assert img.format == "JPEG"
        assert img.mode == "RGB"


def test_jpeg_bytes_from_model_are_written_unchanged(tmp_path):
    part = jpeg_part()
    client, _ = fake_client([SimpleNamespace(parts=[part])])
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("a cat", output_format="jpeg", output_dir=str(tmp_path))
    assert saved[0].suffix == ".jpg"
    assert saved[0].read_bytes() == part.inline_data.data


@pytest.mark.parametrize("preview", [jpeg_part, image_part])
def test_svg_with_jpeg_format_keeps_preview_numbering(tmp_path, caplog, preview):
    responses = [
        SimpleNamespace(parts=[svg_part(), preview()]),
        SimpleNamespace(parts=[svg_part(), preview()]),
    ]
    client, _ = fake_client(responses)
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "a logo",
            model="nb3",
            svg=True,
            number=2,
            output_format="jpeg",
            output_dir=str(tmp_path),
        )
    names = [p.name.split("_", 3)[3] for p in saved]
    assert names == ["1.svg", "1.jpg", "2.svg", "2.jpg"]
    assert caplog.text.count("(SVG preview)") == 2


def test_custom_dimensions_leave_aspect_ratio_unset(tmp_path):
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "a thumbnail", model="nb3", image_size="1280x720", output_dir=str(tmp_path)
        )
    image_config = calls[0]["config"].image_config
    assert image_config.image_size == "1280x720"
    assert image_config.aspect_ratio is None
    with Image.open(saved[0]) as img:
        assert img.info["image_size"] == "1280x720"
        assert "aspect_ratio" not in img.info


def test_aspect_ratio_defaults_to_square_without_custom_dimensions(tmp_path):
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("a cat", model="nb3", output_dir=str(tmp_path))
    assert calls[0]["config"].image_config.aspect_ratio == "1:1"
    with Image.open(saved[0]) as img:
        assert img.info["aspect_ratio"] == "1:1"


@pytest.mark.parametrize("size", ["512x512", "2048x2048"])
def test_custom_dimensions_range_is_inclusive(tmp_path, size):
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image("a cat", model="nb3", image_size=size, output_dir=str(tmp_path))
    assert calls[0]["config"].image_config.image_size == size


def test_mask_edit_labels_base_and_mask_parts(tmp_path):
    base, mask = mask_files(tmp_path)
    extra = tmp_path / "extra.png"
    Image.new("RGB", (4, 4), "green").save(extra)
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "add a balloon",
            model="nb3",
            images=[base, extra],
            mask=mask,
            output_dir=str(tmp_path / "out"),
        )
    contents = calls[0]["contents"]
    assert contents[0] == "add a balloon"
    base_part, mask_part = contents[1], contents[2]
    assert base_part.image_metadata.reference_type == types.ImageReferenceType.BASE_IMAGE
    assert base_part.inline_data.data == base.read_bytes()
    assert base_part.inline_data.mime_type == "image/jpeg"
    assert mask_part.image_metadata.reference_type == types.ImageReferenceType.MASK
    assert mask_part.inline_data.data == mask.read_bytes()
    assert mask_part.inline_data.mime_type == "image/png"
    assert isinstance(contents[3], Image.Image)
    config = calls[0]["config"]
    assert config.http_options.api_version == "v1alpha"
    assert config.image_config.aspect_ratio is None
    with Image.open(saved[0]) as img:
        assert img.info["mask_edit"] == "true"
        assert "aspect_ratio" not in img.info


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mask_format": "JPEG"}, "must be a PNG file"),
        ({"mask_size": (8, 4)}, "they must match exactly"),
        ({"white": False}, "no white pixels"),
    ],
)
def test_invalid_mask_rejected_before_client_creation(tmp_path, kwargs, message):
    base, mask = mask_files(tmp_path, **kwargs)
    with (
        patch.object(core, "create_client") as mock_client,
        pytest.raises(ValueError, match=message),
    ):
        core.generate_image("add a balloon", model="nb3", images=[base], mask=mask)
    mock_client.assert_not_called()


def test_mask_size_is_compared_after_exif_rotation(tmp_path):
    base = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 8x4, displayed 4x8
    Image.new("RGB", (8, 4), "blue").save(base, exif=exif)
    mask = tmp_path / "mask.png"
    Image.new("L", (4, 8), 255).save(mask)
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image(
            "add a balloon", model="nb3", images=[base], mask=mask, output_dir=str(tmp_path / "o")
        )
    assert len(calls) == 1


def test_mask_accepts_opaque_rgba_base_and_transparent_output(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 255)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image(
            "x",
            model="nb3",
            images=[base],
            mask=mask,
            transparent=True,
            output_dir=str(tmp_path / "o"),
        )
    assert calls[0]["config"].image_config.background == types.Background.TRANSPARENT


def test_upscale_sends_images_without_prompt_or_aspect(tmp_path):
    refs = []
    for name in ("a.png", "b.png"):
        refs.append(tmp_path / name)
        Image.new("RGB", (4, 4), "green").save(refs[-1])
    client, calls = fake_client([SimpleNamespace(parts=[image_part("red"), image_part("blue")])])
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "",
            model="nb3",
            images=refs,
            upscale=True,
            image_size="4K",
            output_dir=str(tmp_path / "out"),
        )
    contents = calls[0]["contents"]
    assert len(contents) == 2
    assert all(isinstance(item, Image.Image) for item in contents)
    config = calls[0]["config"]
    assert config.image_config.task == types.ImageTask.UPSCALE
    assert config.image_config.image_size == "4K"
    assert config.image_config.aspect_ratio is None
    assert config.http_options.api_version == "v1alpha"
    assert [p.name.split("_", 3)[3] for p in saved] == ["1.png", "2.png"]
    with Image.open(saved[0]) as img:
        assert img.info["upscale"] == "true"
        assert "prompt" not in img.info


def test_youtube_url_is_sent_as_file_data(tmp_path):
    url = "https://www.youtube.com/watch?v=abc123"
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image("a poster", model="nb3", images=[url], output_dir=str(tmp_path))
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
def test_local_video_and_pdf_are_sent_inline(tmp_path, name, mime_type, model):
    media = tmp_path / name
    media.write_bytes(b"not really media")
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image("a poster", model=model, images=[media], output_dir=str(tmp_path))
    part = calls[0]["contents"][1]
    assert part.inline_data.data == b"not really media"
    assert part.inline_data.mime_type == mime_type


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/shorts/abc123",
        "https://youtube.com/live/abc123",
        "https://music.youtube.com/watch?v=abc123",
        "HTTPS://WWW.YOUTUBE.COM/watch?v=abc123",
        "https://youtu.be/abc123",
    ],
)
def test_youtube_url_forms_accepted(tmp_path, url):
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image("a poster", model="nb3", images=[url], output_dir=str(tmp_path))
    assert calls[0]["contents"][1].file_data.file_uri == url


def _server_error():
    return errors.ServerError(503, {"error": {"message": "overloaded"}})


def test_failure_after_saving_reports_saved_files(tmp_path):
    client, calls = fake_client(
        [
            SimpleNamespace(parts=[image_part()]),
            SimpleNamespace(parts=[image_part()]),
            _server_error(),
        ]
    )
    with (
        patch.object(core, "create_client", return_value=client),
        pytest.raises(core.GenerationInterrupted, match="overloaded") as exc,
    ):
        core.generate_image("three suns", number=3, output_dir=str(tmp_path))
    assert len(calls) == 3
    assert [p.name.split("_", 3)[3] for p in exc.value.saved_files] == ["1.png", "2.png"]
    assert all(p.exists() for p in exc.value.saved_files)
    assert isinstance(exc.value.__cause__, errors.ServerError)


def test_failure_before_saving_raises_the_original_error(tmp_path):
    client, _ = fake_client([_server_error()])
    with (
        patch.object(core, "create_client", return_value=client),
        pytest.raises(errors.ServerError),
    ):
        core.generate_image("three suns", number=3, output_dir=str(tmp_path))


def test_write_failure_mid_response_keeps_earlier_files(tmp_path):
    client, _ = fake_client([SimpleNamespace(parts=[image_part("red"), image_part("blue")])])
    real_save = Image.Image.save
    saves = []

    def failing_save(self, fp, *args, **kwargs):
        saves.append(fp)
        if len(saves) == 2:
            raise PermissionError("disk is read-only")
        return real_save(self, fp, *args, **kwargs)

    with (
        patch.object(core, "create_client", return_value=client),
        patch.object(Image.Image, "save", failing_save),
        pytest.raises(core.GenerationInterrupted, match="read-only") as exc,
    ):
        core.generate_image("two squares", output_dir=str(tmp_path))
    assert [p.name.split("_", 3)[3] for p in exc.value.saved_files] == ["1.png"]


def test_unreadable_part_is_skipped_with_warning(tmp_path, caplog):
    unreadable = blob_part(b"RIFFxxxx", "audio/wav")
    client, _ = fake_client(
        [SimpleNamespace(parts=[image_part("red"), unreadable, image_part("blue")])]
    )
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("two squares", output_dir=str(tmp_path))
    assert [p.name.split("_", 3)[3] for p in saved] == ["1.png", "2.png"]
    assert "Skipped a returned part of type 'audio/wav'" in caplog.text


def test_unreadable_svg_preview_does_not_take_a_number(tmp_path, caplog):
    unreadable = blob_part(b"junk")
    responses = [
        SimpleNamespace(parts=[svg_part(), unreadable]),
        SimpleNamespace(parts=[svg_part(), image_part()]),
    ]
    client, _ = fake_client(responses)
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "a logo", model="nb3", svg=True, number=2, output_dir=str(tmp_path)
        )
    assert [p.name.split("_", 3)[3] for p in saved] == ["1.svg", "2.svg", "2.png"]
    assert "not a readable image" in caplog.text


def test_none_response_parts_handled_gracefully(tmp_path, caplog):
    client, _ = fake_client(responses=[SimpleNamespace(parts=None)])

    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("blocked prompt", output_dir=str(tmp_path))

    assert saved == []
    assert "No images were generated" in caplog.text


def test_png_metadata_includes_all_fields(tmp_path):
    client, calls = fake_client()

    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            prompt="a golden mountain",
            model="nb21",
            aspect_ratio="16:9",
            output_dir=str(tmp_path),
            temperature=0.7,
            image_size="4K",
            thinking_level="HIGH",
            google_search=True,
        )

    assert len(saved) == 1
    assert saved[0].suffix == ".png"
    cfg = calls[0]["config"]
    assert cfg.image_config.image_size == "4K"
    assert cfg.temperature == 0.7
    assert cfg.thinking_config.thinking_level.value == "HIGH"
    assert len(cfg.tools) == 1
    assert cfg.tools[0].google_search is not None

    with Image.open(saved[0]) as img:
        assert img.info["prompt"] == "a golden mountain"
        assert img.info["model"] == models.MODELS["nb21"]
        assert img.info["aspect_ratio"] == "16:9"
        assert img.info["temperature"] == "0.7"
        assert img.info["image_size"] == "4K"
        assert img.info["thinking_level"] == "high"
        assert img.info["google_search"] == "true"


@pytest.mark.parametrize("level", ["minimal", "medium"])
def test_thinking_level_emits_no_sdk_warning(tmp_path, recwarn, level):
    client, calls = fake_client()

    with patch.object(core, "create_client", return_value=client):
        core.generate_image(
            prompt="a lighthouse",
            model="nb21",
            output_dir=str(tmp_path),
            thinking_level=level,
        )

    assert not recwarn
    assert calls[0]["config"].thinking_config.thinking_level.value == level.upper()


def test_thought_parts_are_skipped(tmp_path, caplog):
    thought_text = types.Part(thought=True, text="planning layout...")
    thought_image = blob_part(png_bytes("yellow"))
    thought_image.thought = True
    final_image = image_part("blue")
    client, _ = fake_client(
        responses=[SimpleNamespace(parts=[thought_text, thought_image, final_image])]
    )

    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image("a blue square", output_dir=str(tmp_path))

    assert len(saved) == 1
    assert "planning layout" not in caplog.text


def test_webp_output_format(tmp_path):
    client, _ = fake_client()

    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            prompt="a crystal ball",
            output_dir=str(tmp_path),
            output_format="webp",
        )

    assert len(saved) == 1
    assert saved[0].suffix == ".webp"
    with Image.open(saved[0]) as img:
        assert img.format == "WEBP"


def test_webp_falls_back_to_png_when_image_exceeds_webp_limit(tmp_path, caplog):
    part = blob_part(png_bytes(size=(output.WEBP_MAX_DIMENSION + 1, 2)))
    client, _ = fake_client([SimpleNamespace(parts=[part])])
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            "a skyline",
            model="nb3",
            aspect_ratio="8:1",
            image_size="8K",
            output_format="webp",
            output_dir=str(tmp_path),
        )
    assert [p.suffix for p in saved] == [".png"]
    with Image.open(saved[0]) as img:
        assert img.format == "PNG"
        assert img.info["model"] == models.MODELS["nb3"]
    assert "saving as PNG instead" in caplog.text


def test_multiple_images_and_deprecation_warning(tmp_path, caplog):
    client, calls = fake_client(
        responses=[
            SimpleNamespace(parts=[image_part("red")]),
            SimpleNamespace(parts=[image_part("blue")]),
        ]
    )

    with patch.object(core, "create_client", return_value=client):
        saved = core.generate_image(
            prompt="two suns",
            model="flash2",
            number=2,
            output_dir=str(tmp_path),
        )

    assert len(calls) == 2
    assert len(saved) == 2
    assert saved[0].name.endswith("_1.png")
    assert saved[1].name.endswith("_2.png")
    assert "deprecated by Google" in caplog.text


def test_reference_images_are_closed_after_generation(tmp_path):
    ref_path = tmp_path / "ref.png"
    Image.new("RGB", (4, 4), "green").save(ref_path)

    opened_fps = []
    real_open = Image.open

    def tracking_open(fp, *args, **kwargs):
        img = real_open(fp, *args, **kwargs)
        if fp == ref_path:
            assert img.fp is not None
            assert not img.fp.closed
            opened_fps.append(img.fp)
        return img

    client, _ = fake_client(responses=[RuntimeError("API failure")])

    with (
        patch.object(core, "create_client", return_value=client),
        patch.object(Image, "open", side_effect=tracking_open),
        pytest.raises(RuntimeError, match="API failure"),
    ):
        core.generate_image("edit this", images=[ref_path], output_dir=str(tmp_path))

    assert len(opened_fps) == 1
    assert opened_fps[0].closed


def test_runs_started_in_the_same_second_do_not_overwrite_each_other(tmp_path):
    first_client, _ = fake_client([SimpleNamespace(parts=[image_part("red")])])
    second_client, _ = fake_client([SimpleNamespace(parts=[image_part("blue")])])
    stamp = datetime(2026, 12, 19, 21, 35, 50)
    with patch.object(output, "datetime") as clock:
        clock.now.return_value = stamp
        with patch.object(core, "create_client", return_value=first_client):
            first = core.generate_image("a square", output_dir=tmp_path)
        with patch.object(core, "create_client", return_value=second_client):
            second = core.generate_image("a square", output_dir=tmp_path)
    assert [p.name for p in first] == ["gemini_20261219_213550_1.png"]
    assert [p.name for p in second] == ["gemini_20261219_213550-2_1.png"]
    with Image.open(first[0]) as img:
        assert img.getpixel((0, 0)) == (255, 0, 0)


def test_generate_takes_a_request(tmp_path):
    client, calls = fake_client()
    request = ImageRequest("a cat", model="nb21", aspect_ratio="16:9")
    with patch.object(core, "create_client", return_value=client):
        saved = core.generate(request, tmp_path)
    assert len(saved) == 1
    assert calls[0]["model"] == "gemini-nano-banana-2.1"
    assert calls[0]["config"].image_config.aspect_ratio == "16:9"


def test_generating_prints_nothing(tmp_path, capsys):
    client, _ = fake_client()
    with patch.object(core, "create_client", return_value=client):
        core.generate_image("a cat", model="flash", output_dir=tmp_path)
    assert capsys.readouterr() == ("", "")
