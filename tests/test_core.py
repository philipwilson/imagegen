"""Tests for core validation, authentication, generation, and image saving."""

import io
from types import SimpleNamespace
from unittest.mock import patch

import google.auth.exceptions
import pytest
from PIL import Image

from gemini_imagegen import core


def _png_bytes(color="red"):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


def _image_part(color="red"):
    data = _png_bytes(color)
    return SimpleNamespace(
        text=None,
        inline_data=SimpleNamespace(data=data, mime_type="image/png"),
        as_image=lambda: SimpleNamespace(image_bytes=data),
    )


def _fake_client(responses=None):
    """Build a fake genai client recording generate_content calls."""
    calls = []
    response_iter = iter(responses) if responses is not None else None

    def generate_content(**kwargs):
        calls.append(kwargs)
        if response_iter is not None:
            result = next(response_iter)
            if isinstance(result, Exception):
                raise result
            return result
        return SimpleNamespace(parts=[_image_part()])

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return client, calls


# --- Validation tests ---


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model 'nope'"):
        core.generate_image("a cat", model="nope")


def test_invalid_output_format_raises():
    with pytest.raises(ValueError, match="Invalid output format"):
        core.generate_image("a cat", output_format="gif")


def test_non_positive_number_raises():
    with pytest.raises(ValueError, match="at least 1"):
        core.generate_image("a cat", number=0)


def test_nb3_spec():
    spec = core.MODEL_SPECS["nb3"]
    assert spec.model_id == "gemini-nano-banana-3"
    assert spec.image_sizes == ("1K", "2K", "4K", "8K")
    assert spec.aspect_ratios == core.GEMINI3_ASPECT_RATIOS
    assert spec.thinking_levels == ("minimal", "medium", "high")
    assert spec.supports_search
    assert spec.deprecated is None
    assert "8K" in core.IMAGE_SIZES


def test_nb3_accepts_8k_panorama_with_thinking_and_search(tmp_path):
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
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


@pytest.mark.parametrize("model", ["flash2", "flash-lite", "pro", "nb21"])
def test_8k_rejected_for_models_without_it(model):
    with pytest.raises(ValueError, match="Image size '8K' is not supported"):
        core.generate_image("a cat", model=model, image_size="8K")


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_panoramic_aspect_ratio_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="Aspect ratio '8:1' is not supported"):
        core.generate_image("a skyline", model=model, aspect_ratio="8:1")


def test_image_size_rejected_for_flash():
    with pytest.raises(ValueError, match="--image-size is not supported"):
        core.generate_image("a cat", model="flash", image_size="2K")


def test_invalid_image_size_rejected():
    with pytest.raises(ValueError, match="Image size '16K' is not supported"):
        core.generate_image("a cat", model="nb3", image_size="16K")


def test_too_many_reference_images_rejected(tmp_path):
    refs = [tmp_path / f"img_{i}.png" for i in range(core.MAX_REFERENCE_IMAGES + 1)]
    with pytest.raises(ValueError, match="at most 14 reference images"):
        core.generate_image("a cat", images=refs)


def test_missing_reference_image_rejected_before_client_creation(tmp_path):
    missing = tmp_path / "does_not_exist.png"
    out_dir = tmp_path / "should_not_be_created"
    with (
        patch.object(core, "_create_client") as mock_client,
        pytest.raises(ValueError, match="Image not found"),
    ):
        core.generate_image("a cat", images=[missing], output_dir=str(out_dir))
    mock_client.assert_not_called()
    assert not out_dir.exists()


@pytest.mark.parametrize("temp", [-0.1, 2.1])
def test_temperature_out_of_range_rejected(temp):
    with pytest.raises(ValueError, match="Temperature must be between"):
        core.generate_image("a cat", temperature=temp)


def test_thinking_rejected_for_flash():
    with pytest.raises(ValueError, match="--thinking is not supported"):
        core.generate_image("a cat", model="flash", thinking_level="high")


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
        core.generate_image("a cat", model=model, thinking_level=level)


@pytest.mark.parametrize("model", ["flash", "flash-lite"])
def test_google_search_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="--search is not supported"):
        core.generate_image("today's weather", model=model, google_search=True)


@pytest.mark.parametrize("model", [m for m in core.MODEL_SPECS if m != "nb3"])
def test_transparent_and_svg_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="--transparent is not supported"):
        core.generate_image("a sticker", model=model, transparent=True)
    with pytest.raises(ValueError, match="--svg is not supported"):
        core.generate_image("a logo", model=model, svg=True)


def test_svg_rejects_search_and_large_sizes():
    with pytest.raises(ValueError, match="--svg cannot be combined with --search"):
        core.generate_image("a logo", model="nb3", svg=True, google_search=True)
    with pytest.raises(ValueError, match="Image size '4K' is not supported with --svg"):
        core.generate_image("a logo", model="nb3", svg=True, image_size="4K")


def _svg_part():
    data = b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg"/>'
    return SimpleNamespace(text=None, inline_data=SimpleNamespace(data=data, mime_type="image/svg+xml"))


def test_transparent_sets_background_and_v1alpha_for_api_key_client(tmp_path):
    buf = io.BytesIO()
    Image.new("RGBA", (4, 4), (255, 0, 0, 0)).save(buf, format="PNG")
    part = SimpleNamespace(
        text=None, inline_data=SimpleNamespace(data=buf.getvalue(), mime_type="image/png")
    )
    client, calls = _fake_client([SimpleNamespace(parts=[part])])
    client.vertexai = False
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image(
            "a sticker", model="nb3", transparent=True, output_dir=str(tmp_path)
        )
    config = calls[0]["config"]
    assert config.image_config.background == core.types.Background.TRANSPARENT
    assert config.image_config.task is None
    assert config.http_options.api_version == "v1alpha"
    with Image.open(saved[0]) as img:
        assert img.mode == "RGBA"
        assert img.getpixel((0, 0))[3] == 0
        assert img.info["background"] == "transparent"


def test_new_image_fields_keep_default_api_version_on_vertex(tmp_path):
    client, calls = _fake_client()
    client.vertexai = True
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image("a sticker", model="nb3", transparent=True, output_dir=str(tmp_path))
    assert calls[0]["config"].http_options is None


def test_plain_generation_does_not_change_api_version(tmp_path):
    client, calls = _fake_client()
    client.vertexai = False
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image("a cat", model="nb3", output_dir=str(tmp_path))
    config = calls[0]["config"]
    assert config.http_options is None
    assert config.image_config.background is None
    assert config.image_config.task is None


def test_svg_saves_svg_and_preview_sharing_a_number(tmp_path):
    # Real responses lead with signature-only parts that carry neither text nor data.
    empty = SimpleNamespace(text=None, inline_data=None)
    responses = [
        SimpleNamespace(parts=[empty, _svg_part(), _image_part()]),
        SimpleNamespace(parts=[_svg_part(), _image_part()]),
    ]
    client, calls = _fake_client(responses)
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image(
            "a logo", model="nb3", svg=True, number=2, output_dir=str(tmp_path)
        )
    assert calls[0]["config"].image_config.task == core.types.ImageTask.SVG_LAYERING
    names = [p.name.split("_", 3)[3] for p in saved]
    assert names == ["1.svg", "1.png", "2.svg", "2.png"]
    assert saved[0].read_bytes().startswith(b"<?xml")
    with Image.open(saved[1]) as img:
        assert img.info["svg_preview"] == "true"


def test_svg_warns_when_model_returns_only_a_raster(tmp_path, capsys):
    client, _ = _fake_client([SimpleNamespace(parts=[_image_part()])])
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image("a logo", model="nb3", svg=True, output_dir=str(tmp_path))
    assert [p.suffix for p in saved] == [".png"]
    assert "returned no SVG" in capsys.readouterr().err


# --- JPEG output tests ---


def _jpeg_part():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="JPEG")
    return SimpleNamespace(
        text=None, inline_data=SimpleNamespace(data=buf.getvalue(), mime_type="image/jpeg")
    )


def test_jpeg_converts_non_jpeg_image(tmp_path):
    buf = io.BytesIO()
    Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(buf, format="PNG")
    part = SimpleNamespace(
        text=None, inline_data=SimpleNamespace(data=buf.getvalue(), mime_type="image/png")
    )
    client, _ = _fake_client([SimpleNamespace(parts=[part])])
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image("a cat", output_format="jpeg", output_dir=str(tmp_path))
    assert [p.suffix for p in saved] == [".jpg"]
    with Image.open(saved[0]) as img:
        assert img.format == "JPEG"
        assert img.mode == "RGB"


def test_jpeg_bytes_from_model_are_written_unchanged(tmp_path):
    part = _jpeg_part()
    client, _ = _fake_client([SimpleNamespace(parts=[part])])
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image("a cat", output_format="jpeg", output_dir=str(tmp_path))
    assert saved[0].suffix == ".jpg"
    assert saved[0].read_bytes() == part.inline_data.data


def test_jpeg_rejected_with_transparent():
    with pytest.raises(ValueError, match="jpeg cannot be combined with --transparent"):
        core.generate_image("a sticker", model="nb3", output_format="jpeg", transparent=True)


@pytest.mark.parametrize("preview", [_jpeg_part, _image_part])
def test_svg_with_jpeg_format_keeps_preview_numbering(tmp_path, capsys, preview):
    responses = [
        SimpleNamespace(parts=[_svg_part(), preview()]),
        SimpleNamespace(parts=[_svg_part(), preview()]),
    ]
    client, _ = _fake_client(responses)
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image(
            "a logo", model="nb3", svg=True, number=2,
            output_format="jpeg", output_dir=str(tmp_path),
        )
    names = [p.name.split("_", 3)[3] for p in saved]
    assert names == ["1.svg", "1.jpg", "2.svg", "2.jpg"]
    assert capsys.readouterr().out.count("(SVG preview)") == 2


# --- Custom dimension tests ---


def test_custom_dimensions_leave_aspect_ratio_unset(tmp_path):
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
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
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image("a cat", model="nb3", output_dir=str(tmp_path))
    assert calls[0]["config"].image_config.aspect_ratio == "1:1"
    with Image.open(saved[0]) as img:
        assert img.info["aspect_ratio"] == "1:1"


def test_custom_dimensions_rejected_with_aspect_ratio():
    with pytest.raises(ValueError, match="cannot be combined with --aspect"):
        core.generate_image("a cat", model="nb3", image_size="1024x768", aspect_ratio="4:3")


@pytest.mark.parametrize("size", ["511x1024", "1024x511", "2049x1024", "1024x2049"])
def test_custom_dimensions_out_of_range_rejected(size):
    with pytest.raises(ValueError, match="out of range"):
        core.generate_image("a cat", model="nb3", image_size=size)


@pytest.mark.parametrize("size", ["512x512", "2048x2048"])
def test_custom_dimensions_range_is_inclusive(tmp_path, size):
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image("a cat", model="nb3", image_size=size, output_dir=str(tmp_path))
    assert calls[0]["config"].image_config.image_size == size


@pytest.mark.parametrize("model", [m for m in core.MODEL_SPECS if m != "nb3"])
def test_custom_dimensions_rejected_for_unsupported_models(model):
    with pytest.raises(ValueError, match="Custom dimensions are not supported"):
        core.generate_image("a cat", model=model, image_size="1024x768")


def test_custom_dimensions_rejected_with_svg():
    with pytest.raises(ValueError, match="'1024x768' is not supported with --svg"):
        core.generate_image("a logo", model="nb3", svg=True, image_size="1024x768")


# --- Mask editing tests ---


def _mask_files(tmp_path, base_size=(8, 8), mask_size=(8, 8), mask_format="PNG", white=True):
    base = tmp_path / "base.jpg"
    Image.new("RGB", base_size, "blue").save(base)
    mask = tmp_path / ("mask.png" if mask_format == "PNG" else "mask.jpg")
    mask_image = Image.new("L", mask_size, 0)
    if white:
        mask_image.putpixel((0, 0), 255)
    mask_image.save(mask, format=mask_format)
    return base, mask


def test_mask_edit_labels_base_and_mask_parts(tmp_path):
    base, mask = _mask_files(tmp_path)
    extra = tmp_path / "extra.png"
    Image.new("RGB", (4, 4), "green").save(extra)
    client, calls = _fake_client()
    client.vertexai = False
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image(
            "add a balloon", model="nb3", images=[base, extra], mask=mask,
            output_dir=str(tmp_path / "out"),
        )
    contents = calls[0]["contents"]
    assert contents[0] == "add a balloon"
    base_part, mask_part = contents[1], contents[2]
    assert base_part.image_metadata.reference_type == core.types.ImageReferenceType.BASE_IMAGE
    assert base_part.inline_data.data == base.read_bytes()
    assert base_part.inline_data.mime_type == "image/jpeg"
    assert mask_part.image_metadata.reference_type == core.types.ImageReferenceType.MASK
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
    base, mask = _mask_files(tmp_path, **kwargs)
    with (
        patch.object(core, "_create_client") as mock_client,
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
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image(
            "add a balloon", model="nb3", images=[base], mask=mask, output_dir=str(tmp_path / "o")
        )
    assert len(calls) == 1


def test_mask_requirements(tmp_path):
    base, mask = _mask_files(tmp_path)
    with pytest.raises(ValueError, match="Mask not found"):
        core.generate_image("x", model="nb3", images=[base], mask=tmp_path / "nope.png")
    with pytest.raises(ValueError, match="--mask needs a base image"):
        core.generate_image("x", model="nb3", mask=mask)
    with pytest.raises(ValueError, match="--mask needs a base image"):
        core.generate_image(
            "x", model="nb3", images=["https://youtu.be/abc123", base], mask=mask
        )
    with pytest.raises(ValueError, match="--mask cannot be combined with --upscale"):
        core.generate_image("", model="nb3", images=[base], mask=mask, upscale=True)
    with pytest.raises(ValueError, match="--mask cannot be combined with --svg"):
        core.generate_image("x", model="nb3", images=[base], mask=mask, svg=True)


def test_mask_rejects_base_with_transparent_pixels(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 0)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    with pytest.raises(ValueError, match="transparent pixels"):
        core.generate_image("x", model="nb3", images=[base], mask=mask)


def test_mask_accepts_opaque_rgba_base_and_transparent_output(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 255)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image(
            "x", model="nb3", images=[base], mask=mask, transparent=True,
            output_dir=str(tmp_path / "o"),
        )
    assert calls[0]["config"].image_config.background == core.types.Background.TRANSPARENT


@pytest.mark.parametrize("model", [m for m in core.MODEL_SPECS if m != "nb3"])
def test_mask_and_upscale_rejected_for_unsupported_models(tmp_path, model):
    base, mask = _mask_files(tmp_path)
    with pytest.raises(ValueError, match="--mask is not supported"):
        core.generate_image("x", model=model, images=[base], mask=mask)
    with pytest.raises(ValueError, match="--upscale is not supported"):
        core.generate_image("", model=model, images=[base], upscale=True)


# --- Upscale tests ---


def test_upscale_sends_images_without_prompt_or_aspect(tmp_path):
    refs = []
    for name in ("a.png", "b.png"):
        refs.append(tmp_path / name)
        Image.new("RGB", (4, 4), "green").save(refs[-1])
    client, calls = _fake_client([SimpleNamespace(parts=[_image_part("red"), _image_part("blue")])])
    client.vertexai = False
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image(
            "", model="nb3", images=refs, upscale=True, image_size="4K",
            output_dir=str(tmp_path / "out"),
        )
    contents = calls[0]["contents"]
    assert len(contents) == 2
    assert all(isinstance(item, Image.Image) for item in contents)
    config = calls[0]["config"]
    assert config.image_config.task == core.types.ImageTask.UPSCALE
    assert config.image_config.image_size == "4K"
    assert config.image_config.aspect_ratio is None
    assert config.http_options.api_version == "v1alpha"
    assert [p.name.split("_", 3)[3] for p in saved] == ["1.png", "2.png"]
    with Image.open(saved[0]) as img:
        assert img.info["upscale"] == "true"
        assert "prompt" not in img.info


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
        core.generate_image(**args)


# --- Video and PDF input tests ---


def test_youtube_url_is_sent_as_file_data(tmp_path):
    url = "https://www.youtube.com/watch?v=abc123"
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image("a poster", model="nb3", images=[url], output_dir=str(tmp_path))
    part = calls[0]["contents"][1]
    assert part.file_data.file_uri == url
    assert part.file_data.mime_type == "video/mp4"
    assert calls[0]["config"].http_options is None


@pytest.mark.parametrize(
    ("name", "mime_type", "model"),
    [("clip.mp4", "video/mp4", "nb21"), ("clip.mov", "video/quicktime", "flash-lite"),
     ("report.pdf", "application/pdf", "flash"), ("report.pdf", "application/pdf", "pro")],
)
def test_local_video_and_pdf_are_sent_inline(tmp_path, name, mime_type, model):
    media = tmp_path / name
    media.write_bytes(b"not really media")
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image("a poster", model=model, images=[media], output_dir=str(tmp_path))
    part = calls[0]["contents"][1]
    assert part.inline_data.data == b"not really media"
    assert part.inline_data.mime_type == mime_type


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_video_rejected_for_unsupported_models(tmp_path, model):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    with pytest.raises(ValueError, match="Video inputs are not supported"):
        core.generate_image("a poster", model=model, images=[clip])
    with pytest.raises(ValueError, match="Video inputs are not supported"):
        core.generate_image("a poster", model=model, images=["https://youtu.be/abc123"])


@pytest.mark.parametrize(
    "url",
    ["https://example.com/cat.png", "https://notyoutube.com/watch?v=a", "https://youtube.com.evil.test/a"],
)
def test_non_youtube_url_rejected(url):
    with pytest.raises(ValueError, match="Only YouTube URLs are accepted"):
        core.generate_image("a poster", model="nb3", images=[url])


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
    client, calls = _fake_client()
    with patch.object(core, "_create_client", return_value=client):
        core.generate_image("a poster", model="nb3", images=[url], output_dir=str(tmp_path))
    assert calls[0]["contents"][1].file_data.file_uri == url


@pytest.mark.parametrize(
    ("name", "message"), [("gone.mp4", "Video not found"), ("gone.pdf", "PDF not found")]
)
def test_missing_video_or_pdf_named_correctly(tmp_path, name, message):
    with pytest.raises(ValueError, match=message):
        core.generate_image("a poster", model="nb3", images=[tmp_path / name])


def test_video_capability_per_model():
    assert core.models_supporting(lambda s: s.supports_video) == [
        "flash2", "flash-lite", "nb21", "nb3"
    ]


# --- Authentication precedence tests ---


def test_create_client_prefers_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)

    with patch.object(core.genai, "Client") as mock_client:
        core._create_client()

    mock_client.assert_called_once_with(api_key="test-key")


def test_create_client_forces_vertex_when_env_set(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    fake_creds = object()

    with (
        patch("google.auth.default", return_value=(fake_creds, "adc-proj")),
        patch.object(core.genai, "Client") as mock_client,
    ):
        core._create_client()

    mock_client.assert_called_once_with(
        vertexai=True,
        project="my-proj",
        location="us-central1",
        credentials=fake_creds,
    )


def test_create_client_falls_back_to_adc_project_and_global_location(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    fake_creds = object()

    with (
        patch("google.auth.default", return_value=(fake_creds, "adc-proj")),
        patch.object(core.genai, "Client") as mock_client,
    ):
        core._create_client()

    mock_client.assert_called_once_with(
        vertexai=True,
        project="adc-proj",
        location="global",
        credentials=fake_creds,
    )


def test_create_client_raises_when_no_credentials(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)

    with (
        patch(
            "google.auth.default",
            side_effect=google.auth.exceptions.DefaultCredentialsError("missing"),
        ),
        pytest.raises(ValueError, match="No credentials found"),
    ):
        core._create_client()


def test_create_client_raises_when_adc_missing_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    with (
        patch("google.auth.default", return_value=(object(), None)),
        pytest.raises(ValueError, match="no project is set"),
    ):
        core._create_client()


# --- Generation & saving tests ---


def test_none_response_parts_handled_gracefully(tmp_path, capsys):
    client, _ = _fake_client(responses=[SimpleNamespace(parts=None)])

    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image("blocked prompt", output_dir=str(tmp_path))

    assert saved == []
    assert "No images were generated" in capsys.readouterr().out


def test_png_metadata_includes_all_fields(tmp_path):
    client, calls = _fake_client()

    with patch.object(core, "_create_client", return_value=client):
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
        assert img.info["model"] == core.MODELS["nb21"]
        assert img.info["aspect_ratio"] == "16:9"
        assert img.info["temperature"] == "0.7"
        assert img.info["image_size"] == "4K"
        assert img.info["thinking_level"] == "high"
        assert img.info["google_search"] == "true"


@pytest.mark.parametrize("level", ["minimal", "medium"])
def test_thinking_level_emits_no_sdk_warning(tmp_path, recwarn, level):
    client, calls = _fake_client()

    with patch.object(core, "_create_client", return_value=client):
        core.generate_image(
            prompt="a lighthouse",
            model="nb21",
            output_dir=str(tmp_path),
            thinking_level=level,
        )

    assert not recwarn
    assert calls[0]["config"].thinking_config.thinking_level.value == level.upper()


def test_thought_parts_are_skipped(tmp_path, capsys):
    thought_text = SimpleNamespace(thought=True, text="planning layout...", inline_data=None)
    thought_image = SimpleNamespace(
        thought=True,
        text=None,
        inline_data=SimpleNamespace(data=_png_bytes("yellow"), mime_type="image/png"),
        as_image=lambda: SimpleNamespace(image_bytes=_png_bytes("yellow")),
    )
    final_image = _image_part("blue")
    client, _ = _fake_client(
        responses=[SimpleNamespace(parts=[thought_text, thought_image, final_image])]
    )

    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image("a blue square", output_dir=str(tmp_path))

    assert len(saved) == 1
    assert "planning layout" not in capsys.readouterr().out


def test_webp_output_format(tmp_path):
    client, _ = _fake_client()

    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image(
            prompt="a crystal ball",
            output_dir=str(tmp_path),
            output_format="webp",
        )

    assert len(saved) == 1
    assert saved[0].suffix == ".webp"
    with Image.open(saved[0]) as img:
        assert img.format == "WEBP"


def test_webp_falls_back_to_png_when_image_exceeds_webp_limit(tmp_path, capsys):
    buf = io.BytesIO()
    Image.new("RGB", (core.WEBP_MAX_DIMENSION + 1, 2), "red").save(buf, format="PNG")
    data = buf.getvalue()
    part = SimpleNamespace(
        text=None,
        inline_data=SimpleNamespace(data=data, mime_type="image/png"),
        as_image=lambda: SimpleNamespace(image_bytes=data),
    )
    client, _ = _fake_client([SimpleNamespace(parts=[part])])
    with patch.object(core, "_create_client", return_value=client):
        saved = core.generate_image(
            "a skyline", model="nb3", aspect_ratio="8:1", image_size="8K",
            output_format="webp", output_dir=str(tmp_path),
        )
    assert [p.suffix for p in saved] == [".png"]
    with Image.open(saved[0]) as img:
        assert img.format == "PNG"
        assert img.info["model"] == core.MODELS["nb3"]
    assert "saving as PNG instead" in capsys.readouterr().err


def test_multiple_images_and_deprecation_warning(tmp_path, capsys):
    client, calls = _fake_client(
        responses=[
            SimpleNamespace(parts=[_image_part("red")]),
            SimpleNamespace(parts=[_image_part("blue")]),
        ]
    )

    with patch.object(core, "_create_client", return_value=client):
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
    captured = capsys.readouterr()
    assert "deprecated by Google" in captured.err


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

    client, _ = _fake_client(responses=[RuntimeError("API failure")])

    with (
        patch.object(core, "_create_client", return_value=client),
        patch.object(core.Image, "open", side_effect=tracking_open),
        pytest.raises(RuntimeError, match="API failure"),
    ):
        core.generate_image("edit this", images=[ref_path], output_dir=str(tmp_path))

    assert len(opened_fps) == 1
    assert opened_fps[0].closed
