"""Reading the input files: what is sent for each, and which are refused before a client exists."""

import io
from unittest.mock import Mock

import pytest
from PIL import Image

from gemini_imagegen import ImageRequest, RequestError, generate
from tests.helpers import fake_client, mask_files


def sent(tmp_path, *args, **kwargs):
    """The parts generate() sends for the inputs of ImageRequest(*args, **kwargs)."""
    client, calls = fake_client()
    generate(ImageRequest(*args, **kwargs), tmp_path / "out", client=client)
    _prompt, *parts = calls[0]["contents"]
    return parts


def blob(tmp_path, path):
    """The inline data sent for one image input."""
    (part,) = sent(tmp_path, "edit this", inputs=[path])
    return part.inline_data


# --- images ---


def test_png_jpeg_and_webp_are_sent_as_the_files_own_bytes(tmp_path):
    # Re-encoding would drop the EXIF orientation and send a phone photo sideways.
    photo = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (8, 4), "blue").save(photo, exif=exif)
    webp = tmp_path / "no_extension"
    Image.new("RGB", (4, 4), "green").save(webp, format="WEBP")
    png = tmp_path / "drawing.png"
    Image.new("RGB", (4, 4), "red").save(png)

    parts = sent(tmp_path, "edit this", inputs=[photo, webp, png])

    assert [part.inline_data.data for part in parts] == [
        photo.read_bytes(),
        webp.read_bytes(),
        png.read_bytes(),
    ]
    assert [part.inline_data.mime_type for part in parts] == [
        "image/jpeg",
        "image/webp",
        "image/png",
    ]
    assert all(part.image_metadata is None for part in parts)


def test_a_cameras_multi_picture_jpeg_is_sent_as_a_jpeg(tmp_path):
    photo = tmp_path / "stereo.jpg"
    frames = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
    frames[0].save(photo, format="MPO", save_all=True, append_images=frames[1:])
    sent_blob = blob(tmp_path, photo)
    assert sent_blob.data == photo.read_bytes()
    assert sent_blob.mime_type == "image/jpeg"


@pytest.mark.parametrize(("brand", "mime_type"), [(b"heic", "image/heic"), (b"mif1", "image/heif")])
def test_a_heif_photo_is_sent_as_it_is_without_being_opened(tmp_path, brand, mime_type):
    photo = tmp_path / "IMG_0001.HEIC"
    photo.write_bytes(b"\x00\x00\x00\x18ftyp" + brand + b"\x00" * 32)
    sent_blob = blob(tmp_path, photo)
    assert sent_blob.data == photo.read_bytes()
    assert sent_blob.mime_type == mime_type


def test_an_image_in_another_format_is_sent_as_png_the_way_it_is_displayed(tmp_path):
    scan = tmp_path / "scan.tiff"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 8x4, displayed 4x8
    Image.new("RGB", (8, 4), "blue").save(scan, exif=exif)
    sent_blob = blob(tmp_path, scan)
    assert sent_blob.mime_type == "image/png"
    with Image.open(io.BytesIO(sent_blob.data)) as png:
        assert png.format == "PNG"
        assert png.size == (4, 8)


@pytest.mark.parametrize(("mode", "sent_mode"), [("CMYK", "RGB"), ("F", "RGB"), ("I;16", "I;16")])
def test_a_mode_png_cannot_hold_is_converted(tmp_path, mode, sent_mode):
    scan = tmp_path / "scan.tiff"
    Image.new(mode, (8, 8)).save(scan)
    with Image.open(io.BytesIO(blob(tmp_path, scan).data)) as png:
        assert png.format == "PNG"
        assert png.mode == sent_mode


def test_file_that_is_not_an_image_rejected(tmp_path):
    fake = tmp_path / "notes.txt"
    fake.write_text("not a picture")
    message = r"Cannot read image .*notes\.txt: it is not an image\. Inputs are images, PDFs"
    with pytest.raises(RequestError, match=message):
        sent(tmp_path, "a cat", inputs=[fake])


def test_directory_is_not_an_input(tmp_path):
    with pytest.raises(RequestError, match=r"Cannot read image .*: Is a directory"):
        sent(tmp_path, "a cat", inputs=[tmp_path])


def test_an_image_too_large_to_convert_is_rejected(tmp_path, monkeypatch):
    big = tmp_path / "big.bmp"
    Image.new("RGB", (8, 8), "green").save(big)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(RequestError, match=r"Cannot read image .*big\.bmp"):
        sent(tmp_path, "a cat", inputs=[big])


def test_an_image_sent_as_it_is_is_not_opened_so_has_no_size_limit_here(tmp_path, monkeypatch):
    big = tmp_path / "big.png"
    Image.new("RGB", (8, 8), "green").save(big)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    monkeypatch.setattr(Image, "open", Mock(side_effect=AssertionError("opened")))
    [part] = sent(tmp_path, "a cat", inputs=[big])
    assert part.inline_data.data == big.read_bytes()


def test_file_that_cannot_be_read_rejected(tmp_path, monkeypatch):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (8, 8), "green").save(photo)

    def denied(_path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(type(photo), "read_bytes", denied)
    with pytest.raises(RequestError, match=r"Cannot read image .*photo\.png: Permission denied"):
        sent(tmp_path, "a cat", inputs=[photo])


# --- videos and PDFs ---


@pytest.mark.parametrize(
    ("name", "mime_type", "model"),
    [
        ("clip.mp4", "video/mp4", "nb21"),
        ("clip.mov", "video/quicktime", "flash-lite"),
        ("report.pdf", "application/pdf", "pro"),
    ],
)
def test_local_video_and_pdf_are_sent_inline(tmp_path, name, mime_type, model):
    media = tmp_path / name
    media.write_bytes(b"not really media")
    (part,) = sent(tmp_path, "a poster", model=model, inputs=[media])
    assert part.inline_data.data == b"not really media"
    assert part.inline_data.mime_type == mime_type


def test_youtube_url_is_sent_as_file_data(tmp_path):
    url = "https://www.youtube.com/watch?v=abc123"
    (part,) = sent(tmp_path, "a poster", inputs=[url])
    assert part.file_data.file_uri == url
    assert part.file_data.mime_type == "video/mp4"


@pytest.mark.parametrize(
    ("name", "message"), [("gone.mp4", "Video not found"), ("gone.pdf", "PDF not found")]
)
def test_missing_video_or_pdf_named_correctly(tmp_path, name, message):
    with pytest.raises(RequestError, match=message):
        sent(tmp_path, "a poster", model="nb3", inputs=[tmp_path / name])


# --- the two images of a mask edit ---


def test_missing_base_image_or_mask_is_named(tmp_path):
    base, mask = mask_files(tmp_path)
    with pytest.raises(RequestError, match="Mask not found"):
        sent(tmp_path, "x", inputs=[base], mask=tmp_path / "nope.png")
    with pytest.raises(RequestError, match="Image not found"):
        sent(tmp_path, "x", inputs=[tmp_path / "nope.jpg"], mask=mask)


def test_heif_base_image_is_refused_as_one_whose_size_cannot_be_read(tmp_path):
    _, mask = mask_files(tmp_path)
    photo = tmp_path / "IMG_0001.HEIC"
    photo.write_bytes(b"\x00\x00\x00\x18ftypheic" + bytes(64))
    with pytest.raises(RequestError, match=r"cannot be a HEIC or HEIF file: .*IMG_0001\.HEIC"):
        sent(tmp_path, "add a balloon", inputs=[photo], mask=mask)


def test_unreadable_mask_is_named(tmp_path):
    base, mask = mask_files(tmp_path)
    mask.write_text("not a picture")
    with pytest.raises(RequestError, match=r"Cannot read mask .*mask\.png: it is not an image\.$"):
        sent(tmp_path, "add a balloon", inputs=[base], mask=mask)


def test_mask_rejects_base_with_transparent_pixels(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 0)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    with pytest.raises(RequestError, match="transparent pixels"):
        sent(tmp_path, "x", inputs=[base], mask=mask)


def test_mask_size_is_compared_after_exif_rotation(tmp_path):
    base = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 8x4, displayed 4x8
    Image.new("RGB", (8, 4), "blue").save(base, exif=exif)
    mask = tmp_path / "mask.png"
    Image.new("L", (4, 8), 255).save(mask)
    sent(tmp_path, "add a balloon", inputs=[base], mask=mask)


def test_mask_accepts_an_opaque_rgba_base_and_transparent_output(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGBA", (8, 8), (0, 0, 255, 255)).save(base)
    mask = tmp_path / "mask.png"
    Image.new("L", (8, 8), 255).save(mask)
    sent(tmp_path, "x", inputs=[base], mask=mask, transparent=True)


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
        sent(tmp_path, "add a balloon", inputs=[base], mask=mask)
