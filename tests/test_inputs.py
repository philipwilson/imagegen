"""Tests of the input files: how each is sent, and which are rejected."""

import io
import struct
import zlib
from unittest.mock import Mock

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import ImageRequest, RequestError, formats, generate, parts
from tests.helpers import fake_client, mask_files, png_bytes, text_moved_after_pixels


def sent(tmp_path, *args, **kwargs):
    """Return the parts sent for the inputs of ImageRequest(*args, **kwargs)."""
    client, calls = fake_client()
    generate(ImageRequest(*args, **kwargs), tmp_path / "out", client=client)
    _prompt, *parts = calls[0]["contents"]
    return parts


def blob(tmp_path, path):
    """Return the inline data sent for one image input."""
    (part,) = sent(tmp_path, "edit this", inputs=[path])
    return part.inline_data


# --- images ---


def test_png_jpeg_and_webp_are_sent_as_the_files_own_bytes(tmp_path):
    # Re-encoding would lose the EXIF orientation and send a phone photo sideways.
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


def test_a_scan_in_16_bits_is_sent_with_its_brightness(tmp_path):
    scan = tmp_path / "scan.tiff"
    Image.new("I;16B", (8, 8), 1000).save(scan)  # big-endian, as some scanners write it
    with Image.open(io.BytesIO(blob(tmp_path, scan).data)) as png:
        assert (png.format, png.getpixel((0, 0))) == ("PNG", 1000)


def test_a_converted_image_is_turned_the_way_its_exif_data_says(tmp_path):
    # Uses AVIF, because Pillow already rotates a TIFF when loading it.
    Image.init()
    if "AVIF" not in Image.SAVE:
        pytest.skip("this Pillow cannot write AVIF")
    photo = tmp_path / "photo.avif"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored 64x32, displayed 32x64
    Image.new("RGB", (64, 32), "blue").save(photo, exif=exif)
    with Image.open(io.BytesIO(blob(tmp_path, photo).data)) as png:
        assert png.size == (32, 64)


def test_a_damaged_image_is_a_request_error_however_pillow_reports_it(tmp_path):
    # For this header, Pillow raises ValueError and not OSError.
    damaged = tmp_path / "scan.ppm"
    damaged.write_bytes(b"P6\n64\x0448\n255\n" + bytes(64 * 48 * 3))
    with pytest.raises(RequestError, match=r"Cannot read image .*scan\.ppm: "):
        sent(tmp_path, "a cat", inputs=[damaged])


def test_a_riff_file_that_is_not_webp_is_not_sent_as_one(tmp_path):
    sound = tmp_path / "sound"
    sound.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(32))
    with pytest.raises(RequestError, match="it is not an image"):
        sent(tmp_path, "a cat", inputs=[sound])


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


def test_a_heif_base_image_is_sent_unopened_and_its_mask_left_to_the_api(tmp_path):
    # Pillow cannot read its size, but the API accepted one as a base image.
    _, mask = mask_files(tmp_path, mask_size=(3, 5))
    photo = tmp_path / "IMG_0001.HEIC"
    photo.write_bytes(b"\x00\x00\x00\x18ftypheic" + bytes(64))
    base_part, mask_part = sent(tmp_path, "add a balloon", inputs=[photo], mask=mask)
    assert base_part.inline_data.data == photo.read_bytes()
    assert base_part.inline_data.mime_type == "image/heic"
    assert mask_part.inline_data.data == mask.read_bytes()


def test_a_mask_is_still_checked_for_white_when_its_base_image_is_heif(tmp_path):
    _, mask = mask_files(tmp_path, white=False)
    photo = tmp_path / "IMG_0001.HEIC"
    photo.write_bytes(b"\x00\x00\x00\x18ftypheic" + bytes(64))
    with pytest.raises(RequestError, match="no white pixels"):
        sent(tmp_path, "add a balloon", inputs=[photo], mask=mask)


@pytest.mark.parametrize(("brightest", "accepted"), [(127, False), (128, True)])
def test_a_mask_pixel_counts_as_white_above_mid_grey(tmp_path, brightest, accepted):
    base, mask = mask_files(tmp_path)
    Image.new("L", (8, 8), brightest).save(mask)
    if accepted:
        sent(tmp_path, "add a balloon", inputs=[base], mask=mask)
    else:
        with pytest.raises(RequestError, match="no white pixels"):
            sent(tmp_path, "add a balloon", inputs=[base], mask=mask)


@pytest.mark.parametrize(
    ("brightest", "accepted"), [(1000, False), (32767, False), (32768, True), (65535, True)]
)
def test_a_mask_in_16_bits_is_checked_for_white_too(tmp_path, brightest, accepted):
    base, mask = mask_files(tmp_path)
    Image.new("I;16", (8, 8), brightest).save(mask)
    if accepted:
        _, mask_part = sent(tmp_path, "add a balloon", inputs=[base], mask=mask)
        assert mask_part.inline_data.data == mask.read_bytes()
    else:
        with pytest.raises(RequestError, match="no white pixels"):
            sent(tmp_path, "add a balloon", inputs=[base], mask=mask)


def text_called_transparency() -> PngInfo:
    text = PngInfo()
    text.add_text("transparency", "false")
    return text


@pytest.mark.parametrize("is_after_pixels", [False, True])
@pytest.mark.parametrize("mode", ["1", "L", "P", "RGB", "RGBA", "I;16"])
def test_a_text_entry_called_transparency_is_not_taken_for_a_colour(
    tmp_path, mode, is_after_pixels
):
    white = Image.new("RGB", (8, 8), "white").convert(mode) if mode != "I;16" else None
    image = tmp_path / "white.png"
    (white or Image.new(mode, (8, 8), 65535)).save(image, pnginfo=text_called_transparency())
    if is_after_pixels:
        text_moved_after_pixels(image)
    # As the base image and as the mask.
    sent(tmp_path, "add a balloon", inputs=[image], mask=image)


@pytest.mark.parametrize("kind", [b"tEXt", b"zTXt"])
def test_a_text_entry_called_transparency_can_lack_a_value(tmp_path, kind):
    base, mask = tmp_path / "base.png", mask_files(tmp_path)[1]
    entry = kind + b"transparency"
    chunk = struct.pack(">I", 12) + entry + struct.pack(">I", zlib.crc32(entry))
    png = png_bytes(size=(8, 8))
    end_of_header = 33
    base.write_bytes(png[:end_of_header] + chunk + png[end_of_header:])
    with Image.open(base) as image:
        assert image.info["transparency"] == ""  # so Pillow does accept it
    sent(tmp_path, "add a balloon", inputs=[base], mask=mask)


@pytest.mark.parametrize("is_after_pixels", [False, True])
def test_a_text_entry_called_transparency_does_not_hide_the_colour(tmp_path, is_after_pixels):
    base, mask = tmp_path / "base.png", mask_files(tmp_path)[1]
    text = text_called_transparency()
    Image.new("RGB", (8, 8), "red").save(base, pnginfo=text, transparency=(255, 0, 0))
    if is_after_pixels:
        text_moved_after_pixels(base)
    with pytest.raises(RequestError, match="transparent pixels"):
        sent(tmp_path, "add a balloon", inputs=[base], mask=mask)


def test_a_check_on_a_mask_is_not_reported_as_a_file_that_cannot_be_read(tmp_path):
    base, mask = mask_files(tmp_path, mask_format="JPEG")
    with pytest.raises(RequestError) as exc:
        sent(tmp_path, "add a balloon", inputs=[base], mask=mask)
    assert str(exc.value).startswith("The mask must be a PNG file")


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


@pytest.mark.parametrize(("transparent", "accepted"), [(32768, False), (65535, True)])
def test_mask_checks_a_16_bit_base_for_the_colour_it_marks_transparent(
    tmp_path, transparent, accepted
):
    base, mask = tmp_path / "base.png", mask_files(tmp_path)[1]
    Image.new("I;16", (8, 8), 32768).save(base, transparency=transparent)
    if accepted:
        sent(tmp_path, "x", inputs=[base], mask=mask)
    else:
        with pytest.raises(RequestError, match="transparent pixels"):
            sent(tmp_path, "x", inputs=[base], mask=mask)


@pytest.mark.parametrize(
    ("orientation", "displayed"),
    [(1, (8, 4)), (3, (8, 4)), (5, (4, 8)), (6, (4, 8)), (7, (4, 8)), (8, (4, 8))],
)
def test_mask_size_is_compared_after_exif_rotation(tmp_path, orientation, displayed):
    base = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.new("RGB", (8, 4), "blue").save(base, exif=exif)  # stored 8x4
    mask = tmp_path / "mask.png"
    Image.new("L", displayed, 255).save(mask)
    sent(tmp_path, "add a balloon", inputs=[base], mask=mask)
    Image.new("L", displayed[::-1], 255).save(mask)
    with pytest.raises(RequestError, match="they must match exactly"):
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


SAMPLES = {
    "a PNG": (png_bytes(), "png", "image/png"),
    "a JPEG": (b"\xff\xd8\xff\xe0" + bytes(16), "jpeg", "image/jpeg"),
    "a WebP": (b"RIFF\x10\x00\x00\x00WEBPVP8 ", "webp", "image/webp"),
    "a HEIC photo": (b"\x00\x00\x00\x18ftypheic" + bytes(8), None, "image/heic"),
    "a signature cut short": (b"\x89PNG\r\n", None, None),
    "a TIFF": (b"II*\x00" + bytes(16), None, None),
}


@pytest.mark.parametrize("sample", SAMPLES)
def test_a_file_is_known_the_same_way_whether_it_is_sent_or_saved(sample):
    data, saved_as, sent_as = SAMPLES[sample]
    known = formats.format_holding(data)
    assert (known.name if known else None) == saved_as
    assert parts._passthrough_mime_type(data) == sent_as


def test_a_format_that_is_only_written_is_not_sent_as_it_is(monkeypatch):
    only_written = formats.format_named("png")._replace(input_mime_type=None)
    monkeypatch.setitem(formats._FORMATS, "png", only_written)
    assert parts._passthrough_mime_type(png_bytes()) is None
