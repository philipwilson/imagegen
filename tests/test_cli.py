"""Tests for gemini-imagegen and gemini-imageinfo CLIs."""

from pathlib import Path
from unittest.mock import patch

import httpx2
import pytest
from google.genai import errors as genai_errors
from helpers import fake_client
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import cli, core, info
from gemini_imagegen.request import ImageRequest


def _run_cli(monkeypatch, argv):
    monkeypatch.setattr("sys.argv", ["gemini-imagegen", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code


def test_cli_positional_prompt_forwards_arguments(monkeypatch, tmp_path):
    out_file = tmp_path / "gemini_1.png"
    with patch.object(cli, "generate", return_value=[out_file]) as mock_gen:
        code = _run_cli(
            monkeypatch,
            [
                "A mountain at dawn",
                "--model",
                "nb21",
                "--aspect",
                "16:9",
                "--image-size",
                "2K",
                "-n",
                "2",
                "-t",
                "1.1",
                "--format",
                "webp",
                "--thinking",
                "high",
                "--search",
                "-o",
                str(tmp_path),
            ],
        )

    assert code == 0
    request = ImageRequest(
        prompt="A mountain at dawn",
        model="nb21",
        aspect_ratio="16:9",
        number=2,
        temperature=1.1,
        output_format="webp",
        image_size="2K",
        thinking_level="high",
        google_search=True,
    )
    mock_gen.assert_called_once_with(request, str(tmp_path))


def test_cli_forwards_transparent_and_svg(monkeypatch, tmp_path):
    with patch.object(cli, "generate", return_value=[tmp_path / "a.svg"]) as mock_gen:
        code = _run_cli(monkeypatch, ["A logo", "--transparent", "--svg"])
    assert code == 0
    assert mock_gen.call_args.args[0].transparent is True
    assert mock_gen.call_args.args[0].svg is True


def test_cli_forwards_custom_dimensions_without_aspect(monkeypatch, tmp_path):
    with patch.object(cli, "generate", return_value=[tmp_path / "a.png"]) as mock_gen:
        code = _run_cli(monkeypatch, ["A thumbnail", "--image-size", "1280x720"])
    assert code == 0
    assert mock_gen.call_args.args[0].image_size == "1280x720"
    assert mock_gen.call_args.args[0].aspect_ratio is None


def test_cli_rejects_malformed_image_size(monkeypatch, capsys):
    with patch.object(cli, "generate") as mock_gen:
        code = _run_cli(monkeypatch, ["A cat", "--image-size", "1024X768"])
    assert code == 2
    assert "WIDTHxHEIGHT" in capsys.readouterr().err
    mock_gen.assert_not_called()


def test_cli_forwards_jpeg_format(monkeypatch, tmp_path):
    with patch.object(cli, "generate", return_value=[tmp_path / "a.jpg"]) as mock_gen:
        code = _run_cli(monkeypatch, ["A cat", "--format", "jpeg"])
    assert code == 0
    assert mock_gen.call_args.args[0].output_format == "jpeg"


def test_cli_forwards_mask_and_url_input(monkeypatch, tmp_path):
    url = "https://www.youtube.com/watch?v=abc123"
    with patch.object(cli, "generate", return_value=[tmp_path / "a.png"]) as mock_gen:
        code = _run_cli(
            monkeypatch, ["Add a balloon", "-i", "photo.jpg", "-i", url, "--mask", "sky.png"]
        )
    assert code == 0
    assert mock_gen.call_args.args[0].images == ("photo.jpg", url)
    assert mock_gen.call_args.args[0].mask == Path("sky.png")
    assert mock_gen.call_args.args[0].upscale is False


def test_cli_upscale_needs_no_prompt(monkeypatch, tmp_path):
    with patch.object(cli, "generate", return_value=[tmp_path / "a.png"]) as mock_gen:
        code = _run_cli(monkeypatch, ["--upscale", "-i", "photo.jpg", "--image-size", "4K"])
    assert code == 0
    assert mock_gen.call_args.args[0].prompt == ""
    assert mock_gen.call_args.args[0].upscale is True
    assert mock_gen.call_args.args[0].aspect_ratio is None


def test_cli_upscale_rejects_prompt(monkeypatch, capsys):
    with patch.object(cli, "generate") as mock_gen:
        code = _run_cli(monkeypatch, ["--upscale", "-i", "photo.jpg", "Make it sharper"])
    assert code == 2
    assert "--upscale takes no prompt" in capsys.readouterr().err
    mock_gen.assert_not_called()


def test_cli_reads_prompt_from_file(monkeypatch, tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("  A serene garden  \n")

    with patch.object(cli, "generate", return_value=[tmp_path / "out.png"]) as mock_gen:
        code = _run_cli(monkeypatch, ["-f", str(prompt_file)])

    assert code == 0
    assert mock_gen.call_args.args[0].prompt == "A serene garden"


def test_cli_rejects_both_prompt_and_file(monkeypatch, tmp_path, capsys):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("From file")

    code = _run_cli(monkeypatch, ["-f", str(prompt_file), "Inline prompt"])

    assert code == 2
    assert "Cannot specify both" in capsys.readouterr().err


def test_cli_rejects_missing_prompt(monkeypatch, capsys):
    code = _run_cli(monkeypatch, [])
    assert code == 2
    assert "Either provide a prompt" in capsys.readouterr().err


def test_cli_rejects_whitespace_only_prompt(monkeypatch, capsys):
    code = _run_cli(monkeypatch, ["   "])
    assert code == 2
    assert "Either provide a prompt" in capsys.readouterr().err


def test_cli_missing_prompt_file_exits_nonzero(monkeypatch, tmp_path, capsys):
    code = _run_cli(monkeypatch, ["-f", str(tmp_path / "missing.txt")])
    assert code == 1
    assert "File not found" in capsys.readouterr().err


def test_cli_empty_prompt_file_exits_nonzero(monkeypatch, tmp_path, capsys):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n")
    code = _run_cli(monkeypatch, ["-f", str(empty)])
    assert code == 1
    assert "File is empty" in capsys.readouterr().err


def test_cli_exits_1_when_no_images_saved(monkeypatch):
    with patch.object(cli, "generate", return_value=[]):
        code = _run_cli(monkeypatch, ["A cat"])
    assert code == 1


def test_cli_exits_1_on_value_error(monkeypatch, capsys):
    with patch.object(cli, "generate", side_effect=ValueError("bad arg")):
        code = _run_cli(monkeypatch, ["A cat"])
    assert code == 1
    assert "Error: bad arg" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (
            genai_errors.ClientError(
                400, {"error": {"code": 400, "message": "bad thing", "status": "INVALID_ARGUMENT"}}
            ),
            "bad thing",
        ),
        (httpx2.ConnectError("connection refused"), "connection refused"),
        (PermissionError("cannot write output"), "cannot write output"),
    ],
)
def test_cli_reports_expected_failures_in_one_line(monkeypatch, capsys, error, text):
    with patch.object(cli, "generate", side_effect=error):
        code = _run_cli(monkeypatch, ["A cat"])
    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error generating image:")
    assert text in err


def test_cli_lists_files_saved_before_a_failure(monkeypatch, tmp_path, capsys):
    saved = [tmp_path / "gemini_1.png", tmp_path / "gemini_2.png"]
    error = cli.GenerationInterrupted(saved, RuntimeError("503 overloaded"))
    with patch.object(cli, "generate", side_effect=error):
        code = _run_cli(monkeypatch, ["A cat", "-n", "3"])
    assert code == 1
    err = capsys.readouterr().err
    assert "Error generating image: 503 overloaded" in err
    assert "2 file(s) were saved before the failure" in err
    assert str(saved[0]) in err
    assert str(saved[1]) in err


def test_cli_lets_unexpected_errors_propagate(monkeypatch):
    monkeypatch.setattr("sys.argv", ["gemini-imagegen", "A cat"])
    with (
        patch.object(cli, "generate", side_effect=RuntimeError("a bug")),
        pytest.raises(RuntimeError, match="a bug"),
    ):
        cli.main()


def test_cli_prints_progress_and_sends_warnings_to_stderr(monkeypatch, tmp_path, capsys):
    client, calls = fake_client()
    with patch.object(core, "create_client", return_value=client):
        code = _run_cli(monkeypatch, ["A cat", "--model", "flash", "-o", str(tmp_path)])
    assert code == 0
    assert calls[0]["contents"] == ["A cat"]
    captured = capsys.readouterr()
    assert "Generating 1 image(s)..." in captured.out
    assert "  Model: gemini-2.5-flash-image" in captured.out
    assert f"Saved: {tmp_path}" in captured.out
    assert "Saved 1 file(s)" in captured.out
    assert captured.err.startswith("Warning: Model 'flash'")
    assert captured.err.count("\n") == 1


def test_cli_reports_an_invalid_option_without_generating(monkeypatch, capsys):
    with patch.object(cli, "generate") as mock_gen:
        code = _run_cli(monkeypatch, ["A cat", "--model", "flash", "--thinking", "high"])
    assert code == 1
    assert "Error: --thinking is not supported" in capsys.readouterr().err
    mock_gen.assert_not_called()


# --- gemini-imageinfo CLI tests ---


def test_info_prints_png_metadata(monkeypatch, tmp_path, capsys):
    img_path = tmp_path / "meta.png"
    meta = PngInfo()
    meta.add_text("prompt", "a teapot")
    meta.add_text("image_size", "4K")
    Image.new("RGB", (4, 4), "white").save(img_path, pnginfo=meta)

    monkeypatch.setattr("sys.argv", ["gemini-imageinfo", str(img_path)])
    info.main()

    out = capsys.readouterr().out
    assert "prompt: a teapot" in out
    assert "image_size: 4K" in out


def test_info_handles_image_without_metadata(monkeypatch, tmp_path, capsys):
    img_path = tmp_path / "plain.png"
    Image.new("RGB", (4, 4), "white").save(img_path)

    monkeypatch.setattr("sys.argv", ["gemini-imageinfo", str(img_path)])
    with pytest.raises(SystemExit) as exc:
        info.main()

    assert exc.value.code == 0
    assert "No metadata found." in capsys.readouterr().out


def test_info_missing_file_exits_1(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("sys.argv", ["gemini-imageinfo", str(Path(tmp_path) / "nope.png")])
    with pytest.raises(SystemExit) as exc:
        info.main()

    assert exc.value.code == 1
    assert "File not found" in capsys.readouterr().err


def test_info_invalid_image_exits_1(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "not_an_image.png"
    bad.write_text("garbage")

    monkeypatch.setattr("sys.argv", ["gemini-imageinfo", str(bad)])
    with pytest.raises(SystemExit) as exc:
        info.main()

    assert exc.value.code == 1
    assert "Error opening image" in capsys.readouterr().err
