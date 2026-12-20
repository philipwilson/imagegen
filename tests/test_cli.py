"""The gemini-imagegen and gemini-imageinfo command lines."""

import io
import logging
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import (
    CredentialsError,
    GenerationError,
    GenerationResult,
    ImageRequest,
    RequestError,
    ResponseOutcome,
    __version__,
    cli,
    info,
)
from gemini_imagegen.inputs import ImageFile, YouTubeVideo
from tests.helpers import image_part, response


def run(argv):
    """The exit status of gemini-imagegen argv, however it exits."""
    try:
        return cli.main(argv)
    except SystemExit as exit_:
        return exit_.code


@pytest.fixture
def generate(tmp_path):
    """cli.generate replaced by a mock that reports one saved file."""
    result = GenerationResult((ResponseOutcome((tmp_path / "gemini_1.png",)),))
    with patch.object(cli, "generate", return_value=result) as mock:
        yield mock


def sent(generate):
    """The request the CLI passed to generate()."""
    generate.assert_called_once()
    return generate.call_args.args[0]


def test_options_become_a_request(generate, tmp_path):
    argv = [
        "A mountain at dawn",
        *("--model", "nb21"),
        *("--aspect", "16:9"),
        *("--image-size", "2K"),
        *("-n", "2"),
        *("-t", "1.1"),
        *("--format", "webp"),
        *("--thinking", "HIGH"),
        "--search",
        *("-o", str(tmp_path)),
    ]
    assert run(argv) == 0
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
    generate.assert_called_once_with(request, tmp_path, name=None)


def test_defaults_match_the_librarys(generate):
    assert run(["A cat"]) == 0
    generate.assert_called_once_with(ImageRequest("A cat"), Path("output"), name=None)


def test_transparent_and_svg(generate):
    assert run(["A logo", "--transparent", "--svg"]) == 0
    assert sent(generate).transparent is True
    assert sent(generate).svg is True


def test_custom_dimensions(generate):
    assert run(["A thumbnail", "--image-size", "1280x720"]) == 0
    assert sent(generate).image_size == "1280x720"
    assert sent(generate).aspect_ratio is None


def test_malformed_image_size_is_a_usage_error(generate, capsys):
    assert run(["A cat", "--image-size", "1024*768"]) == 2
    assert "WIDTHxHEIGHT" in capsys.readouterr().err
    generate.assert_not_called()


@pytest.mark.parametrize("flag", ["--input", "--image", "-i"])
def test_inputs_and_mask(generate, flag):
    url = "https://www.youtube.com/watch?v=abc123"
    assert run(["Add a balloon", flag, "photo.jpg", flag, url, "--mask", "sky.png"]) == 0
    assert sent(generate).inputs == (ImageFile(Path("photo.jpg")), YouTubeVideo(url))
    assert sent(generate).mask == Path("sky.png")


def test_upscale_needs_no_prompt(generate):
    assert run(["--upscale", "-i", "photo.jpg", "--image-size", "4K"]) == 0
    assert sent(generate).prompt == ""
    assert sent(generate).upscale is True


def test_upscale_with_a_prompt_is_a_usage_error(generate, capsys):
    assert run(["--upscale", "-i", "photo.jpg", "Make it sharper"]) == 2
    assert "Upscaling takes no prompt" in capsys.readouterr().err
    generate.assert_not_called()


# --- the prompt ---


def test_prompt_is_read_from_a_file(generate, tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("  Un jardin serein, à l'aube  \n", encoding="utf-8")
    assert run(["-f", str(prompt_file)]) == 0
    assert sent(generate).prompt == "Un jardin serein, à l'aube"


def test_prompt_and_file_together_are_a_usage_error(tmp_path, capsys):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("From file")
    assert run(["-f", str(prompt_file), "Inline prompt"]) == 2
    assert "Cannot specify both" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["   "]])
def test_missing_or_blank_prompt_is_a_usage_error(argv, capsys):
    assert run(argv) == 2
    assert "A prompt is required" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["missing.txt", "a_directory", "binary.txt"])
def test_prompt_file_that_cannot_be_read_is_a_usage_error(tmp_path, capsys, name):
    (tmp_path / "a_directory").mkdir()
    (tmp_path / "binary.txt").write_bytes(b"\xff\xfe\x00bad")
    unreadable = tmp_path / name
    assert run(["-f", str(unreadable)]) == 2
    assert f"Cannot read --prompt-file {unreadable}" in capsys.readouterr().err


def test_empty_prompt_file_is_a_usage_error(tmp_path, capsys):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n")
    assert run(["-f", str(empty)]) == 2
    assert "is empty" in capsys.readouterr().err


def test_a_dash_reads_the_prompt_from_standard_input(generate, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("  A heron at dusk\nin the reeds  \n"))
    assert run(["-", "--model", "pro"]) == 0
    assert sent(generate).prompt == "A heron at dusk\nin the reeds"


def test_standard_input_without_a_prompt_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(" \n"))
    assert run(["-"]) == 2
    assert "Standard input held no prompt" in capsys.readouterr().err


def test_standard_input_that_cannot_be_read_is_a_usage_error(monkeypatch, capsys):
    undecodable = io.TextIOWrapper(io.BytesIO(b"\xff\xfe\x00bad"), encoding="utf-8")
    monkeypatch.setattr(sys, "stdin", undecodable)
    assert run(["-"]) == 2
    assert "Cannot read the prompt from standard input" in capsys.readouterr().err


def test_standard_input_and_a_prompt_file_together_are_a_usage_error(tmp_path, capsys):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("From file")
    assert run(["-", "--prompt-file", str(prompt_file)]) == 2
    assert "Cannot specify both" in capsys.readouterr().err


# --- the names of the options ---


@pytest.mark.parametrize("option", ["--prompt-file", "--file", "-f"])
def test_the_prompt_file_goes_by_its_older_name_too(generate, tmp_path, option):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("A cat")
    assert run([option, str(prompt_file)]) == 0
    assert sent(generate).prompt == "A cat"


@pytest.mark.parametrize("option", ["--output-dir", "--output", "-o"])
def test_the_output_directory_goes_by_its_older_name_too(generate, tmp_path, option):
    assert run(["A cat", option, str(tmp_path / "there")]) == 0
    assert generate.call_args.args[1] == tmp_path / "there"


def test_three_options_go_by_the_python_names_too(generate):
    argv = ["A cat", "--model", "pro", "--aspect-ratio", "4:3", "--thinking-level", "low"]
    assert run([*argv, "--google-search"]) == 0
    request = sent(generate)
    assert (request.aspect_ratio, request.thinking_level, request.google_search) == (
        "4:3",
        "low",
        True,
    )


def test_the_files_are_named_as_asked(generate):
    assert run(["A cat", "--name", "tabby"]) == 0
    assert generate.call_args.kwargs["name"] == "tabby"


def test_a_name_with_a_directory_in_it_is_a_usage_error(fake_api, tmp_path, capsys):
    calls = fake_api()
    assert run(["A cat", "-o", str(tmp_path), "--name", "cats/tabby"]) == cli.EXIT_USAGE
    assert "plain file name" in capsys.readouterr().err
    assert calls == []


# --- outcomes ---


def test_exit_status_is_1_when_nothing_was_saved(generate, capsys):
    generate.return_value = GenerationResult((ResponseOutcome(()),))
    assert run(["A cat"]) == 1
    assert capsys.readouterr().err == "No image was saved.\n"


def test_a_prompt_of_several_lines_is_summarised_on_one(generate, capsys):
    assert run(["A cat\n  on a mat\n"]) == 0
    assert "  Prompt: A cat on a mat\n" in capsys.readouterr().out
    assert sent(generate).prompt == "A cat\n  on a mat\n"


@pytest.mark.usefixtures("generate")
def test_a_long_prompt_is_cut_to_80_characters_in_the_summary(capsys):
    assert run(["a" * 80]) == 0
    assert f"  Prompt: {'a' * 80}\n" in capsys.readouterr().out
    assert run(["a" * 81]) == 0
    assert f"  Prompt: {'a' * 80}...\n" in capsys.readouterr().out


@pytest.mark.usefixtures("generate")
def test_the_summary_names_a_format_that_was_asked_for(capsys):
    assert run(["A cat"]) == 0
    assert "Format" not in capsys.readouterr().out
    assert run(["A cat", "--format", "webp"]) == 0
    assert "  Format: WEBP\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("option", "given", "stored"),
    [("--model", "NB21", "nb21"), ("--format", "PNG", "png"), ("--thinking", "High", "high")],
)
def test_a_named_value_is_taken_in_any_case(generate, option, given, stored):
    assert run(["A cat", option, given]) == 0
    request = sent(generate)
    assert stored in (request.model, request.output_format, request.thinking_level)


def test_every_example_in_the_help_is_a_request_that_can_be_sent(generate, tmp_path):
    examples = [
        line.split("%(prog)s", 1)[1]
        for line in (cli.build_parser().epilog or "").splitlines()
        if "%(prog)s" in line
    ]
    assert len(examples) > 15
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("A cat")
    for example in examples:
        generate.reset_mock()
        argv = [str(prompt_file) if word == "prompt.txt" else word for word in shlex.split(example)]
        assert run(argv) == 0, example


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("--model", "Error: Unknown model 'nope'"),
        ("--aspect", "Error: Aspect ratio 'nope' is not supported"),
        ("--format", "Error: Unknown output format 'nope'"),
        ("--thinking", "Error: Thinking level 'nope' is not supported"),
        ("--image-size", "Error: Image size 'nope' is not supported"),
    ],
)
def test_a_wrong_value_is_reported_the_same_way_for_every_option(generate, capsys, option, message):
    assert run(["A cat", option, "nope"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(message)
    assert "usage:" not in err
    generate.assert_not_called()


def test_invalid_option_is_a_usage_error_reported_without_generating(generate, capsys):
    assert run(["A cat", "--model", "pro", "--thinking", "minimal"]) == 2
    assert "Error: Thinking level 'minimal' is not supported" in capsys.readouterr().err
    generate.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [(RequestError("Image not found: x.png"), 2), (CredentialsError("No credentials found."), 1)],
)
def test_errors_before_sending_are_reported_in_one_line(generate, capsys, error, status):
    generate.side_effect = error
    assert run(["A cat"]) == status
    assert capsys.readouterr().err == f"Error: {error}\n"


def test_failed_run_is_reported_in_one_line(generate, capsys):
    generate.side_effect = GenerationError("503 overloaded")
    assert run(["A cat"]) == 1
    assert capsys.readouterr().err == "Error generating image: 503 overloaded\n"


def test_files_saved_before_a_failure_are_listed(generate, tmp_path, capsys):
    saved = [tmp_path / "gemini_1.png", tmp_path / "gemini_2.png"]
    generate.side_effect = GenerationError(
        "503 overloaded", GenerationResult((ResponseOutcome(tuple(saved)),))
    )
    assert run(["A cat", "-n", "3"]) == 1
    err = capsys.readouterr().err
    assert "Error generating image: 503 overloaded" in err
    assert "The run stopped early, after saving 2 files:" in err
    assert str(saved[0]) in err
    assert str(saved[1]) in err


def test_interrupt_exits_130_without_a_traceback(generate, capsys):
    generate.side_effect = KeyboardInterrupt
    assert run(["A cat"]) == 130
    assert "Interrupted." in capsys.readouterr().err


@pytest.mark.parametrize("bug", [RuntimeError("a bug"), ValueError("a bug")])
def test_bugs_keep_their_traceback(generate, bug):
    generate.side_effect = bug
    with pytest.raises(type(bug), match="a bug"):
        cli.main(["A cat"])


def _examples(text, command):
    """The arguments of each line of text that runs command."""
    lines = (line.strip() for line in text.splitlines())
    return [shlex.split(line)[1:] for line in lines if line.startswith(f"{command} ")]


_EXAMPLES = [
    *_examples(cli.build_parser().format_help(), "gemini-imagegen"),
    *_examples(
        (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8"), "gemini-imagegen"
    ),
]


@pytest.mark.parametrize("argv", _EXAMPLES, ids=" ".join)
def test_every_example_in_the_help_and_the_readme_is_a_valid_request(generate, tmp_path, argv):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("A cat", encoding="utf-8")
    argv = [str(prompt_file) if arg == "prompt.txt" else arg for arg in argv]
    assert run(argv) == 0
    generate.assert_called_once()


def test_there_are_examples_to_check():
    assert len(_EXAMPLES) > 40


def test_an_unwritable_output_directory_is_a_usage_error(fake_api, tmp_path, capsys):
    calls = fake_api()
    blocker = tmp_path / "a_file"
    blocker.write_text("in the way")
    assert run(["A cat", "-o", str(blocker / "out")]) == cli.EXIT_USAGE
    assert "Error: Cannot write to the output directory" in capsys.readouterr().err
    assert calls == []


def test_the_librarys_log_is_printed_once_whatever_handlers_the_program_has(
    fake_api, tmp_path, capsys
):
    fake_api()
    root = logging.getLogger()
    extra = logging.StreamHandler(sys.stdout)
    root.addHandler(extra)
    try:
        assert run(["A cat", "-o", str(tmp_path)]) == 0
    finally:
        root.removeHandler(extra)
    assert capsys.readouterr().out.count("Saved: ") == 1
    assert logging.getLogger("gemini_imagegen").propagate


def test_the_librarys_log_is_as_quiet_afterwards_as_it_was_before(fake_api, tmp_path):
    fake_api()
    library = logging.getLogger("gemini_imagegen")
    level = library.level
    library.setLevel(logging.WARNING)
    try:
        assert run(["A cat", "-o", str(tmp_path)]) == 0
        assert not logging.getLogger("gemini_imagegen.core").isEnabledFor(logging.INFO)
    finally:
        library.setLevel(level)


def test_a_request_that_cannot_be_sent_is_not_announced_as_under_way(tmp_path, capsys):
    assert run(["A cat", "-i", str(tmp_path / "nope.jpg")]) == cli.EXIT_USAGE
    captured = capsys.readouterr()
    assert captured.out.startswith("Request: 1 image\n")
    assert "Sending" not in captured.out
    assert "Error: Image not found" in captured.err


def test_progress_goes_to_stdout_and_warnings_to_stderr(fake_api, tmp_path, capsys):
    calls = fake_api([response(image_part()), response()])
    assert run(["A cat", "--model", "flash-lite", "-n", "2", "-o", str(tmp_path)]) == 0
    assert calls[0]["contents"] == ["A cat"]
    captured = capsys.readouterr()
    assert captured.out.startswith("Request: 2 images\n")
    assert "Sending request 1/2..." in captured.out
    assert "  Model: gemini-3.1-flash-lite-image" in captured.out
    assert f"Saved: {tmp_path}" in captured.out
    assert captured.out.endswith("\nSaved 1 file\n")
    assert captured.err == "Warning: Response 2/2 held no image: the model gave no reason.\n"


def test_package_runs_as_a_module():
    result = subprocess.run(
        [sys.executable, "-m", "gemini_imagegen", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"gemini-imagegen {__version__}"


# --- gemini-imageinfo ---


def test_info_prints_the_embedded_options(tmp_path, capsys):
    img_path = tmp_path / "meta.png"
    meta = PngInfo()
    meta.add_text("prompt", "a teapot")
    meta.add_text("image_size", "4K")
    meta.add_text("Software", "another program's entry")
    Image.new("RGB", (4, 4), "white").save(img_path, pnginfo=meta, dpi=(72, 72))

    assert info.main([str(img_path)]) == 0
    assert capsys.readouterr().out == "prompt: a teapot\nimage_size: 4K\n"


def test_info_on_an_image_without_metadata(tmp_path, capsys):
    img_path = tmp_path / "plain.jpg"
    Image.new("RGB", (4, 4), "white").save(img_path)
    assert info.main([str(img_path)]) == 0
    assert capsys.readouterr().out == "No recorded options found.\n"


def test_info_missing_file(tmp_path, capsys):
    assert info.main([str(tmp_path / "nope.png")]) == 2
    assert capsys.readouterr().err == f"Error: File not found: {tmp_path / 'nope.png'}\n"


def test_info_file_that_is_not_an_image(tmp_path, capsys):
    bad = tmp_path / "not_an_image.png"
    bad.write_text("garbage")
    assert info.main([str(bad)]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"Error: Cannot read {bad} as an image")
    assert "usage" not in err


@pytest.mark.parametrize("command", [cli, info])
def test_both_commands_report_the_version(command, capsys):
    with pytest.raises(SystemExit) as exit_:
        command.main(["--version"])
    assert exit_.value.code == 0
    assert __version__ in capsys.readouterr().out
