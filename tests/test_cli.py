"""Tests of the gemini-imagegen and gemini-imageinfo commands."""

import io
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import google.auth
import pytest
from google import genai
from google.genai import errors, types
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from gemini_imagegen import (
    API_KEY_VARIABLES,
    MODEL_SPECS,
    CredentialsError,
    GenerationError,
    GenerationResult,
    ImageRequest,
    RequestError,
    ResponseOutcome,
    SavedImage,
    __version__,
    cli,
    execution,
    info,
    settings,
)
from gemini_imagegen import generate as generate_images
from gemini_imagegen._signals import ENDING_SIGNALS
from gemini_imagegen.inputs import ImageFile, YouTubeVideo
from gemini_imagegen.output import OutputFiles
from gemini_imagegen.records import record_of
from gemini_imagegen.reservation import Reservation
from tests.helpers import (
    fake_client,
    image_part,
    load_default_credentials,
    mask_files,
    png_bytes,
    png_with_text,
    refuse_to_create,
    response,
    save_with_sidecar,
    svg_part,
    text_moved_after_pixels,
)


def run(argv):
    """Return the exit status of gemini-imagegen argv, however it exits."""
    try:
        return cli.main(argv)
    except SystemExit as exit_:
        return exit_.code


@pytest.fixture
def generate(tmp_path):
    """Replace execution.prepared(), and return a mock that is called for each run sent.

    The mock is called with the arguments of generate(), and returns a result with
    one saved file.
    """
    result = GenerationResult((ResponseOutcome((SavedImage(tmp_path / "gemini_1.png"),)),))
    mock = Mock(name="generate", return_value=result)

    @contextmanager
    def prepared(requests, output_dir, *, sidecar, on_saved, **_rest):
        yield tuple(
            execution.PreparedRun(
                request,
                partial(mock, request, output_dir, name=name, sidecar=sidecar, on_saved=on_saved),
            )
            for request, name in requests
        )

    with patch.object(execution, "prepared", prepared):
        yield mock


def sent(generate):
    """Return the request that the CLI sent."""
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
    generate.assert_called_once_with(request, tmp_path, name=None, sidecar=False, on_saved=None)


def test_defaults_match_the_librarys(generate):
    assert run(["A cat"]) == 0
    generate.assert_called_once_with(
        ImageRequest("A cat"), Path("output"), name=None, sidecar=False, on_saved=None
    )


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


@pytest.fixture
def recorded_image(tmp_path, monkeypatch):
    """Create the image, with a sidecar, that the --like examples name."""
    monkeypatch.chdir(tmp_path)
    Path("output").mkdir()
    request = ImageRequest("A fox in fresh snow", model="pro", temperature=0.7)
    save_with_sidecar(Path("output/gemini_20261219_123456_1.jpg"), request)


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
        "503 overloaded",
        GenerationResult((ResponseOutcome(tuple(SavedImage(path) for path in saved)),)),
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
    """Return the arguments of each line of text that runs command."""
    lines = (line.strip() for line in text.splitlines())
    return [shlex.split(line)[1:] for line in lines if line.startswith(f"{command} ")]


_EXAMPLES = [
    *_examples(cli.build_parser().format_help(), "gemini-imagegen"),
    *_examples(
        (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8"), "gemini-imagegen"
    ),
]


@pytest.mark.parametrize("argv", _EXAMPLES, ids=" ".join)
@pytest.mark.usefixtures("recorded_image")
def test_every_example_in_the_help_and_the_readme_is_a_valid_request(generate, tmp_path, argv):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("A cat", encoding="utf-8")
    argv = [str(prompt_file) if arg == "prompt.txt" else arg for arg in argv]
    assert run(argv) == 0
    assert generate.called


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
        assert not logging.getLogger("gemini_imagegen.execution").isEnabledFor(logging.INFO)
    finally:
        library.setLevel(level)


def test_a_request_that_cannot_be_sent_is_not_announced_as_under_way(tmp_path, capsys):
    assert run(["A cat", "-i", str(tmp_path / "nope.jpg")]) == cli.EXIT_USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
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
    meta.add_text("model", "gemini-nano-banana-3")
    meta.add_text("image_size", "4K")
    meta.add_text("Software", "another program's entry")
    Image.new("RGB", (4, 4), "white").save(img_path, pnginfo=meta, dpi=(72, 72))

    assert info.main([str(img_path)]) == 0
    assert capsys.readouterr().out == (
        "prompt: a teapot\nmodel: gemini-nano-banana-3\nimage_size: 4K\n"
    )


def test_info_shows_a_recorded_value_that_could_not_be_used(tmp_path, capsys):
    image = png_with_text(
        tmp_path / "saved.png", prompt="a teapot", model="gemini-nano-banana-3", temperature="warm"
    )
    assert info.main([str(image)]) == 0
    assert capsys.readouterr().out.endswith("\ntemperature: warm\n")


@pytest.mark.parametrize("stream", [None, "closed"])
def test_info_keeps_its_errors_off_standard_output(tmp_path, capsys, monkeypatch, stream):
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stderr", closed if stream else None)
    assert info.main([str(tmp_path / "nope.png")]) == 2
    assert capsys.readouterr().out == ""


def test_info_does_without_standard_output(tmp_path, monkeypatch):
    image = png_with_text(tmp_path / "saved.png", prompt="A cat", model="gemini-nano-banana-3")
    monkeypatch.setattr(sys, "stdout", None)
    assert info.main([str(image)]) == 0


def test_info_escapes_what_the_terminal_cannot_show(tmp_path, monkeypatch):
    prompt = "caf\N{LATIN SMALL LETTER E WITH ACUTE} \N{GRINNING FACE}"
    image = png_with_text(tmp_path / "saved.png", prompt=prompt, model="gemini-nano-banana-3")
    output = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(output, encoding="ascii"))
    assert info.main([str(image)]) == 0
    sys.stdout.flush()
    assert output.getvalue().splitlines()[0] == rb"prompt: caf\xe9 \U0001f600"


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


# --- what is printed ---


def test_quiet_prints_only_the_paths_of_the_files(fake_api, tmp_path, capsys):
    fake_api()
    assert run(["A cat", "--quiet", "-n", "2", "--name", "cat", "-o", str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    assert out == f"{tmp_path / 'cat_1.jpg'}\n{tmp_path / 'cat_2.jpg'}\n"
    assert err == ""


def test_quiet_has_printed_each_path_by_the_time_the_run_is_interrupted(fake_api, tmp_path, capsys):
    fake_api([response(image_part()), KeyboardInterrupt()])
    argv = ["A cat", "--quiet", "-n", "3", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_INTERRUPTED
    out, err = capsys.readouterr()
    assert out == f"{tmp_path / 'cat_1.png'}\n"
    assert "Interrupted." in err


def test_json_says_what_an_interrupted_run_had_saved(fake_api, tmp_path, capsys):
    fake_api([response(image_part()), KeyboardInterrupt()])
    argv = ["A cat", "--json", "-n", "3", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_INTERRUPTED
    document = json.loads(capsys.readouterr().out)
    assert document["files"] == [str(tmp_path / "cat_1.png")]
    assert document["error"] == document["runs"][0]["error"] == "Interrupted"


@pytest.fixture
def default_signals():
    """Give the ending signals their default effect, even if pytest was started without it."""
    inherited = {number: signal.signal(number, signal.SIG_DFL) for number in ENDING_SIGNALS}
    yield
    for number, handler in inherited.items():
        signal.signal(number, handler)


@pytest.fixture
def signalled(monkeypatch, default_signals):  # noqa: ARG001 -- used for its effect
    """Return a function that makes the run send the process these signals, in turn.

    Each arrives while a request is being answered.
    """

    def signalled(*numbers):
        client, _ = fake_client()

        def generate_content(**_request):
            for number in numbers:
                signal.raise_signal(number)
            return response(image_part())

        client.models.generate_content = generate_content
        monkeypatch.setattr(execution, "choose_client", lambda _find_key: client)

    return signalled


@pytest.mark.parametrize("ending", ENDING_SIGNALS)
def test_a_command_told_to_end_cleans_up_and_reports_first(signalled, tmp_path, capsys, ending):
    signalled(ending)
    argv = ["A cat", "--json", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == 128 + ending
    out, err = capsys.readouterr()
    assert json.loads(out)["error"] == "Interrupted"
    assert "Interrupted." in err
    assert list(tmp_path.iterdir()) == []  # the claim on the name is gone
    assert signal.getsignal(ending) is signal.SIG_DFL


@pytest.mark.parametrize(
    ("earlier", "taken"),
    [
        ((), False),
        ((signal.SIGTERM,), False),
        ((), True),  # the claim is given up at once, for one on another name
    ],
)
def test_a_signal_does_not_cut_the_cleaning_up_short(
    signalled, tmp_path, monkeypatch, earlier, taken
):
    signalled(*earlier)
    if taken:
        (tmp_path / "cat_1.jpg").touch()
    real_unlink = Path.unlink

    def unlink(path, *args, **kwargs):
        if path.name == ".cat.claimed":
            signal.raise_signal(signal.SIGTERM)
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert run(["A cat", "--name", "cat", "-o", str(tmp_path)]) == 128 + signal.SIGTERM
    assert not (tmp_path / ".cat.claimed").exists()


@pytest.fixture
def signal_after(monkeypatch, default_signals):  # noqa: ARG001 -- used for its effect
    """Return a function that makes another one send a signal, once, as it returns."""

    def signal_after(owner, name, number, *, when=lambda *_args: True):
        real = getattr(owner, name)
        sent: list[int] = []

        def then_signal(*args, **kwargs):
            result = real(*args, **kwargs)
            if not sent and when(*args):
                sent.append(number)
                signal.raise_signal(number)
            return result

        monkeypatch.setattr(owner, name, then_signal)

    return signal_after


INTERRUPTS = [signal.SIGINT, *ENDING_SIGNALS]


@pytest.mark.parametrize("number", INTERRUPTS)
@pytest.mark.parametrize(
    ("owner", "name", "when"),
    [
        (Path, "open", lambda path, *_args: path.name == ".cat.claimed"),
        (Path, "open", lambda path, *_args: path.name == ".cat_1.jso"),
        (Reservation, "claim", lambda _reservation: True),
        (execution, "reserve", lambda *_args: True),
    ],
)
def test_a_signal_as_a_name_is_claimed_leaves_it_free(
    fake_api, signal_after, tmp_path, number, owner, name, when
):
    calls = fake_api()
    signal_after(owner, name, number, when=when)
    argv = ["A cat", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == 128 + number
    assert calls == []
    assert list(tmp_path.iterdir()) == []
    assert run(argv) == 0
    assert [path.name for path in tmp_path.iterdir()] == ["cat_1.jpg"]


def assert_reported_as_saved(document, directory):
    """Assert that a --json document lists the files in directory and explains the rest."""
    images = [
        image
        for ran in document["runs"]
        for answer in ran["responses"]
        for image in answer["images"]
    ]
    reported = {image[key] for image in images for key in ("path", "sidecar", "preview")}
    assert reported - {None} == {str(path) for path in directory.iterdir()}
    for image in images:
        assert (image["preview"] is None) == (image["no_preview_reason"] is not None)


@pytest.mark.parametrize("number", INTERRUPTS)
@pytest.mark.parametrize("suffix", [".svg", ".json", ".png"])
def test_a_file_written_as_a_signal_arrives_is_reported(
    fake_api, signal_after, tmp_path, capsys, number, suffix
):
    fake_api([response(svg_part(), image_part())])
    signal_after(
        OutputFiles, "_create", number, when=lambda _files, written, _data: written == suffix
    )
    argv = ["A cat", "--svg", "--sidecar", "--json", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == 128 + number
    document = json.loads(capsys.readouterr().out)
    assert (tmp_path / f"cat_1{suffix}").exists()
    assert document["runs"][0]["responses"][0]["unsaved"] == []
    assert_reported_as_saved(document, tmp_path)


@pytest.mark.parametrize("answers", [1, 2])
def test_a_signal_as_a_run_ends_does_not_lose_its_result(
    fake_api, signal_after, tmp_path, capsys, answers
):
    # With one answer, the second request fails after an image was saved.
    refusal = errors.ClientError(400, {"error": {"message": "no"}})
    fake_api([*[response(svg_part(), image_part())] * answers, refusal])
    signal_after(execution, "_finalise_outcome", signal.SIGTERM)
    argv = ["A cat", "--svg", "-n", "2", "--json", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == 128 + signal.SIGTERM
    document = json.loads(capsys.readouterr().out)
    assert document["runs"][0]["requests"] == 2
    assert_reported_as_saved(document, tmp_path)


def test_a_signal_that_is_ignored_stays_ignored(signalled, tmp_path):
    # As SIGHUP is under nohup, which keeps a command going after its terminal has closed.
    signalled(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    assert run(["A cat", "-o", str(tmp_path)]) == 0


def test_the_command_runs_in_a_thread_that_cannot_handle_signals(fake_api, tmp_path):
    fake_api()
    statuses = []
    argv = ["A cat", "-o", str(tmp_path)]
    thread = threading.Thread(target=lambda: statuses.append(run(argv)))
    thread.start()
    thread.join()
    assert statuses == [0]


@contextmanager
def closed_terminal():
    """Yield a stream that cannot be written to, as after its terminal has closed.

    Flushes it at the end, as Python does at exit, where a failure would change the
    status.
    """
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "w") as stream:
        yield stream
        stream.flush()


def test_an_interrupted_command_prints_its_document_without_a_terminal(
    fake_api, tmp_path, capsys, monkeypatch
):
    fake_api([KeyboardInterrupt()])
    with closed_terminal() as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        assert run(["A cat", "--json", "-o", str(tmp_path)]) == cli.EXIT_INTERRUPTED
    assert json.loads(capsys.readouterr().out)["error"] == "Interrupted"


def test_so_does_one_interrupted_while_reading_its_prompt(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", Mock(read=Mock(side_effect=KeyboardInterrupt)))
    with closed_terminal() as stderr:
        monkeypatch.setattr(sys, "stderr", stderr)
        assert run(["-", "--json"]) == cli.EXIT_INTERRUPTED
    assert json.loads(capsys.readouterr().out)["error"] == "Interrupted"


@pytest.mark.parametrize("stream", [None, "closed"])
def test_without_standard_error_the_document_is_still_all_there_is(
    fake_api, tmp_path, capsys, monkeypatch, stream
):
    fake_api([KeyboardInterrupt()])
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stderr", closed if stream else None)
    assert run(["A cat", "--json", "-o", str(tmp_path)]) == cli.EXIT_INTERRUPTED
    assert json.loads(capsys.readouterr().out)["error"] == "Interrupted"
    assert run(["A cat", "--json", "--nonsense"]) == cli.EXIT_USAGE
    assert "--nonsense" in json.loads(capsys.readouterr().out)["error"]


def test_the_status_names_the_signal_when_nothing_can_be_printed(signalled, tmp_path, monkeypatch):
    signalled(signal.SIGTERM)
    with closed_terminal() as stdout, closed_terminal() as stderr:
        monkeypatch.setattr(sys, "stdout", stdout)
        monkeypatch.setattr(sys, "stderr", stderr)
        assert run(["A cat", "--json", "-o", str(tmp_path)]) == 128 + signal.SIGTERM
    assert list(tmp_path.iterdir()) == []


def test_an_interrupt_while_reporting_ends_the_command_quietly(fake_api, tmp_path, monkeypatch):
    fake_api()
    monkeypatch.setattr(cli, "_status", Mock(side_effect=KeyboardInterrupt))
    assert run(["A cat", "-o", str(tmp_path)]) == cli.EXIT_INTERRUPTED


def test_quiet_still_warns_and_reports_errors(fake_api, tmp_path, capsys):
    fake_api([response(), GenerationError("unused")])
    assert run(["A cat", "-q", "-o", str(tmp_path)]) == cli.EXIT_FAILED
    out, err = capsys.readouterr()
    assert out == ""
    assert "Warning: Response held no image" in err
    assert "No image was saved." in err


def test_json_prints_one_document(fake_api, tmp_path, capsys):
    fake_api([response(types.Part(text="Here you are."), image_part()), response()])
    assert run(["A cat", "--json", "-n", "2", "--format", "png", "-o", str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    document = json.loads(out)
    (saved,) = tmp_path.iterdir()
    assert document == {
        "files": [str(saved)],
        "runs": [
            {
                "sweep": {},
                "sent": True,
                "requests": 2,
                "files": [str(saved)],
                "sidecars": [],
                "responses": [
                    {
                        "images": [
                            {
                                "path": str(saved),
                                "preview": None,
                                "no_preview_reason": None,
                                "sidecar": None,
                                "position": 1,
                                "source": None,
                                "converted": True,
                            }
                        ],
                        "unsaved": [],
                        "text": ["Here you are."],
                        "no_image_reason": None,
                        "no_image_kind": None,
                    },
                    {
                        "images": [],
                        "unsaved": [],
                        "text": [],
                        "no_image_reason": "the model gave no reason",
                        "no_image_kind": "unexplained",
                    },
                ],
                "error": None,
            }
        ],
        "error": None,
    }
    assert "Warning: Response 2/2 held no image" in err


def test_json_names_the_error_and_the_files_of_a_run_that_failed(fake_api, tmp_path, capsys):
    fake_api([response(image_part()), OSError("connection reset")])
    assert run(["A cat", "--json", "-n", "2", "-o", str(tmp_path)]) == cli.EXIT_FAILED
    out, err = capsys.readouterr()
    document = json.loads(out)
    assert document["error"] == "connection reset"
    assert document["files"] == [str(path) for path in tmp_path.iterdir()]
    assert len(document["files"]) == 1
    assert "Error generating image: connection reset" in err
    assert "stopped early" not in err


def test_json_reports_a_request_that_could_not_be_sent(capsys):
    assert run(["A cat", "--json", "--model", "nope"]) == cli.EXIT_USAGE
    out, err = capsys.readouterr()
    document = json.loads(out)
    assert document["files"] == document["runs"] == []
    assert document["error"].startswith("Unknown model 'nope'")
    assert err.startswith("Error: Unknown model 'nope'")


def test_quiet_and_json_cannot_be_combined(capsys):
    assert run(["A cat", "--quiet", "--json"]) == 2
    assert "not allowed with" in capsys.readouterr().err


def test_list_models_shows_what_each_model_can_do(capsys):
    assert run(["--list-models"]) == 0
    out = capsys.readouterr().out
    for alias, spec in MODEL_SPECS.items():
        assert f"{spec.name}, {spec.model_id}" in out
        assert f"\n\n{alias}" in f"\n\n{out}"
    assert "nb3 (default): Nano Banana 3" in out
    assert "Image sizes: 1K, 2K, 4K, 8K, WIDTHxHEIGHT" in out
    assert "Also supports: search, transparent, svg, custom dimensions, mask, upscale, video" in out
    assert "flash-lite: Nano Banana 2 Lite" in out
    assert "Also supports: video\n" in out


# --- the config file ---


def test_the_config_file_sets_defaults(generate, config_home):
    config_home.parent.mkdir(parents=True)
    config_home.write_text(
        'model = "pro"\nimage_size = "2k"\noutput-dir = "~/pictures"\nsidecar = true\n'
        "temperature = 1\nnumber = 2\n",
        encoding="utf-8",
    )
    assert run(["A cat"]) == 0
    request = sent(generate)
    assert (request.model, request.image_size, request.temperature, request.number) == (
        "pro",
        "2K",
        1,
        2,
    )
    assert generate.call_args.args[1] == Path("~/pictures").expanduser()
    assert generate.call_args.kwargs["sidecar"] is True


def test_the_command_line_wins_over_the_config_file(generate, config_home):
    config_home.parent.mkdir(parents=True)
    config_home.write_text('model = "pro"\nsidecar = true\naspect = "16:9"\n', encoding="utf-8")
    assert run(["A cat", "--model", "nb3", "--no-sidecar", "--image-size", "1280x720"]) == 0
    request = sent(generate)
    assert (request.model, request.image_size) == ("nb3", "1280x720")
    # Both set the shape, so the file's aspect ratio is dropped.
    assert request.aspect_ratio is None
    assert generate.call_args.kwargs["sidecar"] is False


def test_the_config_file_can_be_named_by_the_environment(generate, tmp_path, monkeypatch):
    config = tmp_path / "mine.toml"
    config.write_text('thinking-level = "low"\nmodel = "pro"\n', encoding="utf-8")
    monkeypatch.setenv(settings.CONFIG_VARIABLE, str(config))
    assert run(["A cat"]) == 0
    assert sent(generate).thinking_level == "low"


@pytest.mark.parametrize(
    ("written", "message"),
    [
        ('prompt = "A cat"', "Unknown setting 'prompt' in the config file"),
        ("model = ", "Cannot read the config file"),
        ("model = " + "[" * 5000 + "]" * 5000, "Cannot read the config file"),
        ("output-dir = 3", "Cannot use the output directory: it must be a path, not int"),
        ('output-dir = "~nobody-by-this-name/a"', "Cannot use the output directory: "),
        ('sidecar = "yes"', "sidecar must be true or false, not str"),
        ("model = 3", "model must be a string, not int"),
        # Newer releases of Python refuse a key of more than 1000 parts themselves.
        (f"sidecar{'.a' * 900} = 1", "sidecar must be true or false, not dict"),
        (f"temperature{'.a' * 900} = 1", "temperature must be a number, not dict"),
    ],
)
def test_a_config_file_that_cannot_be_used_is_a_usage_error(
    generate, config_home, capsys, written, message
):
    config_home.parent.mkdir(parents=True)
    config_home.write_text(written, encoding="utf-8")
    assert run(["A cat"]) == cli.EXIT_USAGE
    assert message in capsys.readouterr().err
    generate.assert_not_called()


def configured(config_home, written):
    config_home.parent.mkdir(parents=True)
    config_home.write_text(written, encoding="utf-8")


@pytest.mark.parametrize(
    ("written", "argv", "kept"),
    [
        ('aspect = "16:9"\nnumber = 3', ["--upscale", "-i", "a.jpg", "--image-size", "4K"], {}),
        ('format = "jpeg"', ["A cat", "--transparent"], {}),
        ('format = "webp"', ["A cat", "--transparent"], {"output_format": "webp"}),
        ('aspect = "16:9"', ["A cat", "--aspect", "4:3"], {"aspect_ratio": "4:3"}),
    ],
)
def test_a_standing_choice_gives_way_to_what_leaves_it_no_room(
    generate, config_home, written, argv, kept
):
    configured(config_home, written)
    assert run(argv) == 0
    request = sent(generate)
    assert (request.aspect_ratio, request.number, request.output_format) == (
        kept.get("aspect_ratio"),
        1,
        kept.get("output_format"),
    )


def test_an_error_says_which_value_came_from_the_config_file(generate, config_home, capsys):
    configured(config_home, 'model = "pro"\nimage-size = "8K"\ntemperature = 1.0')
    assert run(["A cat"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert err.startswith("Error: Image size '8K' is not supported by 'pro'")
    # Changing either one would fix the request, so both are named.
    assert f"\n  --model comes from the config file {config_home}\n" in err
    assert f"\n  --image-size comes from the config file {config_home}\n" in err
    assert "--temperature" not in err
    generate.assert_not_called()


def test_an_error_that_the_config_file_has_no_part_in_does_not_name_it(
    generate, config_home, capsys
):
    configured(config_home, 'model = "pro"')
    assert run(["A cat", "--temperature", "9"]) == cli.EXIT_USAGE
    assert "config file" not in capsys.readouterr().err
    generate.assert_not_called()


def test_a_config_file_cannot_set_one_option_under_two_names(generate, config_home, capsys):
    configured(config_home, 'aspect = "16:9"\naspect-ratio = "4:3"')
    assert run(["A cat"]) == cli.EXIT_USAGE
    assert "sets --aspect twice, the second time as 'aspect-ratio'" in capsys.readouterr().err
    generate.assert_not_called()


def test_unset_keeps_the_config_file_from_setting_an_option(generate, config_home):
    configured(config_home, 'model = "pro"\ntemperature = 1.5\nsidecar = true')
    assert run(["A cat", "--unset", "temperature", "--unset", "sidecar"]) == 0
    assert sent(generate) == ImageRequest("A cat", model="pro")
    assert generate.call_args.kwargs["sidecar"] is False


def test_unset_takes_the_name_of_an_option_that_has_a_value(generate, capsys):
    assert run(["A cat", "--unset", "name"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "--unset takes one of: model, aspect, format, image-size" in err
    assert "'name' is not one" in err
    generate.assert_not_called()


@pytest.mark.usefixtures("generate")
def test_a_config_file_that_is_named_must_be_there(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(settings.CONFIG_VARIABLE, str(tmp_path / "missing.toml"))
    assert run(["A cat"]) == cli.EXIT_USAGE
    assert "is not there" in capsys.readouterr().err


# --- sweeps ---


def test_a_sweep_runs_every_combination_under_a_name_that_says_which(generate, capsys):
    argv = ["A cat", "--sweep", "model=pro,nb3", "--sweep", "aspect=16:9, 1:1", "--name", "cat"]
    assert run(argv) == 0
    runs = [
        (call.args[0].model, call.args[0].aspect_ratio, call.kwargs["name"])
        for call in generate.call_args_list
    ]
    assert runs == [
        ("pro", "16:9", "cat_pro_16-9"),
        ("pro", "1:1", "cat_pro_1-1"),
        ("nb3", "16:9", "cat_nb3_16-9"),
        ("nb3", "1:1", "cat_nb3_1-1"),
    ]
    out = capsys.readouterr().out
    assert "Sweep 3/4: model=nb3, aspect=16:9" in out
    assert "Saved 4 files" in out


def test_a_sweep_without_a_name_shares_one_timed_name(generate):
    assert run(["A cat", "--sweep", "temperature=0.5,1.5"]) == 0
    names = [call.kwargs["name"] for call in generate.call_args_list]
    assert [call.args[0].temperature for call in generate.call_args_list] == [0.5, 1.5]
    assert re.fullmatch(r"gemini_\d{8}_\d{6}_0\.5", names[0])
    assert names[1] == names[0].removesuffix("0.5") + "1.5"


def test_nothing_of_a_sweep_is_sent_if_one_combination_cannot_be(generate, capsys):
    assert run(["A cat", "--sweep", "model=nb3,pro", "--image-size", "8K"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "Image size '8K' is not supported by 'pro'" in err
    assert "(in the sweep: model=pro)" in err
    generate.assert_not_called()


@pytest.mark.parametrize(
    ("sweeps", "message"),
    [
        (["model"], "--sweep takes OPTION=VALUE,VALUE, not 'model'"),
        (["model=pro,,nb3"], "--sweep takes OPTION=VALUE,VALUE"),
        (["number=1,2"], "OPTION is one of: model, aspect"),
        (["aspect=1:1", "aspect-ratio=16:9"], "--sweep was given 'aspect-ratio' twice"),
        (["temperature=warm,hot"], "--sweep: 'warm' is not a value --temperature takes"),
        (["temperature=1,1.0"], "--sweep asks for the same request twice: temperature=1.0"),
        (["image-size=1280x720,1280X720"], "--sweep asks for the same request twice"),
    ],
)
def test_a_sweep_that_is_not_written_right_is_a_usage_error(generate, capsys, sweeps, message):
    argv = ["A cat", *(word for sweep in sweeps for word in ("--sweep", sweep))]
    assert run(argv) == cli.EXIT_USAGE
    assert message in capsys.readouterr().err
    generate.assert_not_called()


def test_a_run_of_a_sweep_that_fails_does_not_stop_the_ones_after_it(fake_api, tmp_path, capsys):
    fake_api([response(image_part()), OSError("connection reset"), response(image_part())])
    argv = ["A cat", "--sweep", "temperature=0.1,0.5,1.0", "--name", "cat", "-o", str(tmp_path)]
    assert run([*argv, "--json", "--sidecar"]) == cli.EXIT_FAILED
    out, err = capsys.readouterr()
    document = json.loads(out)
    assert [Path(path).name for path in document["files"]] == ["cat_0.1_1.png", "cat_1.0_1.png"]
    assert [run_["error"] for run_ in document["runs"]] == [None, "connection reset", None]
    assert document["runs"][2]["sidecars"] == [str(tmp_path / "cat_1.0_1.json")]
    assert document["error"] == "connection reset"
    assert "Error generating image (temperature=0.5): connection reset\n" in err
    assert "1 of 3 runs failed.\n" in err


def test_an_option_cannot_be_both_given_and_swept(generate, capsys):
    assert run(["A cat", "--format", "jpeg", "--sweep", "format=png,webp"]) == cli.EXIT_USAGE
    assert "--format is given and swept" in capsys.readouterr().err
    generate.assert_not_called()


def test_a_sweep_can_vary_what_the_config_file_sets(generate, config_home):
    configured(config_home, 'model = "pro"')
    assert run(["A cat", "--sweep", "model=nb3,nb21"]) == 0
    assert [call.args[0].model for call in generate.call_args_list] == ["nb3", "nb21"]


def test_a_name_that_cannot_be_used_is_reported_as_it_was_given(generate, capsys):
    assert run(["A cat", "--name", "a/b", "--sweep", "model=nb3,pro"]) == cli.EXIT_USAGE
    assert "'a/b'\n" in capsys.readouterr().err
    generate.assert_not_called()


# --- sidecars, and asking again ---


def test_a_sidecar_is_written_beside_each_image_and_shown_by_imageinfo(fake_api, tmp_path, capsys):
    fake_api()
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (8, 8)).save(photo)
    out_dir = tmp_path / "out"
    argv = ["Add snow", "-i", str(photo), "--model", "pro", "--sidecar", "--name", "snow"]
    assert run([*argv, "-o", str(out_dir)]) == 0
    assert sorted(path.name for path in out_dir.iterdir()) == ["snow_1.jpg", "snow_1.json"]
    out = capsys.readouterr().out
    assert f"Recorded: {out_dir / 'snow_1.json'}" in out
    assert "Saved 1 file\n" in out
    assert info.main([str(out_dir / "snow_1.jpg")]) == 0
    shown = capsys.readouterr().out
    assert "prompt: Add snow\n" in shown
    assert f"inputs: {photo}\n" in shown


def test_like_asks_again_for_what_a_sidecar_records(generate, tmp_path):
    original = ImageRequest(
        "Add snow",
        model="pro",
        inputs=[tmp_path / "photo.jpg", tmp_path / "notes.pdf"],
        temperature=0.5,
        image_size="2K",
        thinking_level="low",
        google_search=True,
        aspect_ratio="4:3",
    )
    save_with_sidecar(tmp_path / "snow_1.jpg", original)
    assert run(["--like", str(tmp_path / "snow_1.jpg")]) == 0
    assert sent(generate) == original


def test_like_will_not_take_a_record_of_no_file_for_the_image_beside_it(generate, tmp_path, capsys):
    original = ImageRequest("Add snow", inputs=[tmp_path / "photo.jpg"])
    sidecar = tmp_path / "snow_1.json"
    sidecar.write_text(json.dumps(record_of(original)), encoding="utf-8")
    Image.new("RGB", (4, 4)).save(tmp_path / "snow_1.jpg")
    assert run(["--like", str(tmp_path / "snow_1.jpg")]) == cli.EXIT_USAGE
    assert "does not say which file it is the record of" in capsys.readouterr().err
    generate.assert_not_called()
    # Named directly, a sidecar is always usable.
    assert run(["--like", str(sidecar)]) == 0
    assert sent(generate) == original


def test_like_will_not_take_a_sidecar_for_an_image_that_is_gone(generate, tmp_path, capsys):
    original = ImageRequest("Add snow", inputs=[tmp_path / "photo.jpg"])
    sidecar = tmp_path / "snow_1.json"
    sidecar.write_text(json.dumps(record_of(original)), encoding="utf-8")
    assert run(["--like", str(tmp_path / "snow_1.jpg")]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert f"File not found: {tmp_path / 'snow_1.jpg'}" in err
    assert f"If {sidecar} is its generation record, you can select it directly" in err
    generate.assert_not_called()
    # The sidecar can still be used by naming it directly.
    assert run(["--like", str(sidecar)]) == 0
    assert sent(generate) == original


def test_like_will_not_take_a_directory_for_an_image(generate, tmp_path, capsys):
    (tmp_path / "snow_1.jpg").mkdir()
    record = record_of(ImageRequest("Add snow"))
    (tmp_path / "snow_1.json").write_text(json.dumps(record), encoding="utf-8")
    assert run(["--like", str(tmp_path / "snow_1.jpg")]) == cli.EXIT_USAGE
    assert "it is not a file" in capsys.readouterr().err
    generate.assert_not_called()


def test_what_the_command_line_gives_replaces_what_is_recorded(generate, tmp_path):
    record = record_of(ImageRequest("Add snow", model="pro", aspect_ratio="4:3", inputs=["a.png"]))
    sidecar = tmp_path / "snow_1.json"
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    argv = ["--like", str(sidecar), "Add rain", "--model", "nb3", "--image-size", "1280x720"]
    assert run([*argv, "-i", "b.png", "-n", "2"]) == 0
    assert sent(generate) == ImageRequest(
        "Add rain", model="nb3", image_size="1280x720", inputs=["b.png"], number=2
    )


def test_an_aspect_ratio_given_replaces_a_recorded_custom_size(generate, tmp_path):
    sidecar = tmp_path / "thumb_1.json"
    record = record_of(ImageRequest("A rocket", image_size="1280x720"))
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    assert run(["--like", str(sidecar), "--aspect", "16:9"]) == 0
    assert sent(generate) == ImageRequest("A rocket", aspect_ratio="16:9")


def test_like_reads_the_options_a_png_holds(generate, tmp_path):
    image = tmp_path / "saved.png"
    pnginfo = PngInfo()
    for key, value in ImageRequest("A logo", transparent=True, temperature=1.5).metadata().items():
        pnginfo.add_text(key, value)
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert run(["--like", str(image)]) == 0
    # The text records the ratio that was sent, even if it was the default.
    assert sent(generate) == ImageRequest(
        "A logo", transparent=True, temperature=1.5, aspect_ratio="1:1"
    )


def test_like_needs_something_recorded(generate, tmp_path, capsys):
    image = tmp_path / "plain.png"
    Image.new("RGB", (4, 4)).save(image)
    assert run(["--like", str(image)]) == cli.EXIT_USAGE
    assert f"No recorded options found for {image}" in capsys.readouterr().err
    assert run(["--like", str(tmp_path / "missing.png")]) == cli.EXIT_USAGE
    assert "File not found" in capsys.readouterr().err
    generate.assert_not_called()


def test_like_will_not_repeat_a_mask_edit_without_its_files(generate, tmp_path, capsys):
    image = tmp_path / "edited.png"
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", "Add a balloon")
    pnginfo.add_text("model", "gemini-nano-banana-3")
    pnginfo.add_text("mask_edit", "true")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert run(["--like", str(image)]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "was made from files its record does not name" in err
    assert "--input and --mask" in err
    assert run(["--like", str(image), "-i", "photo.jpg", "--mask", "sky.png"]) == 0
    assert sent(generate).mask == Path("sky.png")


def test_like_finds_the_recorded_inputs_from_another_directory(fake_api, tmp_path, monkeypatch):
    calls = fake_api()
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (8, 8)).save("photo.png")
    assert run(["Add snow", "-i", "photo.png", "--sidecar", "--name", "snow", "-q"]) == 0
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert run(["--like", "../output/snow_1.jpg", "-q"]) == 0
    assert calls[1]["contents"] == calls[0]["contents"]


def test_unset_leaves_out_what_a_record_holds(generate, tmp_path):
    record = record_of(
        ImageRequest("A poster", google_search=True, temperature=0.5, image_size="2K")
    )
    sidecar = tmp_path / "poster_1.json"
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    assert run(["--like", str(sidecar), "--unset", "search", "--unset", "image-size"]) == 0
    assert sent(generate) == ImageRequest("A poster", temperature=0.5)


def test_an_error_says_which_value_came_from_the_record(generate, tmp_path, capsys):
    sidecar = tmp_path / "poster_1.json"
    record = record_of(ImageRequest("A poster", model="nb3", image_size="8K"))
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    assert run(["--like", str(sidecar), "--model", "pro"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert f"\n  --image-size comes from the record of {sidecar}\n" in err
    assert "--model comes" not in err
    generate.assert_not_called()


# --- regression tests for defects found in reviews, December 2026 ---


def test_json_prints_a_document_for_a_command_line_that_cannot_be_parsed(capsys):
    assert run(["A cat", "--json", "--number", "many"]) == cli.EXIT_USAGE
    out, err = capsys.readouterr()
    document = json.loads(out)
    assert document["files"] == document["runs"] == []
    assert "--number" in document["error"]
    assert err.startswith("usage: gemini-imagegen")
    assert "gemini-imagegen: error:" in err


def test_json_prints_a_document_for_a_prompt_that_cannot_be_read(tmp_path, capsys):
    assert run(["--json", "-f", str(tmp_path / "missing.txt")]) == cli.EXIT_USAGE
    out, err = capsys.readouterr()
    assert "Cannot read --prompt-file" in json.loads(out)["error"]
    assert "Cannot read --prompt-file" in err


def test_without_json_a_usage_error_prints_nothing_to_standard_output(capsys):
    assert run(["A cat", "--number", "many"]) == cli.EXIT_USAGE
    assert capsys.readouterr().out == ""


def test_an_interrupt_while_the_prompt_is_read_exits_130(monkeypatch, capsys):
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.stdin, "read", interrupted, raising=False)
    assert run(["-"]) == cli.EXIT_INTERRUPTED
    assert "Interrupted." in capsys.readouterr().err


def test_the_first_error_is_the_documents_error(fake_api, tmp_path, capsys):
    fake_api([OSError("first"), OSError("second")])
    argv = ["A cat", "--json", "--sweep", "temperature=0.5,1.5", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_FAILED
    document = json.loads(capsys.readouterr().out)
    assert [run_["error"] for run_ in document["runs"]] == ["first", "second"]
    assert document["error"] == "first"


def test_json_keeps_the_responses_of_a_run_that_was_interrupted(fake_api, tmp_path, capsys):
    fake_api([response(types.Part(text="One."), image_part()), KeyboardInterrupt()])
    argv = ["A cat", "--json", "-n", "3", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_INTERRUPTED
    (interrupted,) = json.loads(capsys.readouterr().out)["runs"]
    assert [said["text"] for said in interrupted["responses"]] == [["One."]]


def test_json_names_only_the_sidecars_that_were_written(fake_api, tmp_path, capsys, monkeypatch):
    fake_api([response(image_part(), image_part())])
    refuse_to_create(monkeypatch, "cat_2.json", PermissionError(13, "Permission denied"))
    argv = ["A cat", "--json", "--sidecar", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_FAILED
    (failed,) = json.loads(capsys.readouterr().out)["runs"]
    assert failed["files"] == [str(tmp_path / "cat_1.png"), str(tmp_path / "cat_2.png")]
    assert failed["sidecars"] == [str(tmp_path / "cat_1.json")]
    assert "Permission denied" in failed["error"]


def test_output_that_is_no_longer_read_ends_the_command_quietly(fake_api, tmp_path, monkeypatch):
    def closed(*_args, **_kwargs):
        raise BrokenPipeError(32, "Broken pipe")

    fake_api()
    monkeypatch.setattr("builtins.print", closed)
    monkeypatch.setattr(os, "dup2", lambda *_args: None)
    assert run(["A cat", "--quiet", "-o", str(tmp_path)]) == cli.EXIT_FAILED


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    """Return the path of the .env file that the CLI finds. The test writes it."""
    path = tmp_path / ".env"
    monkeypatch.setattr(cli, "find_dotenv", lambda *_args, **_kwargs: str(path))
    return path


@pytest.fixture
def key_used(tmp_path, monkeypatch):
    """Return a function that runs the CLI and returns the API key given to the SDK."""

    def key_used():
        client = Mock(return_value=fake_client()[0])
        monkeypatch.setattr(genai, "Client", client)
        assert run(["A cat", "-o", str(tmp_path / "out")]) == 0
        client.assert_called_once()
        return client.call_args.kwargs["api_key"]

    return key_used


def test_an_env_file_gives_an_api_key_and_nothing_else(env_file, key_used):
    env_file.write_text(
        "GEMINI_API_KEY=third\n"
        "GOOGLE_API_KEY=second\n"
        "GOOGLE_GEMINI_BASE_URL=https://elsewhere.example\n"
        "GOOGLE_APPLICATION_CREDENTIALS=/somewhere/credentials.json\n"
        "GOOGLE_GENAI_USE_VERTEXAI=true\n"
        "PYTHONPATH=/somewhere\n"
    )
    before = dict(os.environ)
    assert key_used() == "second"
    assert dict(os.environ) == before


@pytest.mark.parametrize("name", API_KEY_VARIABLES)
def test_a_key_in_the_environment_wins_over_any_in_an_env_file(
    env_file, key_used, monkeypatch, name
):
    env_file.write_text("".join(f"{variable}=from-the-file\n" for variable in API_KEY_VARIABLES))
    monkeypatch.setenv(name, "from-the-environment")
    assert key_used() == "from-the-environment"


def test_a_variable_the_environment_sets_to_nothing_is_not_taken_from_an_env_file(
    env_file, key_used, monkeypatch
):
    env_file.write_text("GOOGLE_API_KEY=second\nGEMINI_API_KEY=third\n")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    assert key_used() == "third"


@pytest.mark.parametrize("source", ["environment", "file"])
def test_a_reference_in_an_env_file_is_not_expanded(env_file, key_used, monkeypatch, source):
    # Expanded, it would send any other secret to Google as the API key.
    other = "" if source == "environment" else "OTHER=marker\n"
    env_file.write_text(f"{other}GEMINI_API_KEY=${{OTHER}}\n")
    if source == "environment":
        monkeypatch.setenv("OTHER", "marker")
    assert key_used() == "${OTHER}"


def test_an_env_file_without_a_key_leaves_the_choice_to_the_environment(env_file, tmp_path, capsys):
    env_file.write_text("GEMINI_API_KEY=\nOTHER=1\n")
    with patch("google.auth.default", return_value=(object(), None)):
        assert run(["A cat", "-o", str(tmp_path / "out")]) == cli.EXIT_FAILED
    assert "no project is set" in capsys.readouterr().err


def test_an_env_file_is_not_read_when_dotenv_is_disabled(env_file, tmp_path, monkeypatch, capsys):
    env_file.write_bytes(b"GEMINI_API_KEY=\xff\xfe\n")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    with patch("google.auth.default", return_value=(object(), None)):
        assert run(["A cat", "-o", str(tmp_path / "out")]) == cli.EXIT_FAILED
    assert "no project is set" in capsys.readouterr().err


def test_an_env_file_is_not_read_when_the_environment_has_a_key(env_file, key_used, monkeypatch):
    env_file.write_bytes(b"GEMINI_API_KEY=\xff\xfe\n")
    monkeypatch.setenv("GEMINI_API_KEY", "from-the-environment")
    assert key_used() == "from-the-environment"


def test_an_env_file_is_not_read_when_vertex_ai_is_selected(
    env_file, tmp_path, monkeypatch, capsys
):
    env_file.write_bytes(b"GEMINI_API_KEY=\xff\xfe\n")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    with patch("google.auth.default", return_value=(object(), None)):
        assert run(["A cat", "-o", str(tmp_path / "out")]) == cli.EXIT_FAILED
    assert "no project is set" in capsys.readouterr().err


def test_an_env_file_that_cannot_be_read_is_a_usage_error(env_file, tmp_path, capsys):
    env_file.write_bytes(b"GEMINI_API_KEY=\xff\xfe\n")
    output = tmp_path / "out"
    assert run(["A cat", "--json", "-o", str(output)]) == cli.EXIT_USAGE
    out, err = capsys.readouterr()
    assert json.loads(out)["error"].startswith(f"Cannot read {env_file}")
    assert err.startswith(f"Error: Cannot read {env_file}")
    assert not output.exists()


@pytest.mark.parametrize("character", ["\0", "\N{LATIN SMALL LETTER E WITH ACUTE}"])
def test_an_api_key_in_an_env_file_that_cannot_be_sent_is_reported_without_quoting_it(
    env_file, tmp_path, capsys, character
):
    env_file.write_text(f"GEMINI_API_KEY=secret{character}key\n", encoding="utf-8")
    output = tmp_path / "out"
    assert run(["A cat", "--json", "-o", str(output)]) == cli.EXIT_FAILED
    out, err = capsys.readouterr()
    assert f"Cannot use GEMINI_API_KEY from {env_file}" in json.loads(out)["error"]
    assert "not printable ASCII" in err
    assert "secret" not in out + err
    assert not output.exists()


@pytest.mark.parametrize("source", ["environment", "file"])
def test_a_temporary_token_is_refused_as_an_api_key(
    env_file, tmp_path, monkeypatch, capsys, source
):
    if source == "environment":
        monkeypatch.setenv("GEMINI_API_KEY", "auth_tokens/secret")
    else:
        env_file.write_text("GEMINI_API_KEY=auth_tokens/secret\n")
    output = tmp_path / "out"
    assert run(["A cat", "--json", "-o", str(output)]) == cli.EXIT_FAILED
    out, err = capsys.readouterr()
    assert "it is a temporary token for the Live API" in json.loads(out)["error"]
    assert "secret" not in out + err
    assert not output.exists()


@pytest.mark.parametrize(
    "fields",
    [
        {"quota_project_id": 5},
        {"quota_project_id": "secret\N{LATIN SMALL LETTER E WITH ACUTE}"},
        {"scopes": 5},
        {"scopes": [5]},
        {"token": "secret\N{LATIN SMALL LETTER E WITH ACUTE}"},
        {"token": "secret\nmore"},
        {"token": "secret "},
    ],
)
def test_credentials_that_would_fail_in_a_request_are_refused_before_it(
    tmp_path, monkeypatch, capsys, fields
):
    monkeypatch.setattr(google.auth, "default", load_default_credentials)
    path = tmp_path / "credentials.json"
    user = {"type": "authorized_user", "client_id": "a", "client_secret": "b", "refresh_token": "c"}
    path.write_text(json.dumps({**user, "expiry": "2999-01-01T00:00:00Z", **fields}))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "a-project")
    output = tmp_path / "out"
    assert run(["A cat", "--json", "-o", str(output)]) == cli.EXIT_FAILED
    out, err = capsys.readouterr()
    assert json.loads(out)["error"].endswith("names does not hold valid credentials")
    assert "secret" not in out + err
    assert not output.exists()


def test_json_prints_a_document_when_reading_the_prompt_is_interrupted(monkeypatch, capsys):
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.stdin, "read", interrupted, raising=False)
    assert run(["--json", "-"]) == cli.EXIT_INTERRUPTED
    assert json.loads(capsys.readouterr().out) == {"files": [], "runs": [], "error": "Interrupted"}


def test_imageinfo_shows_a_temperature_of_zero(tmp_path, capsys):
    sidecar = tmp_path / "cat_1.json"
    record = record_of(ImageRequest("A cat", temperature=0.0))
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    assert info.main([str(sidecar)]) == 0
    shown = capsys.readouterr().out
    assert "temperature: 0.0\n" in shown
    # Options that are not in use are still left out.
    assert "google_search" not in shown
    assert "mask" not in shown


@pytest.mark.usefixtures("generate")
def test_like_says_which_recorded_files_it_is_about_to_send(tmp_path, capsys):
    original = ImageRequest("Add snow", inputs=[tmp_path / "photo.jpg"], mask=tmp_path / "sky.png")
    sidecar = tmp_path / "snow_1.json"
    sidecar.write_text(json.dumps(record_of(original)), encoding="utf-8")
    assert run(["--like", str(sidecar)]) == 0
    out, err = capsys.readouterr()
    assert f"Using the inputs named by the record of {sidecar}: {tmp_path / 'photo.jpg'}\n" in err
    assert f"Using the mask named by the record of {sidecar}: {tmp_path / 'sky.png'}\n" in err
    assert f"  Input: {tmp_path / 'photo.jpg'}\n" in out


def test_like_will_not_leave_out_inputs_a_png_only_counts(generate, tmp_path, capsys):
    image = tmp_path / "described.png"
    pnginfo = PngInfo()
    for key, value in ImageRequest("Describe this", inputs=["photo.jpg"]).metadata().items():
        pnginfo.add_text(key, value)
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert run(["--like", str(image)]) == cli.EXIT_USAGE
    assert "was made from files its record does not name" in capsys.readouterr().err
    generate.assert_not_called()
    assert run(["--like", str(image), "--unset", "input"]) == 0
    assert sent(generate).inputs == ()


def test_unset_leaves_out_the_mask_a_png_says_there_was(generate, tmp_path):
    image = tmp_path / "edited.png"
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", "Add a balloon")
    pnginfo.add_text("model", "gemini-nano-banana-3")
    pnginfo.add_text("mask_edit", "true")
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert run(["--like", str(image), "-i", "photo.jpg", "--unset", "mask"]) == 0
    assert sent(generate).mask is None


@pytest.mark.parametrize("path", [".", "/"])
def test_like_takes_a_file(generate, path, capsys):
    assert run(["--like", path]) == cli.EXIT_USAGE
    assert "it is not a file" in capsys.readouterr().err
    generate.assert_not_called()


def test_an_empty_prompt_is_not_replaced_by_a_recorded_one(generate, tmp_path, capsys):
    sidecar = tmp_path / "cat_1.json"
    sidecar.write_text(json.dumps(record_of(ImageRequest("A cat"))), encoding="utf-8")
    assert run(["--like", str(sidecar), ""]) == cli.EXIT_USAGE
    assert "prompt" in capsys.readouterr().err.lower()
    generate.assert_not_called()


def test_an_option_given_is_not_dropped_for_one_that_is_swept(generate, capsys):
    assert run(["A cat", "--aspect", "16:9", "--sweep", "image-size=1280x720,4K"]) == cli.EXIT_USAGE
    assert "(in the sweep: image-size=1280x720)" in capsys.readouterr().err
    generate.assert_not_called()


def test_a_config_file_under_a_home_that_is_nobodys_is_a_usage_error(generate, monkeypatch, capsys):
    monkeypatch.setenv(settings.CONFIG_VARIABLE, "~nobody-by-this-name/config.toml")
    assert run(["A cat"]) == cli.EXIT_USAGE
    assert "Cannot find the config file" in capsys.readouterr().err
    generate.assert_not_called()


def test_a_name_with_a_null_in_it_is_a_usage_error(generate):
    assert run(["A cat", "--name", "a\0b"]) == cli.EXIT_USAGE
    generate.assert_not_called()


@pytest.mark.usefixtures("generate")
def test_a_sweep_says_how_much_it_will_ask_for_before_it_asks(capsys):
    assert run(["A cat", "-n", "3", "--sweep", "model=pro,nb3"]) == 0
    assert capsys.readouterr().out.startswith("Sweep: 2 runs, 6 requests\nSweep 1/2: model=pro\n")


def test_a_failed_run_is_kept_when_reporting_it_is_interrupted(
    fake_api, tmp_path, capsys, monkeypatch
):
    fake_api([response(types.Part(text="One."), image_part()), OSError("request failed")])

    class Stopped(io.StringIO):
        def write(self, text: str) -> int:
            if text.startswith("Error generating image"):
                raise KeyboardInterrupt
            return super().write(text)

    monkeypatch.setattr(sys, "stderr", Stopped())
    argv = ["A cat", "--json", "--sidecar", "-n", "2", "--sweep", "temperature=0.5,1"]
    assert run([*argv, "--name", "cat", "-o", str(tmp_path)]) == cli.EXIT_INTERRUPTED
    document = json.loads(capsys.readouterr().out)
    failed, never = document["runs"]
    # The run that was not sent is still listed.
    assert (never["sent"], never["requests"], never["files"]) == (False, 0, [])
    assert never["error"] == "the command was interrupted before it"
    image, sidecar = tmp_path / "cat_0.5_1.png", tmp_path / "cat_0.5_1.json"
    assert failed["error"] == "request failed"
    assert failed["files"] == [str(image)]
    assert [said["text"] for said in failed["responses"]] == [["One."]]
    assert document["files"] == [str(image)]
    assert failed["sidecars"] == [str(sidecar)]
    assert document["error"] == "request failed"
    assert image.exists()
    assert sidecar.exists()


def test_a_sweep_whose_names_do_not_all_fit_sends_nothing(fake_api, tmp_path, capsys):
    calls = fake_api()
    argv = ["A cat", "--name", "a" * 238, "--sweep", "model=pro,flash-lite", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_USAGE
    assert "Cannot write to the output directory" in capsys.readouterr().err
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_a_sweep_reads_its_input_once(fake_api, tmp_path):
    calls = fake_api()
    source = tmp_path / "in.png"
    source.write_bytes(png_bytes())
    argv = ["A cat", "-i", str(source), "--sweep", "temperature=0.2,0.8", "-o", str(tmp_path)]
    assert run(argv) == 0
    first, second = (call["contents"][1] for call in calls)
    assert first is second


def test_a_sweep_without_credentials_sends_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(
        execution, "choose_client", Mock(side_effect=CredentialsError("None found."))
    )
    argv = ["A cat", "--sweep", "temperature=0.5,1.5", "-o", str(tmp_path / "out")]
    assert run(argv) == cli.EXIT_FAILED
    assert "Error: None found." in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("written", ["here{null}dir", "~us{null}er/abc"])
def test_an_output_directory_from_the_config_file_with_a_null_in_it_is_a_usage_error(
    fake_api, config_home, capsys, written
):
    calls = fake_api()
    config_home.parent.mkdir(parents=True)
    # TOML's escape for a null character, which a path cannot contain.
    null = chr(92) + "u0000"
    directory = written.format(null=null)
    config_home.write_text(f'output-dir = "{directory}"\n', encoding="utf-8")
    assert run(["A cat", "--json"]) == cli.EXIT_USAGE
    error = json.loads(capsys.readouterr().out)["error"]
    assert "null character" in error
    assert f"--output-dir comes from the config file {config_home}" in error
    assert calls == []


def test_like_leaves_the_shape_of_a_mask_edit_to_its_input_whatever_the_config_says(
    generate, tmp_path, config_home
):
    config_home.parent.mkdir(parents=True)
    config_home.write_text('aspect = "16:9"\n', encoding="utf-8")
    base, mask = mask_files(tmp_path)
    image = tmp_path / "edited.png"
    pnginfo = PngInfo()
    for key, value in ImageRequest("Add a balloon", inputs=[base], mask=mask).metadata().items():
        pnginfo.add_text(key, value)
    Image.new("RGB", (4, 4)).save(image, pnginfo=pnginfo)
    assert run(["--like", str(image), "-i", str(base), "--mask", str(mask)]) == 0
    assert sent(generate).effective_aspect_ratio is None


def test_a_sweep_whose_last_images_name_would_not_fit_sends_nothing(fake_api, tmp_path, capsys):
    calls = fake_api()
    argv = ["A cat", "--name", "a" * 242, "--sweep", "temperature=0.1,0.2", "-n", "1000"]
    assert run([*argv, "--format", "webp", "-o", str(tmp_path)]) == cli.EXIT_USAGE
    assert "Cannot write to the output directory" in capsys.readouterr().err
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_a_sweep_stops_when_a_file_cannot_be_written(fake_api, tmp_path, capsys, monkeypatch):
    calls = fake_api()
    refuse_to_create(monkeypatch, "_1.jpg", OSError(28, "No space left on device"))
    argv = ["A cat", "--sweep", "temperature=0.1,0.5,1.0", "--name", "cat", "-o", str(tmp_path)]
    assert run([*argv, "--json"]) == cli.EXIT_FAILED
    out, err = capsys.readouterr()
    # The other two runs would be charged for, and could not be saved either.
    assert len(calls) == 1
    document = json.loads(out)
    assert [run_["sent"] for run_ in document["runs"]] == [True, False, False]
    not_sent = "an earlier run could not write to the output directory"
    assert [run_["error"] for run_ in document["runs"]][1:] == [not_sent, not_sent]
    assert "No space left on device" in document["error"]
    assert f"2 runs after it not sent: {not_sent}.\n" in err
    assert "1 of 3 runs failed, and 2 not sent.\n" in err
    assert sorted(path.name for path in tmp_path.iterdir()) == []


def test_the_last_run_of_a_sweep_that_cannot_write_leaves_none_unsent(
    fake_api, tmp_path, capsys, monkeypatch
):
    fake_api()
    refuse_to_create(monkeypatch, "cat_0.5_1.jpg", OSError(28, "No space left on device"))
    argv = ["A cat", "--sweep", "temperature=0.1,0.5", "--name", "cat", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert "not sent" not in err
    assert "1 of 2 runs failed.\n" in err


def test_json_says_which_input_an_upscaled_image_is_of(fake_api, tmp_path, capsys):
    inputs = [tmp_path / "blue.png", tmp_path / "green.png"]
    for path in inputs:
        path.write_bytes(png_bytes())
    fake_api([response(image_part(), types.Part(inline_data=types.Blob(mime_type="image/png")))])
    argv = ["--upscale", "--image-size", "4K", "--json", "-o", str(tmp_path / "out")]
    assert run([*argv, "-i", str(inputs[0]), "-i", str(inputs[1])]) == 0
    (answer,) = json.loads(capsys.readouterr().out)["runs"][0]["responses"]
    assert [(image["position"], image["source"]) for image in answer["images"]] == [
        (1, str(inputs[0]))
    ]
    assert answer["unsaved"] == [
        {"position": 2, "reason": "it came empty", "source": str(inputs[1])}
    ]


def _stdout_that_fails(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    real_print = print

    def print_(*args: Any, **kwargs: Any) -> None:
        if kwargs.get("file") is None:
            raise error
        real_print(*args, **kwargs)

    monkeypatch.setattr("builtins.print", print_)
    monkeypatch.setattr(os, "dup2", lambda *_args: None)


def test_quiet_output_that_cannot_be_written_stops_the_command(
    fake_api, tmp_path, capsys, monkeypatch
):
    calls = fake_api()
    _stdout_that_fails(monkeypatch, OSError(28, "No space left on device"))
    assert run(["A cat", "--quiet", "-n", "3", "-o", str(tmp_path)]) == cli.EXIT_FAILED
    # If the paths cannot be printed, no more requests are sent.
    assert len(calls) == 1
    assert "Error: Cannot write to standard output: [Errno 28] No space left on device" in (
        capsys.readouterr().err
    )


def _ascii_stdout(monkeypatch: pytest.MonkeyPatch) -> io.BytesIO:
    written = io.BytesIO()
    stream = io.TextIOWrapper(written, encoding="ascii", write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(os, "dup2", lambda *_args: None)
    return written


def test_a_quiet_path_the_stream_cannot_spell_stops_the_command(fake_api, tmp_path, monkeypatch):
    calls = fake_api()
    _ascii_stdout(monkeypatch)
    argv = ["A cat", "--quiet", "-n", "3", "--name", "café", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_FAILED
    assert len(calls) == 1


def test_json_is_printed_whatever_the_stream_can_spell(fake_api, tmp_path, monkeypatch):
    photo = tmp_path / "café.png"
    photo.write_bytes(png_bytes())
    fake_api([response(image_part())])
    written = _ascii_stdout(monkeypatch)
    argv = ["--upscale", "--image-size", "4K", "--json", "--name", "big", "-i", str(photo)]
    assert run([*argv, "-o", str(tmp_path / "out")]) == 0
    (image,) = json.loads(written.getvalue().decode("ascii"))["runs"][0]["responses"][0]["images"]
    assert image["source"] == str(photo)


def test_quiet_prints_each_path_under_the_directory_as_it_was_given(
    fake_api, tmp_path, capsys, monkeypatch
):
    fake_api()
    monkeypatch.chdir(tmp_path)
    assert run(["A cat", "--quiet", "--name", "cat", "-o", "out"]) == 0
    assert capsys.readouterr().out == "out/cat_1.jpg\n"


def test_json_says_which_runs_asked_the_api_for_anything(
    fake_api, tmp_path, capsys, interrupted_at
):
    calls = fake_api()
    interrupted_at("Sending request")
    argv = ["A cat", "--sweep", "temperature=0.1,0.5", "--json", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_INTERRUPTED
    runs = json.loads(capsys.readouterr().out)["runs"]
    assert calls == []
    assert [(run_["sent"], run_["requests"]) for run_ in runs] == [(False, 0), (False, 0)]
    assert [run_["error"] for run_ in runs] == [
        "Interrupted",
        "the command was interrupted before it",
    ]


def test_an_interrupt_while_the_runs_are_made_ready_lists_them_all(monkeypatch, tmp_path, capsys):
    def interrupted(_find_key: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(execution, "choose_client", interrupted)
    argv = ["A cat", "--sweep", "temperature=0.1,0.5,1.0", "--json", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_INTERRUPTED
    document = json.loads(capsys.readouterr().out)
    assert [(run_["sent"], run_["requests"]) for run_ in document["runs"]] == [(False, 0)] * 3
    assert document["error"] == "Interrupted"


def test_json_accounts_for_images_in_hand_when_the_run_is_interrupted(
    fake_api, tmp_path, capsys, interrupted_at
):
    inputs = [tmp_path / "blue.png", tmp_path / "green.png"]
    for path in inputs:
        path.write_bytes(png_bytes())
    fake_api([response(types.Part(text="Here."), image_part(), image_part())])
    interrupted_at("Model response")
    argv = ["--upscale", "--image-size", "4K", "--json", "-o", str(tmp_path / "out")]
    assert run([*argv, "-i", str(inputs[0]), "-i", str(inputs[1])]) == cli.EXIT_INTERRUPTED
    (answer,) = json.loads(capsys.readouterr().out)["runs"][0]["responses"]
    assert answer["images"] == []
    assert answer["unsaved"] == [
        {"position": place, "reason": "the run stopped before it was reached", "source": str(path)}
        for place, path in enumerate(inputs, start=1)
    ]


def test_quiet_output_that_is_closed_stops_the_command(fake_api, tmp_path, capsys, monkeypatch):
    calls = fake_api()
    _stdout_that_fails(monkeypatch, ValueError("I/O operation on closed file."))
    assert run(["A cat", "--quiet", "-n", "3", "-o", str(tmp_path)]) == cli.EXIT_FAILED
    assert len(calls) == 1
    assert "Cannot write to standard output: I/O operation on closed file." in (
        capsys.readouterr().err
    )


def test_a_standard_output_without_a_descriptor_can_fail_too(fake_api, tmp_path, monkeypatch):
    class Full:  # a stand-in for the stream, with no fileno()
        def write(self, _text: str) -> int:
            raise OSError(28, "No space left on device")

        def flush(self) -> None:
            pass

    fake_api()
    monkeypatch.setattr(sys, "stdout", Full())
    assert run(["A cat", "--quiet", "-o", str(tmp_path)]) == cli.EXIT_FAILED


def test_an_interrupt_before_there_is_a_plan_lists_no_runs(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_plan", Mock(side_effect=KeyboardInterrupt()))
    assert run(["A cat", "--json"]) == cli.EXIT_INTERRUPTED
    assert json.loads(capsys.readouterr().out)["runs"] == []


@pytest.mark.parametrize("mode", ["--quiet", "--json", "--name=cat"])
def test_a_command_with_no_standard_output_sends_nothing(
    fake_api, tmp_path, capsys, monkeypatch, mode
):
    calls = fake_api()
    monkeypatch.setattr(sys, "stdout", None)
    assert run(["A cat", mode, "-n", "3", "-o", str(tmp_path)]) == cli.EXIT_FAILED
    assert calls == []
    assert "Error: Cannot write to standard output: there is none" in capsys.readouterr().err


def test_json_lists_a_whole_response_once_when_the_run_stops_right_after(
    fake_api, tmp_path, capsys, interrupted_at
):
    fake_api([response(image_part())])
    interrupted_at("Response held no SVG")
    argv = ["An icon", "--svg", "--sidecar", "--json", "--name", "icon", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_INTERRUPTED
    (answer,) = json.loads(capsys.readouterr().out)["runs"][0]["responses"]
    (image,) = answer["images"]
    assert (Path(image["path"]).name, Path(image["sidecar"]).name) == ("icon_1.png", "icon_1.json")
    assert answer["unsaved"] == []


def _unreachable_images(tmp_path: Path) -> dict[str, Path]:
    """Return image paths that cannot be accessed, by the reason."""
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    return {"permission": locked / "cat.jpg", "too long": tmp_path / f"{'a' * 300}.jpg"}


@pytest.fixture
def unreachable(tmp_path):
    paths = _unreachable_images(tmp_path)
    yield paths
    (tmp_path / "locked").chmod(0o700)


@pytest.mark.parametrize("problem", ["permission", "too long"])
def test_like_reports_an_image_the_disk_will_not_look_at(generate, unreachable, capsys, problem):
    if problem == "permission" and os.access(unreachable[problem].parent, os.X_OK):
        pytest.skip("this user is not kept out of any directory")
    assert run(["--like", str(unreachable[problem]), "--json"]) == cli.EXIT_USAGE
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert document["runs"] == []
    assert document["error"].startswith(f"Cannot read {unreachable[problem]}: ")
    generate.assert_not_called()


@pytest.mark.parametrize("problem", ["permission", "too long"])
def test_imageinfo_reports_an_image_the_disk_will_not_look_at(unreachable, capsys, problem):
    if problem == "permission" and os.access(unreachable[problem].parent, os.X_OK):
        pytest.skip("this user is not kept out of any directory")
    assert info.main([str(unreachable[problem])]) == 2
    assert f"Cannot read {unreachable[problem]}: " in capsys.readouterr().err


def test_like_reports_a_missing_image_whose_sidecar_name_would_not_fit(generate, tmp_path, capsys):
    image = tmp_path / f"{'a' * 251}.jpg"
    assert run(["--like", str(image), "--json"]) == cli.EXIT_USAGE
    document = json.loads(capsys.readouterr().out)
    assert (document["runs"], document["error"]) == ([], f"File not found: {image}")
    assert info.main([str(image)]) == 2
    generate.assert_not_called()


def _upscaled(tmp_path: Path, fake_api: Any) -> tuple[list[Path], list[Path]]:
    """Upscale two photos in one request. Returns the inputs and the saved images."""
    inputs = [tmp_path / "blue.png", tmp_path / "green.png"]
    for path, color in zip(inputs, ("blue", "green"), strict=True):
        path.write_bytes(png_bytes(color))
    fake_api([response(image_part("blue"), image_part("green"))])
    argv = ["--upscale", "--image-size", "4K", "--sidecar", "--name", "big", "-o"]
    assert run([*argv, str(tmp_path / "out"), "-i", str(inputs[0]), "-i", str(inputs[1])]) == 0
    return inputs, [tmp_path / "out" / "big_1.png", tmp_path / "out" / "big_2.png"]


def test_like_one_image_of_an_upscale_sends_the_input_it_was_made_from(fake_api, tmp_path, capsys):
    inputs, saved = _upscaled(tmp_path, fake_api)
    calls = fake_api([response(image_part("green"))])
    capsys.readouterr()
    assert run(["--like", str(saved[1]), "-o", str(tmp_path / "again")]) == 0
    (call,) = calls
    assert len(call["contents"]) == 1
    assert (
        f"Using the inputs named by the record of {saved[1]}, as the one of its 2 inputs "
        f"this image was enlarged from: {inputs[1]}"
    ) in capsys.readouterr().err


def test_like_an_upscaled_image_takes_inputs_given_in_place_of_its_own(fake_api, tmp_path):
    inputs, saved = _upscaled(tmp_path, fake_api)
    calls = fake_api([response(image_part(), image_part())])
    argv = ["--like", str(saved[1]), "-i", str(inputs[0]), "-i", str(inputs[1])]
    assert run([*argv, "-o", str(tmp_path / "again")]) == 0
    assert len(calls[0]["contents"]) == 2


def test_like_will_not_take_the_record_of_a_file_that_has_been_replaced(fake_api, tmp_path, capsys):
    _inputs, saved = _upscaled(tmp_path, fake_api)
    calls = fake_api()
    saved[0].write_bytes(png_bytes("red"))
    capsys.readouterr()
    assert run(["--like", str(saved[0]), "--json"]) == cli.EXIT_USAGE
    document = json.loads(capsys.readouterr().out)
    assert "is not the record of" in document["error"]
    assert (document["runs"], calls) == ([], [])


def test_imageinfo_shows_what_a_sidecar_says_of_its_image(fake_api, tmp_path, capsys):
    inputs, saved = _upscaled(tmp_path, fake_api)
    capsys.readouterr()
    assert info.main([str(saved[1])]) == 0
    out = capsys.readouterr().out
    assert "image file: big_2.png" in out
    assert "image position: 2 of 2" in out
    assert f"image source: {inputs[1]}" in out


def test_like_sends_the_input_an_image_was_made_from_wherever_the_run_went_since(
    fake_api, tmp_path, monkeypatch
):
    # Two inputs with the same name. The run changes to the first one's directory
    # while saving, where the relative path "x.png" is the wrong file.
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.png").write_bytes(png_bytes("green"))
    (tmp_path / "x.png").write_bytes(png_bytes("blue"))
    monkeypatch.chdir(tmp_path)
    fake_api([response(image_part("green"), image_part("blue"))])
    request = ImageRequest(inputs=["other/x.png", "x.png"], upscale=True, image_size="4K")
    saved = generate_images(
        request,
        "out",
        name="big",
        sidecar=True,
        on_saved=lambda _path: os.chdir(tmp_path / "other"),
    ).files
    calls = fake_api([response(image_part("blue"))])
    assert (
        run(["--like", str(tmp_path / "out" / saved[1].name), "-o", str(tmp_path / "again")]) == 0
    )
    (part,) = calls[0]["contents"]
    assert part.inline_data.data == png_bytes("blue")


def _standing(config_home: Path, text: str) -> None:
    config_home.parent.mkdir(parents=True)
    config_home.write_text(text, encoding="utf-8")


def test_like_a_png_asks_for_no_more_than_it_recorded_whatever_the_config_says(
    generate, tmp_path, config_home, capsys
):
    _standing(config_home, 'temperature = 1.5\nimage-size = "8K"\n')
    image = png_with_text(tmp_path / "saved.png", **ImageRequest("A cat").metadata())
    assert run(["--like", str(image)]) == 0
    again = sent(generate)
    # The record says that these had their defaults, so the config file is not used.
    assert (again.temperature, again.image_size) == (None, None)
    assert "does not say whether" not in capsys.readouterr().err
    # An explicit value still counts.
    generate.reset_mock()
    assert run(["--like", str(image), "--temperature", "0.3"]) == 0
    assert sent(generate).temperature == 0.3


def test_like_an_older_png_says_what_it_takes_from_the_config_file(
    generate, tmp_path, config_home, capsys
):
    _standing(config_home, 'temperature = 1.5\nimage-size = "8K"\nthinking = "high"\n')
    image = png_with_text(
        tmp_path / "saved.png",
        prompt="A cat",
        model="gemini-nano-banana-3",
        thinking_level="medium",
    )
    assert run(["--like", str(image), "--unset", "image-size"]) == 0
    again = sent(generate)
    assert (again.temperature, again.image_size, again.thinking_level) == (1.5, None, "medium")
    err = capsys.readouterr().err
    assert (
        f"The record of {image} does not say whether --temperature was set: "
        f"using 1.5 from the config file {config_home}"
    ) in err
    # No notice for an option that was unset, or that the record does name.
    assert "--image-size" not in err
    assert "--thinking" not in err


def test_like_an_older_png_says_nothing_of_an_option_that_is_swept(
    generate, tmp_path, config_home, capsys
):
    _standing(config_home, "temperature = 1.5\n")
    image = png_with_text(tmp_path / "saved.png", prompt="A cat", model="gemini-nano-banana-3")
    assert run(["--like", str(image), "--sweep", "temperature=0.1,0.9"]) == 0
    assert generate.call_count == 2
    assert "does not say whether" not in capsys.readouterr().err


def test_like_a_png_of_a_later_version_sends_nothing_wherever_its_text_lies(
    generate, tmp_path, capsys
):
    image = png_with_text(tmp_path / "saved.png", record_version="3", prompt="A cat")
    assert run(["--like", str(text_moved_after_pixels(image))]) == 2
    generate.assert_not_called()
    assert "it is version 3 of that text" in capsys.readouterr().err


def test_like_a_png_whose_text_is_after_its_pixels_asks_for_what_it_recorded(
    generate, tmp_path, config_home, capsys
):
    _standing(config_home, 'temperature = 1.5\nimage-size = "8K"\n')
    metadata = ImageRequest("A cat", temperature=0.5).metadata()
    image = text_moved_after_pixels(png_with_text(tmp_path / "saved.png", **metadata))
    assert run(["--like", str(image)]) == 0
    again = sent(generate)
    assert (again.temperature, again.image_size) == (0.5, None)
    assert "does not say whether" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "text",
    [
        {"record_version": "2", "prompt": "boat"},
        {**ImageRequest("A cat").metadata(), "google_search": "tru"},
        {**ImageRequest("A cat").metadata(), "mask_edit": "true"},
    ],
)
def test_like_a_png_of_version_two_that_is_not_whole_sends_nothing(
    generate, tmp_path, config_home, capsys, text
):
    _standing(config_home, 'model = "pro"\naspect = "16:9"\n')
    image = png_with_text(tmp_path / "saved.png", **text)
    assert run(["--like", str(image)]) == 2
    generate.assert_not_called()
    assert "which is not what version 2 of that text holds" in capsys.readouterr().err


def test_like_an_older_png_says_nothing_of_a_value_no_run_of_a_sweep_uses(
    generate, tmp_path, config_home, capsys
):
    _standing(config_home, 'image-size = "1024x1024"\ntemperature = 1.5\n')
    image = png_with_text(tmp_path / "saved.png", prompt="A cat", model="gemini-nano-banana-3")
    assert run(["--like", str(image), "--sweep", "aspect=1:1,16:9"]) == 0
    assert [call.args[0].image_size for call in generate.call_args_list] == [None, None]
    err = capsys.readouterr().err
    # The size was dropped in every run, because of the swept ratios.
    assert "--image-size" not in err
    # A notice that applies to both runs is shown once.
    assert err.count("does not say whether --temperature was set: using 1.5") == 1


@pytest.mark.parametrize(
    ("written", "argv"),
    [
        ('sidecar = "yes"', ["--unset", "sidecar"]),
        ('sidecar = "yes"', ["--no-sidecar"]),
        ("output-dir = 3", ["-o", "elsewhere"]),
        ("output-dir = 3", ["--unset", "output-dir"]),
        ('output-dir = "~nobody-by-this-name/a"', ["-o", "elsewhere"]),
        ('temperature = "warm"', ["--temperature", "1"]),
        ('temperature = "warm"', ["--sweep", "temperature=0.1,0.9"]),
        ("model = 3", ["--model", "nb3"]),
        ("number = 0", ["-n", "2"]),
        # Dropped for an upscale, so this is not used either.
        ('number = "many"', ["--upscale", "-i", "a.jpg", "--image-size", "4K"]),
    ],
)
def test_a_value_of_the_config_file_that_is_not_used_is_not_at_fault(
    generate, config_home, written, argv
):
    configured(config_home, written)
    assert run([*(() if "--upscale" in argv else ("A cat",)), *argv]) == 0
    generate.assert_called()


@pytest.mark.parametrize("written", ["sidecar = ", 'sidecars = "yes"'])
def test_a_config_file_has_to_be_one_whatever_is_given_in_its_place(generate, config_home, written):
    configured(config_home, written)
    assert run(["A cat", "--unset", "sidecar"]) == cli.EXIT_USAGE
    generate.assert_not_called()


def test_an_error_about_where_files_go_says_where_the_value_came_from(
    generate, config_home, capsys
):
    configured(config_home, "output-dir = 3")
    assert run(["A cat"]) == cli.EXIT_USAGE
    assert f"\n  --output-dir comes from the config file {config_home}\n" in capsys.readouterr().err
    generate.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "used"), [(["--temperature", "1"], 1), (["--unset", "temperature"], None)]
)
def test_a_recorded_temperature_that_is_no_number_can_be_replaced(generate, tmp_path, argv, used):
    text = {**ImageRequest("A cat").metadata(), "temperature": "warm"}
    image = png_with_text(tmp_path / "saved.png", **text)
    assert run(["--like", str(image), *argv]) == 0
    assert sent(generate).temperature == used


def test_a_recorded_temperature_that_is_no_number_is_a_usage_error_where_it_is_used(
    generate, tmp_path, capsys
):
    text = {**ImageRequest("A cat").metadata(), "temperature": "warm"}
    image = png_with_text(tmp_path / "saved.png", **text)
    assert run(["--like", str(image)]) == cli.EXIT_USAGE
    assert (
        f"temperature must be a number, not str\n  --temperature comes from the record of {image}\n"
    ) in capsys.readouterr().err
    generate.assert_not_called()


def test_an_answer_with_nothing_in_it_fails_the_command_and_not_the_rest_of_a_sweep(
    fake_api, tmp_path, capsys
):
    empty = types.GenerateContentResponse()
    calls = fake_api([response(image_part()), empty, response(image_part())])
    argv = ["A cat", "--json", "--sweep", "temperature=0.1,0.5,0.9", "-o", str(tmp_path)]
    assert run(argv) == cli.EXIT_FAILED
    document = json.loads(capsys.readouterr().out)
    assert len(calls) == 3
    assert "The API's answer held nothing" in document["error"]
    assert [run_["error"] is None for run_ in document["runs"]] == [True, False, True]
    assert (len(document["files"]), document["runs"][1]["responses"]) == (2, [])
