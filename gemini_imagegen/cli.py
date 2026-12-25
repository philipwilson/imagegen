"""The gemini-imagegen command.

Exit status:
    0    every request was answered, and at least one file was saved
    1    a request failed, or nothing was saved
    2    the command could not be run as written: a mistake on the command line
         or in the config file, an unusable input file, or an output directory
         that cannot be written to
    130  interrupted (Ctrl-C)
    143  ended by SIGTERM, and 129 by SIGHUP, which a closing terminal sends. The
         command first stops as it does for Ctrl-C

reporting.py describes what is printed.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dotenv import dotenv_values, find_dotenv

from ._signals import ending_signals_interrupt
from .arguments import OutputMode, UsageError, build_parser, output_mode, parser_and_options
from .errors import ImagegenError, RequestError
from .jobs import Report
from .reporting import (
    JsonReporter,
    ProgressReporter,
    QuietReporter,
    StandardOutputError,
    discard,
    require_stdout,
    warnings_printed,
    write_stderr,
)
from .settings import load_plan

if TYPE_CHECKING:  # importing it loads the SDK, which --help does without
    from .client import ApiKey

__all__ = ["build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # the same as argparse
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
_EXIT_SIGNALLED = 128  # plus the number of the signal
_REPORTERS = {
    OutputMode.PROGRESS: ProgressReporter,
    OutputMode.QUIET: QuietReporter,
    OutputMode.JSON: JsonReporter,
}
# The prompt argument that stands for standard input.
_STDIN = "-"
# The variable that makes python-dotenv ignore .env files, and the values that do so.
_DOTENV_DISABLED = ("PYTHON_DOTENV_DISABLED", ("1", "true", "t", "yes", "y"))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    arguments = sys.argv[1:] if argv is None else list(argv)
    with ending_signals_interrupt() as received:
        try:
            status = _run(arguments)
        except StandardOutputError as e:
            discard(sys.stdout)
            if str(e):
                write_stderr(f"Error: {e}")
            status = EXIT_FAILED
        except KeyboardInterrupt:  # while reporting, for example
            status = EXIT_INTERRUPTED
    return _EXIT_SIGNALLED + received[0] if received else status


def _run(arguments: Sequence[str]) -> int:
    parser, options = parser_and_options()
    reporter = _REPORTERS[output_mode(arguments)]()
    report = Report(())
    try:
        given = _given(parser, arguments)
        reporter = _REPORTERS[given.pop("output", OutputMode.PROGRESS)]()
        require_stdout()
        # Imported here because it loads the SDK, which --help does without. That takes
        # long enough to be interrupted.
        from .execution import execute  # noqa: PLC0415

        plan = load_plan(given, options)
        reporter.planned(plan)
        with warnings_printed():
            report = execute(
                [run.job for run in plan.runs],
                plan.output_dir,
                sidecar=plan.sidecar,
                find_key=_api_key_from_file,
                observer=reporter,
            )
    except UsageError as e:
        reporter.failed(str(e), parser.format_usage())
        return EXIT_USAGE
    except ImagegenError as e:
        # A mistake in the command, or missing credentials. Nothing was sent.
        reporter.failed(str(e))
        return EXIT_USAGE if isinstance(e, RequestError) else EXIT_FAILED
    except KeyboardInterrupt:  # before execute() was called, or as it returned
        report = replace(report, interrupted=True)
    reporter.ended(report)
    if report.interrupted:
        return EXIT_INTERRUPTED
    saved = any(result.files for result in report.results)
    return 0 if saved and report.failure is None else EXIT_FAILED


def _given(parser: argparse.ArgumentParser, arguments: Sequence[str]) -> dict[str, Any]:
    """Return the options that the command line gives by field, with the prompt read.

    Raises UsageError if the command line is invalid, or if its prompt is empty or cannot
    be read. ImageRequest checks whether a prompt is needed.
    """
    given = vars(parser.parse_args(arguments))
    file: Path | None = given.pop("prompt_file", None)
    if file is not None:
        if "prompt" in given:
            parser.error("Cannot specify both a prompt and --prompt-file/-f")
        try:
            given["prompt"] = _without_edges(file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as e:
            parser.error(f"Cannot read --prompt-file {file}: {e}")
        if not given["prompt"]:
            parser.error(f"--prompt-file {file} is empty")
    elif given.get("prompt") == _STDIN:
        if sys.stdin is None:
            parser.error("Cannot read the prompt from standard input: there is none")
        try:
            given["prompt"] = _without_edges(sys.stdin.read())
        except (OSError, UnicodeDecodeError) as e:
            parser.error(f"Cannot read the prompt from standard input: {e}")
        if not given["prompt"]:
            parser.error("Standard input held no prompt")
    return given


def _without_edges(text: str) -> str:
    """Return text without the byte order mark that some editors write, and without blank ends."""
    return text.removeprefix("\N{BYTE ORDER MARK}").strip()


def _api_key_from_file() -> "ApiKey | None":
    """Return the API key in the .env file of the working directory or the nearest above.

    Returns None if there is no such file or no key in it. choose_client() calls this
    only if the environment does not decide which credentials to use. Raises
    RequestError if the file cannot be read.
    """
    # Imported here because it loads the SDK, which --help does without.
    from .client import API_KEY_VARIABLES, ApiKey  # noqa: PLC0415

    variable, on = _DOTENV_DISABLED
    if os.environ.get(variable, "").strip().lower() in on:
        return None
    path = find_dotenv(usecwd=True)
    if not path:
        return None
    # Take only an API key, and take it literally. The file may come from someone else's
    # checkout, so it must not decide where requests are sent or which other credentials
    # are used. A reference such as ${OTHER} could send any other secret as the key.
    try:
        found = dotenv_values(path, encoding="utf-8", interpolate=False)
    except (OSError, UnicodeDecodeError) as e:
        raise RequestError(f"Cannot read {path}: {e}") from e
    for name in API_KEY_VARIABLES:
        value = found.get(name) or ""
        # A variable that the environment sets to nothing stays empty.
        if value.strip() and name not in os.environ:
            return ApiKey(value, f"{name} from {path}")
    return None
