"""Command-line interface for Gemini image generation.

Exit status: 0 if every request was answered and at least one file was saved,
1 if a request failed, a run was not sent or nothing was saved, 2 for a command that could not be
run as written (a mistake on the command line or in the config file, an
unusable input file or an output directory that cannot be written to), 130 if
interrupted.

Standard output carries the progress of the run, or with --quiet only the
path of each file as it is saved, or with --json one JSON document; warnings
and errors always go to standard error.

Where an option gets its value, and the requests a command makes, are for
settings.py.
"""

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dotenv import dotenv_values, find_dotenv

from .arguments import UsageError, build_parser, parser_and_options
from .errors import (
    GenerationError,
    GenerationInterrupted,
    ImagegenError,
    OutputError,
    RequestError,
)
from .reporting import (
    Console,
    RunOutcome,
    StandardOutputError,
    format_count,
    library_log_sent_to,
    print_document,
    report_failure,
    require_stdout,
    summary,
    write_stdout,
)
from .result import GenerationResult
from .settings import Plan, Run, load_plan

if TYPE_CHECKING:  # the module loads the SDK, which a command that sends nothing leaves alone
    from .execution import PreparedRun

__all__ = ["build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # what argparse itself exits with
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
# Given as the prompt, it stands for standard input, as it does for a file elsewhere.
_STDIN = "-"
# Why a run was not sent: one before it could not write its files, or the user stopped the command.
_CANNOT_WRITE = "an earlier run could not write to the output directory"
_INTERRUPTED_BEFORE = "the command was interrupted before it"
# Set to one of these, python-dotenv's own switch keeps the file from being read.
_DOTENV_DISABLED = ("PYTHON_DOTENV_DISABLED", ("1", "true", "t", "yes", "y"))


def _resolve_prompt(parser: argparse.ArgumentParser, given: Mapping[str, Any]) -> str | None:
    """The prompt from the command line, standard input or --prompt-file; None if none was given.

    Raises UsageError if the place named cannot supply one. Whether the run
    needs a prompt, and whether an empty one will do, is for ImageRequest to
    say.
    """
    prompt: str | None = given.get("prompt")
    file: Path | None = given.get("prompt_file")
    if file is not None:
        if prompt is not None:
            parser.error("Cannot specify both a prompt and --prompt-file/-f")
        try:
            prompt = file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as e:
            parser.error(f"Cannot read --prompt-file {file}: {e}")
        if not prompt:
            parser.error(f"--prompt-file {file} is empty")
    elif prompt == _STDIN:
        try:
            prompt = sys.stdin.read().strip()
        except (OSError, UnicodeDecodeError) as e:
            parser.error(f"Cannot read the prompt from standard input: {e}")
        if not prompt:
            parser.error("Standard input held no prompt")
    return prompt


def _load_api_key_file() -> None:
    """Take an API key from a .env file in the working directory, or the nearest one above it.

    Only the variables that hold a key, and only those the environment does
    not set already. Raises RequestError if the file cannot be read.
    """
    # Imported here, so that a command that sends nothing does not load the SDK.
    from .client import API_KEY_VARIABLES  # noqa: PLC0415

    variable, on = _DOTENV_DISABLED
    if os.environ.get(variable, "").strip().lower() in on:
        return
    path = find_dotenv(usecwd=True)
    if not path:
        return
    try:
        found = dotenv_values(path, encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise RequestError(f"Cannot read {path}: {e}") from e
    for name, value in found.items():
        # An API key and nothing else: the file is found in whatever directory
        # the command runs in, which may be someone else's checkout, so it is
        # not trusted to say where requests are sent or which credential file
        # is loaded. One the environment sets is not looked at: it would not be used.
        if name in API_KEY_VARIABLES and value and name not in os.environ:
            if "\0" in value:  # which the environment cannot hold; the key itself is not shown
                raise RequestError(f"Cannot use {name} from {path}: it has a null character in it")
            os.environ[name] = value


def _not_sent(runs: Sequence[Run], why: str) -> list[RunOutcome]:
    """The outcomes of runs that were given up before anything was asked of the API."""
    return [RunOutcome(run, GenerationResult(), why, given_up=True) for run in runs]


def _print_path_in(output_dir: Path | str) -> Callable[[Path], None]:
    """What --quiet does with each saved file: print it as the directory was given.

    The library says where the file is in full; the command line shows it
    under the directory as it was written, as its other lines do.
    """
    return lambda path: write_stdout(Path(output_dir) / path.name)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    arguments = sys.argv[1:] if argv is None else list(argv)
    try:
        return _run(arguments)
    except StandardOutputError as e:
        _discard_standard_output()
        if str(e):
            print(f"Error: {e}", file=sys.stderr)
        return EXIT_FAILED


def _discard_standard_output() -> None:
    """Point standard output at nothing, so that flushing it as the program exits cannot fail."""
    # ValueError: it is closed, or no real file. AttributeError: a stand-in with no descriptor.
    with suppress(OSError, ValueError, AttributeError):
        nowhere = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(nowhere, sys.stdout.fileno())
        finally:
            os.close(nowhere)


def _run(arguments: Sequence[str]) -> int:
    parser, options = parser_and_options()
    try:
        given = vars(parser.parse_args(arguments))
        prompt = _resolve_prompt(parser, given)
    except UsageError as e:
        # Not parsed, so --json is looked for as it is written in full.
        if "--json" in arguments:
            print_document([], str(e))
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:  # while the prompt was being read
        print("\nInterrupted.", file=sys.stderr)
        if "--json" in arguments:
            print_document([], "Interrupted")
        return EXIT_INTERRUPTED
    given = {key: value for key, value in given.items() if key not in ("prompt", "prompt_file")}
    if prompt is not None:
        given["prompt"] = prompt
    as_json: bool = given.get("as_json", False)
    quiet: bool = given.get("quiet", False)
    progress = not (as_json or quiet)

    # Imported here, so that a command that sends nothing does not load the SDK.
    from .execution import prepared  # noqa: PLC0415

    require_stdout()
    outcomes: list[RunOutcome] = []
    plan: Plan | None = None
    try:
        _load_api_key_file()
        plan = load_plan(given, options)
        for notice in plan.notices:
            print(notice, file=sys.stderr)
        if len(plan.runs) > 1 and progress:
            # How much is about to be asked for, before any of it is.
            requests = sum(run.request.number for run in plan.runs)
            write_stdout(f"Sweep: {len(plan.runs)} runs, {format_count(requests, 'request')}")
        with ExitStack() as stack:
            stack.enter_context(library_log_sent_to(Console(progress=progress)))
            # Every run is made ready before the first is sent: see prepared().
            ready = stack.enter_context(
                prepared(
                    [(run.request, run.name) for run in plan.runs],
                    plan.output_dir,
                    sidecar=plan.sidecar,
                    # The paths are what --quiet is for: one that cannot be printed ends
                    # the run, as whatever this function raises does.
                    on_saved=_print_path_in(plan.output_dir) if quiet else None,
                )
            )
            _send_each(plan.runs, ready, outcomes, progress=progress)
    except ImagegenError as e:
        # Nothing a later run could do better: a mistake in the command, or no credentials.
        if as_json:
            print_document(outcomes, str(e))
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_USAGE if isinstance(e, RequestError) else EXIT_FAILED
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        if plan is not None:
            # Each run has an outcome, in order, so the ones without are the rest.
            outcomes.extend(_not_sent(plan.runs[len(outcomes) :], _INTERRUPTED_BEFORE))
        if as_json:
            print_document(outcomes, "Interrupted")
        return EXIT_INTERRUPTED

    if as_json:
        print_document(outcomes, None)
    return _status(outcomes, progress=progress)


def _send_each(
    runs: Sequence[Run],
    ready: Sequence["PreparedRun"],
    outcomes: list[RunOutcome],
    *,
    progress: bool,
) -> None:
    """Send the runs in order, adding what became of each to outcomes as it is known.

    outcomes is the caller's, so that it has them whatever ends this. What
    ends it, and what does not:

    - The API refuses a run, after any retries: the failure is its outcome,
      and the next run is sent. It may fare better.
    - A file cannot be written: the runs after it are not sent, and say so.
      They write to the same place, and would be paid for all the same.
    - An interrupt: the run's outcome is what it had come to, and the
      interrupt is raised again. The runs after it have no outcome yet.
    """
    for number, (run, prepared_run) in enumerate(zip(runs, ready, strict=True), start=1):
        if progress:
            if run.swept:
                write_stdout(f"Sweep {number}/{len(runs)}: {run.sweep}")
            write_stdout(summary(run.request))
        cannot_write = False
        try:
            outcome = RunOutcome(run, prepared_run.send())
        except GenerationError as e:
            outcome = RunOutcome(run, e.result, str(e))
            cannot_write = isinstance(e, OutputError)
        except GenerationInterrupted as e:
            outcomes.append(RunOutcome(run, e.result, "Interrupted"))
            raise
        # Kept before it is reported: a stop during the report does not lose it.
        outcomes.append(outcome)
        if outcome.error is not None:
            report_failure(outcome, progress)
        if cannot_write:
            unsent = _not_sent(runs[number:], _CANNOT_WRITE)
            outcomes.extend(unsent)
            if unsent:
                print(
                    f"{format_count(len(unsent), 'run')} after it not sent: {_CANNOT_WRITE}.",
                    file=sys.stderr,
                )
            return


def _status(outcomes: Sequence[RunOutcome], *, progress: bool) -> int:
    """The exit status of a command that ran to its end, with the line that explains it.

    A run that failed makes it EXIT_FAILED, and so does a command that
    saved nothing; one that was given up counts as neither sent nor failed.
    """
    given_up = sum(outcome.given_up for outcome in outcomes)
    failed = sum(outcome.error is not None for outcome in outcomes) - given_up
    if failed:
        if len(outcomes) > 1:
            print(
                f"{failed} of {format_count(len(outcomes), 'run')} failed"
                f"{f', and {given_up} not sent' if given_up else ''}.",
                file=sys.stderr,
            )
        return EXIT_FAILED
    saved = sum(len(outcome.result.files) for outcome in outcomes)
    if not saved:
        print("No image was saved.", file=sys.stderr)
        return EXIT_FAILED
    if progress:
        write_stdout(f"\nSaved {format_count(saved, 'file')}")
    return 0
