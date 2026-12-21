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
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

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
    OutputClosedError,
    RunOutcome,
    format_count,
    library_log_sent_to,
    print_document,
    report_failure,
    summary,
    write_stdout,
)
from .result import GenerationResult
from .settings import load_plan

__all__ = ["build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # what argparse itself exits with
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
# Given as the prompt, it stands for standard input, as it does for a file elsewhere.
_STDIN = "-"
# Why a run was not sent, after one before it could not write its files.
_NOT_SENT = "an earlier run could not write to the output directory"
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    arguments = sys.argv[1:] if argv is None else list(argv)
    try:
        return _run(arguments)
    except OutputClosedError:
        _discard_standard_output()
        return EXIT_FAILED


def _discard_standard_output() -> None:
    """Point standard output at nothing, so that flushing it as the program exits cannot fail."""
    with suppress(OSError, ValueError):  # ValueError: it is no real file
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

    outcomes: list[RunOutcome] = []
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
                    on_saved=write_stdout if quiet else None,
                )
            )
            for number, (run, prepared_run) in enumerate(
                zip(plan.runs, ready, strict=True), start=1
            ):
                if progress:
                    if run.swept:
                        write_stdout(f"Sweep {number}/{len(plan.runs)}: {run.sweep}")
                    write_stdout(summary(run.request))
                # A run that fails is not the end of the command: the next may
                # fare better. Unless what failed was writing a file: the rest
                # write to the same place, and would be paid for all the same.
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
                    not_sent = plan.runs[number:]
                    outcomes.extend(
                        RunOutcome(later, GenerationResult(), _NOT_SENT, sent=False)
                        for later in not_sent
                    )
                    if not_sent:
                        print(
                            f"{format_count(len(not_sent), 'run')} after it not sent: {_NOT_SENT}.",
                            file=sys.stderr,
                        )
                    break
    except ImagegenError as e:
        # Nothing a later run could do better: a mistake in the command, or no credentials.
        if as_json:
            print_document(outcomes, str(e))
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_USAGE if isinstance(e, RequestError) else EXIT_FAILED
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        if as_json:
            print_document(outcomes, "Interrupted")
        return EXIT_INTERRUPTED

    if as_json:
        print_document(outcomes, None)
    failed = sum(outcome.error is not None and outcome.sent for outcome in outcomes)
    if failed:
        if len(outcomes) > 1:
            unsent = sum(not outcome.sent for outcome in outcomes)
            print(
                f"{failed} of {format_count(len(outcomes), 'run')} failed"
                f"{f', and {unsent} not sent' if unsent else ''}.",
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
