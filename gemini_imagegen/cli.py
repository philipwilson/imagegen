"""The gemini-imagegen command.

Exit status:
    0    every request was answered, and at least one file was saved
    1    a request failed, a run was not sent, or nothing was saved
    2    the command could not be run as written: a mistake on the command line
         or in the config file, an unusable input file, or an output directory
         that cannot be written to
    130  interrupted

Progress goes to standard output. With --quiet, only the path of each saved file
does, and with --json, a single JSON document. Warnings and errors always go to
standard error.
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

if TYPE_CHECKING:  # importing it loads the SDK, which --help does without
    from .execution import PreparedRun

__all__ = ["build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # the same as argparse
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
# The prompt argument that stands for standard input.
_STDIN = "-"
# Reasons why a run was not sent.
_CANNOT_WRITE = "an earlier run could not write to the output directory"
_INTERRUPTED_BEFORE = "the command was interrupted before it"
# The variable that makes python-dotenv ignore .env files, and the values that do so.
_DOTENV_DISABLED = ("PYTHON_DOTENV_DISABLED", ("1", "true", "t", "yes", "y"))


def _resolve_prompt(parser: argparse.ArgumentParser, given: Mapping[str, Any]) -> str | None:
    """Return the prompt from the command line, standard input or --prompt-file, if any.

    Raises UsageError if the source is empty or cannot be read. ImageRequest checks
    whether a prompt is needed.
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


def _api_key_from_file() -> str | None:
    """Return the API key in the .env file of the working directory or the nearest above.

    Returns None if the file holds no key, or if the environment already decides which
    credentials to use. Raises RequestError if the file or its key cannot be used.
    """
    # Imported here because it loads the SDK, which --help does without.
    from .client import (  # noqa: PLC0415
        API_KEY_VARIABLES,
        api_key_problem,
        environment_decides,
    )

    variable, on = _DOTENV_DISABLED
    if environment_decides() or os.environ.get(variable, "").strip().lower() in on:
        return None
    path = find_dotenv(usecwd=True)
    if not path:
        return None
    try:
        found = dotenv_values(path, encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise RequestError(f"Cannot read {path}: {e}") from e
    # Take only an API key. The file may come from someone else's checkout, so it must
    # not decide where requests are sent or which other credentials are used.
    for name in API_KEY_VARIABLES:
        key = (found.get(name) or "").strip()
        # A variable that the environment sets to nothing stays empty.
        if key and name not in os.environ:
            problem = api_key_problem(key)
            if problem is not None:
                raise RequestError(f"Cannot use {name} from {path}: {problem}")
            return key
    return None


def _not_sent(runs: Sequence[Run], reason: str) -> list[RunOutcome]:
    """Return the outcomes of runs that were never started, with the reason."""
    return [RunOutcome(run, GenerationResult(), reason, given_up=True) for run in runs]


def _print_path_in(output_dir: Path | str) -> Callable[[Path], None]:
    """Return the on_saved callback for --quiet, which prints each path.

    on_saved gets absolute paths. This prints them under output_dir as given, like
    the rest of the command's output.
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
    """Redirect standard output to os.devnull, so that flushing it at exit cannot fail."""
    # ValueError: it is closed or not a real file. AttributeError: it has no descriptor.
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
        # There are no parsed arguments, so look for --json itself.
        if "--json" in arguments:
            print_document([], str(e))
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:  # while reading the prompt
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

    # Imported here because it loads the SDK, which --help does without.
    from .execution import prepared  # noqa: PLC0415

    require_stdout()
    outcomes: list[RunOutcome] = []
    plan: Plan | None = None
    try:
        api_key = _api_key_from_file()
        plan = load_plan(given, options)
        for notice in plan.notices:
            print(notice, file=sys.stderr)
        if len(plan.runs) > 1 and progress:
            # Show how much will be requested before sending any of it.
            requests = sum(run.request.number for run in plan.runs)
            write_stdout(f"Sweep: {len(plan.runs)} runs, {format_count(requests, 'request')}")
        with ExitStack() as stack:
            stack.enter_context(library_log_sent_to(Console(progress=progress)))
            # This prepares every run before the first is sent.
            ready = stack.enter_context(
                prepared(
                    [(run.request, run.name) for run in plan.runs],
                    plan.output_dir,
                    sidecar=plan.sidecar,
                    api_key=api_key,
                    # With --quiet, a path that cannot be printed ends the run,
                    # because prepared() does not catch what on_saved raises.
                    on_saved=_print_path_in(plan.output_dir) if quiet else None,
                )
            )
            _send_each(plan.runs, ready, outcomes, progress=progress)
    except ImagegenError as e:
        # A mistake in the command, or missing credentials. No run was sent.
        if as_json:
            print_document(outcomes, str(e))
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_USAGE if isinstance(e, RequestError) else EXIT_FAILED
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        if plan is not None:
            # outcomes are in the order of the runs, so the rest were not sent.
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
    """Send the runs in order, and append the outcome of each to outcomes.

    outcomes belongs to the caller, so that it is available however this ends:

    - If a run fails after any retries, the next run is still sent.
    - If a file cannot be written, the remaining runs are recorded as not sent. They
      use the same directory, and would be charged for.
    - If the user interrupts, the current run's outcome is recorded and the
      interrupt is raised again. The remaining runs have no outcome.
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
        # Record it before reporting it, which an interrupt could cut short.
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
    """Return the exit status once the runs are sent, and print why if it is not 0.

    Runs that were given up are not counted as failed.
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
