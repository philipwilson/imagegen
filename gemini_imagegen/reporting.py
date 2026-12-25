"""What gemini-imagegen prints: progress, the paths of the files, or a JSON document."""

import json
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TextIO

from .inputs import location_of
from .jobs import Job, Observer, Report
from .result import GenerationResult, RequestOutcome
from .settings import Plan, Run

__all__ = [
    "JsonReporter",
    "ProgressReporter",
    "QuietReporter",
    "Reporter",
    "StandardOutputError",
    "discard",
    "require_stdout",
    "warnings_printed",
    "write_stderr",
]


class Reporter(Observer):
    """Reports a command. The methods are called in the order in which they are defined.

    This class prints what goes wrong, which every mode does, to standard error. Its
    subclasses print the rest to standard output.
    """

    def __init__(self) -> None:
        self.runs: Sequence[Run] = ()

    def failed(self, error: str, usage: str = "") -> None:
        """The command cannot be carried out. Nothing else is called after this."""
        write_stderr(f"{usage}Error: {error}")

    def planned(self, plan: Plan) -> None:
        """The command is about to be carried out."""
        self.runs = plan.runs
        for notice in plan.notices:
            write_stderr(notice)

    def finished(self, job: int, number: int, outcome: RequestOutcome) -> None:  # noqa: ARG002
        run = self.runs[job]
        if outcome.error is not None:
            where = f" ({run.sweep})" if run.swept else ""
            write_stderr(f"Error generating image{where}: {outcome.error}")

    def ended(self, report: Report) -> None:
        """The command was carried out, as far as report says."""
        if report.interrupted:
            write_stderr("\nInterrupted.")
            return
        outcomes = [outcome for result in report.results for outcome in result.outcomes]
        unsent = sum(outcome.attempts == 0 for outcome in outcomes)
        failed = sum(outcome.error is not None for outcome in outcomes) - unsent
        if failed and len(outcomes) > 1:
            write_stderr(
                f"{failed} of {_count(len(outcomes), 'request')} failed"
                f"{f', and {unsent} not sent' if unsent else ''}."
            )
        elif not failed and not any(result.files for result in report.results):
            write_stderr("No image was saved.")


class ProgressReporter(Reporter):
    """Prints each request before it is sent, and what came of it."""

    def __init__(self) -> None:
        super().__init__()
        self._described: int | None = None  # the job that was described last

    def planned(self, plan: Plan) -> None:
        super().planned(plan)
        if len(plan.runs) > 1:
            requests = sum(run.job.number for run in plan.runs)
            write_stdout(f"Sweep: {len(plan.runs)} runs, {_count(requests, 'request')}")

    def sending(self, job: int, number: int) -> None:
        run = self.runs[job]
        if job != self._described:
            self._described = job
            if run.swept:
                write_stdout(f"Sweep {job + 1}/{len(self.runs)}: {run.sweep}")
            write_stdout(_summary(run.job))
        write_stdout(f"Sending request{run.job.place(number)}...")

    def finished(self, job: int, number: int, outcome: RequestOutcome) -> None:
        for text in outcome.text:
            write_stdout(f"Model response: {text}")
        for image in outcome.images:
            write_stdout(f"Saved: {image.path}")
            if image.sidecar is not None:
                write_stdout(f"Recorded: {image.sidecar}")
            if image.preview is not None:
                write_stdout(f"Saved: {image.preview} (SVG preview)")
        super().finished(job, number, outcome)

    def ended(self, report: Report) -> None:
        super().ended(report)
        saved = sum(len(result.files) for result in report.results)
        if saved and not report.interrupted:
            write_stdout(f"\nSaved {_count(saved, 'file')}")


class QuietReporter(Reporter):
    """Prints the path of each file that is saved, except for sidecars."""

    def finished(self, job: int, number: int, outcome: RequestOutcome) -> None:
        for path in outcome.files:
            write_stdout(path)
        super().finished(job, number, outcome)


class JsonReporter(Reporter):
    """Prints one JSON document when the command ends, however it ends."""

    def failed(self, error: str, usage: str = "") -> None:
        _print_document([], [], error)
        super().failed(error, usage)

    def ended(self, report: Report) -> None:
        error = "Interrupted" if report.interrupted else None
        if report.failure is not None:
            error = str(report.failure)
        _print_document(self.runs, report.results, error)
        super().ended(report)


def _summary(job: Job) -> str:
    """Return a description of the job's request, with one option per line."""
    request = job.request
    if request.upscale:
        lines = [f"Request: upscale {_count(len(request.inputs), 'image')}"]
    else:
        # Show the prompt on one line, even if it has several.
        prompt = " ".join(request.prompt.split())
        lines = [
            f"Request: {_count(job.number, 'image')}",
            f"  Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}",
        ]
    lines.append(f"  Model: {request.model_id}")
    if request.effective_aspect_ratio is not None:
        lines.append(f"  Aspect ratio: {request.effective_aspect_ratio}")
    if request.temperature is not None:
        lines.append(f"  Temperature: {request.temperature}")
    if request.image_size is not None:
        lines.append(f"  Image size: {request.image_size}")
    if request.thinking_level is not None:
        lines.append(f"  Thinking level: {request.thinking_level}")
    if request.google_search:
        lines.append("  Google Search grounding: enabled")
    if request.transparent:
        lines.append("  Background: transparent")
    if request.svg:
        lines.append("  Output: layered SVG with raster preview")
    if request.mask is not None:
        lines.append(f"  Mask: {request.mask} (edits limited to its white area)")
    if request.output_format is not None:
        lines.append(f"  Format: {request.output_format.upper()}")
    # List the inputs, because with --like they are not on the command line.
    lines.extend(f"  Input: {location_of(item)}" for item in request.inputs)
    return "\n".join(lines)


def _count(count: int, noun: str) -> str:
    """Return the count and its noun: '1 image', '3 images'."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _print_document(
    runs: Sequence[Run], results: Sequence[GenerationResult], error: str | None
) -> None:
    document = {
        "files": [str(path) for result in results for path in result.files],
        "runs": [
            {
                "sweep": dict(run.swept),
                "files": [str(path) for path in result.files],
                "requests": [_as_json(outcome) for outcome in result.outcomes],
            }
            # There are no results if the command was interrupted while it was planned.
            for run, result in zip(runs, results, strict=False)
        ],
        "error": error,
    }
    # ASCII, so that it can be printed in any encoding.
    write_stdout(json.dumps(document, indent=2, ensure_ascii=True))


def _as_json(outcome: RequestOutcome) -> dict[str, object]:
    def shown(path: Path | None) -> str | None:
        return None if path is None else str(path)

    return {
        "attempts": outcome.attempts,
        "images": [
            {
                "path": str(image.path),
                "preview": shown(image.preview),
                "no_preview_reason": image.no_preview_reason,
                "sidecar": shown(image.sidecar),
                "position": image.position,
                "source": shown(image.source),
                "converted": image.converted,
            }
            for image in outcome.images
        ],
        "unsaved": [
            {"position": image.position, "reason": image.reason, "source": shown(image.source)}
            for image in outcome.unsaved
        ],
        "text": list(outcome.text),
        "no_image": None
        if outcome.no_image is None
        else {"kind": outcome.no_image.kind.value, "reason": outcome.no_image.reason},
        "error": outcome.error,
    }


class _WarningPrinter(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        write_stderr(f"Warning: {record.getMessage()}")


@contextmanager
def warnings_printed() -> Iterator[None]:
    """Print the library's warnings to standard error during the block."""
    logger = logging.getLogger(__package__)
    handler = _WarningPrinter(logging.WARNING)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)


class StandardOutputError(Exception):
    """Standard output cannot be written to. This ends the command.

    main() catches it. It has no message if the reader of a pipe went away, which
    is not worth reporting.
    """


def require_stdout() -> None:
    """Raise StandardOutputError if the program was started without a standard output.

    print() would then discard everything without an error.
    """
    if sys.stdout is None:
        raise StandardOutputError("Cannot write to standard output: there is none")


def write_stdout(line: object) -> None:
    """Print a line to standard output and flush it.

    This keeps it in order with the warnings, and shows it at once to a program
    that reads from a pipe.
    """
    try:
        print(line, flush=True)
    except BrokenPipeError as e:
        raise StandardOutputError from e
    except (OSError, ValueError) as e:
        # OSError: for example, a full disk. ValueError: the stream is closed, or its
        # encoding cannot represent the text.
        raise StandardOutputError(f"Cannot write to standard output: {e}") from e


def write_stderr(line: str) -> None:
    """Print a line to standard error, or nowhere if it cannot be written to.

    There is no place left to report that. It happens when the terminal has closed,
    which is no reason to lose the command's outcome.
    """
    if sys.stderr is None:  # print() would write to standard output
        return
    try:
        print(line, file=sys.stderr, flush=True)
    except (OSError, ValueError):  # ValueError: it is closed
        discard(sys.stderr)


def discard(stream: TextIO) -> None:
    """Redirect stream to os.devnull, so that flushing it at exit cannot fail."""
    # ValueError: it is closed or not a real file. AttributeError: it has no descriptor.
    with suppress(OSError, ValueError, AttributeError):
        nowhere = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(nowhere, stream.fileno())
        finally:
            os.close(nowhere)
