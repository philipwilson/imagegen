"""What gemini-imagegen prints: progress, request summaries and the JSON document."""

import json
import logging
import os
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from .inputs import location_of
from .request import ImageRequest
from .result import GenerationResult
from .settings import Run

__all__ = [
    "Console",
    "RunOutcome",
    "StandardOutputError",
    "discard",
    "document",
    "format_count",
    "library_log_sent_to",
    "print_document",
    "report_failure",
    "require_stdout",
    "summary",
    "write_stderr",
    "write_stdout",
]


@dataclass(frozen=True)
class RunOutcome:
    """The outcome of a run that finished, failed, was interrupted or was not sent."""

    run: Run
    result: GenerationResult
    error: str | None = None  # why it stopped early or was not sent
    given_up: bool = False  # never started, because the command stopped first

    @property
    def sent(self) -> bool:
        """Whether the API was called at least once."""
        return self.result.requests > 0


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


class Console(logging.Handler):
    """Prints log records: warnings to stderr and, if wanted, progress to stdout."""

    def __init__(self, *, progress: bool) -> None:
        super().__init__()
        self._progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            write_stderr(f"Warning: {record.getMessage()}")
        elif self._progress:
            write_stdout(record.getMessage())


@contextmanager
def library_log_sent_to(handler: logging.Handler) -> Iterator[None]:
    """Send the library's log records to handler, and nowhere else, during the block."""
    logger = logging.getLogger(__package__)
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False  # or handlers of parent loggers would print them again
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        # Use setLevel(), because assigning logger.level would not clear the levels that
        # child loggers have cached.
        logger.setLevel(level)
        logger.propagate = propagate


def format_count(count: int, noun: str) -> str:
    """Return the count and its noun: '1 image', '3 images'."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def summary(request: ImageRequest) -> str:
    """Return a description of the request, with one option per line."""
    if request.upscale:
        lines = [f"Request: upscale {format_count(len(request.inputs), 'image')}"]
    else:
        # Show the prompt on one line, even if it has several.
        prompt = " ".join(request.prompt.split())
        lines = [
            f"Request: {format_count(request.number, 'image')}",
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


def document(outcomes: Sequence[RunOutcome], stopped: str | None) -> dict[str, object]:
    """Return the document that --json prints.

    stopped is the error that ended the command, if any. The document's own error
    is that of the first failed run, or else stopped.
    """

    def paths(files: Iterable[Path]) -> list[str]:
        return [str(path) for path in files]

    def shown(path: Path | None) -> str | None:
        return None if path is None else str(path)

    # Leave out runs that were given up, because something else stopped the command.
    errors = [
        outcome.error for outcome in outcomes if outcome.error is not None and not outcome.given_up
    ]
    return {
        "files": paths(path for outcome in outcomes for path in outcome.result.files),
        "runs": [
            {
                "sweep": dict(outcome.run.swept),
                "sent": outcome.sent,
                "requests": outcome.result.requests,
                "files": paths(outcome.result.files),
                "sidecars": paths(outcome.result.sidecars),
                "responses": [
                    {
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
                            for image in response.images
                        ],
                        "unsaved": [
                            {
                                "position": image.position,
                                "reason": image.reason,
                                "source": shown(image.source),
                            }
                            for image in response.unsaved
                        ],
                        "text": list(response.text),
                        "no_image_reason": response.no_image_reason,
                        "no_image_kind": (
                            None if response.no_image_kind is None else response.no_image_kind.value
                        ),
                    }
                    for response in outcome.result.responses
                ],
                "error": outcome.error,
            }
            for outcome in outcomes
        ],
        "error": next(iter(errors), stopped),
    }


def print_document(outcomes: Sequence[RunOutcome], stopped: str | None) -> None:
    # ASCII, so that it can be printed in any encoding.
    write_stdout(json.dumps(document(outcomes, stopped), indent=2, ensure_ascii=True))


def report_failure(outcome: RunOutcome, progress: bool) -> None:
    """Print to standard error that a run failed, and which files it saved."""
    where = f" ({outcome.run.sweep})" if outcome.run.swept else ""
    write_stderr(f"Error generating image{where}: {outcome.error}")
    files = outcome.result.files
    if progress and files:
        write_stderr(f"The run stopped early, after saving {format_count(len(files), 'file')}:")
        for saved_file in files:
            write_stderr(f"  {saved_file}")
