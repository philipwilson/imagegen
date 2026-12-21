"""What the command line prints: progress, the summary of a request, and the JSON document."""

import json
import logging
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .inputs import YouTubeVideo
from .request import ImageRequest
from .result import GenerationResult
from .settings import Run

__all__ = [
    "Console",
    "RunOutcome",
    "StandardOutputError",
    "document",
    "format_count",
    "library_log_sent_to",
    "print_document",
    "report_failure",
    "require_stdout",
    "summary",
    "write_stdout",
]


@dataclass(frozen=True)
class RunOutcome:
    """What a run came to, whether it finished, failed or was interrupted."""

    run: Run
    result: GenerationResult
    error: str | None = None  # why it stopped early or was not sent, if so
    given_up: bool = False  # never started, because of what happened to a run before it

    @property
    def sent(self) -> bool:
        """Whether the API was asked for anything: see GenerationResult.requests."""
        return self.result.requests > 0


class StandardOutputError(Exception):
    """Standard output cannot be written to, so there is no one left to run for.

    It ends the command from wherever a line was being printed, and is
    caught in one place, main(). It has a message unless whatever was
    reading simply went away, which calls for none.
    """


def require_stdout() -> None:
    """Raise StandardOutputError if there is no standard output at all.

    A program started with it closed has none, and print() then prints
    nothing without a word; asked before anything is sent, since everything
    this command says of what it saved goes there.
    """
    if sys.stdout is None:
        raise StandardOutputError("Cannot write to standard output: there is none")


def write_stdout(line: object) -> None:
    """Print a line to standard output at once.

    At once, so that into a pipe it keeps its place among the warnings, and
    whatever reads it has it as soon as it is true.
    """
    try:
        print(line, flush=True)
    except BrokenPipeError as e:
        raise StandardOutputError from e
    except (OSError, ValueError) as e:
        # A full disk behind a redirection, a stream that is closed, or a
        # name its encoding cannot spell (both a ValueError): what was asked
        # for cannot be delivered.
        raise StandardOutputError(f"Cannot write to standard output: {e}") from e


class Console(logging.Handler):
    """Print the library's log records: warnings to stderr, and progress, if wanted, to stdout."""

    def __init__(self, *, progress: bool) -> None:
        super().__init__()
        self._progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            print(f"Warning: {record.getMessage()}", file=sys.stderr)
        elif self._progress:
            write_stdout(record.getMessage())


@contextmanager
def library_log_sent_to(handler: logging.Handler) -> Iterator[None]:
    """Give the library's log records to handler, and to nothing else, while the block runs."""
    logger = logging.getLogger(__package__)
    level, propagate = logger.level, logger.propagate
    # Printed here and nowhere else: a handler further up would print it again.
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        # setLevel, not an assignment: it also forgets what the loggers
        # below this one worked out while the level was INFO.
        logger.setLevel(level)
        logger.propagate = propagate


def format_count(count: int, noun: str) -> str:
    """'1 image', '3 images'."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def summary(request: ImageRequest) -> str:
    """What the request asks for, one option per line."""
    if request.upscale:
        lines = [f"Request: upscale {format_count(len(request.inputs), 'image')}"]
    else:
        # On one line, however many the prompt has.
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
    # Each by name: with --like they come from a record, and are sent all the same.
    lines.extend(
        f"  Input: {item.url if isinstance(item, YouTubeVideo) else item.path}"
        for item in request.inputs
    )
    return "\n".join(lines)


def document(outcomes: Sequence[RunOutcome], stopped: str | None) -> dict[str, object]:
    """What --json prints: every file saved, what each run came to, and the first error if any.

    stopped is the error that ended the command, if one did; the runs' own
    errors came before it.
    """

    def paths(files: Iterable[Path]) -> list[str]:
        return [str(path) for path in files]

    def shown(path: Path | None) -> str | None:
        return None if path is None else str(path)

    # Not the reason a run was given up: that is what an earlier error led to.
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
    # In ASCII, so that it can be printed whatever the stream's encoding; the
    # names in it are the same once it is read.
    write_stdout(json.dumps(document(outcomes, stopped), indent=2, ensure_ascii=True))


def report_failure(outcome: RunOutcome, progress: bool) -> None:
    """Say on standard error that outcome's run failed, and what it had saved by then."""
    where = f" ({outcome.run.sweep})" if outcome.run.swept else ""
    print(f"Error generating image{where}: {outcome.error}", file=sys.stderr)
    files = outcome.result.files
    if progress and files:
        print(
            f"The run stopped early, after saving {format_count(len(files), 'file')}:",
            file=sys.stderr,
        )
        for saved_file in files:
            print(f"  {saved_file}", file=sys.stderr)
