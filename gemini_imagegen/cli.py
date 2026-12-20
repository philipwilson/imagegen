"""Command-line interface for Gemini image generation.

Exit status: 0 if every request was answered and at least one file was saved,
1 if a request failed or nothing was saved, 2 for a command that could not be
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
import json
import logging
import os
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, NoReturn

from dotenv import dotenv_values, find_dotenv
from google import genai

from . import __version__
from .client import API_KEY_VARIABLES, create_client
from .core import DEFAULT_OUTPUT_DIR, generate
from .errors import GenerationError, GenerationInterrupted, ImagegenError, RequestError
from .formats import OUTPUT_FORMATS, carries_metadata, stores_alpha
from .inputs import YouTubeVideo
from .models import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    IMAGE_SIZES,
    MODEL_SPECS,
    PANORAMIC_ASPECT_RATIOS,
    TEMPERATURE_RANGE,
    THINKING_LEVELS,
    ModelSpec,
    models_supporting,
)
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    UPSCALE_IMAGE_SIZES,
    ImageRequest,
)
from .result import GenerationResult
from .settings import SWEPT, UNSETTABLE, Option, Plan, Run, listed, names_of, planned

__all__ = ["build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # what argparse itself exits with
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
# Given as the prompt, it stands for standard input, as it does for a file elsewhere.
_STDIN = "-"
# What a .env file can set: an API key, and nothing else. It is found in
# whatever directory the command runs in, which may be someone else's
# checkout, so it is not trusted to say where requests are sent or which
# credential file Application Default Credentials load: those come from the
# environment itself.
_ENV_FILE_VARIABLES = API_KEY_VARIABLES
# Set to one of these, python-dotenv's own switch keeps the file from being read.
_DOTENV_DISABLED = ("PYTHON_DOTENV_DISABLED", ("1", "true", "t", "yes", "y"))


@dataclass(frozen=True)
class _RunOutcome:
    """What a run came to, whether it finished, failed or was interrupted."""

    run: Run
    result: GenerationResult
    error: str | None = None  # why it stopped early, if it did


class _UsageError(Exception):
    """The command line cannot be parsed, or names a prompt that cannot be read."""


class _OutputClosedError(BaseException):
    """Whatever was reading standard output has gone; there is no one left to run for."""


class _Parser(argparse.ArgumentParser):
    """A parser that raises _UsageError where argparse would print and exit."""

    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def _say(line: object) -> None:
    """Print a line to standard output at once.

    At once, so that into a pipe it keeps its place among the warnings, and
    whatever reads it has it as soon as it is true.
    """
    try:
        print(line, flush=True)
    except BrokenPipeError as e:
        raise _OutputClosedError from e


class _Console(logging.Handler):
    """Print the library's log records: warnings to stderr, and progress, if wanted, to stdout."""

    def __init__(self, *, progress: bool) -> None:
        super().__init__()
        self._progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            print(f"Warning: {record.getMessage()}", file=sys.stderr)
        elif self._progress:
            _say(record.getMessage())


@contextmanager
def _library_log_sent_to(handler: logging.Handler) -> Iterator[None]:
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


def _model_help() -> str:
    models = ", ".join(f"{alias} ({spec.name})" for alias, spec in MODEL_SPECS.items())
    return f"Model: {models}. Default: {DEFAULT_MODEL}"


def _models(predicate: Callable[[ModelSpec], bool]) -> str:
    """The aliases of the models satisfying predicate, for a help string."""
    return ", ".join(models_supporting(predicate))


def _one_of(choices: Iterable[str]) -> str:
    """How an option's values are shown in the usage line: {a,b,c}.

    They are not given to argparse as choices: whether a value is one of
    them is for ImageRequest to say, like every other rule about a request.
    """
    return f"{{{','.join(choices)}}}"


def _size_limits_help() -> str:
    """Which models take each image size that not every model takes."""
    notes = []
    for size in IMAGE_SIZES:
        supporting = [alias for alias, spec in MODEL_SPECS.items() if size in spec.image_sizes]
        if len(supporting) < len(MODEL_SPECS):
            notes.append(f"{size} is supported by: {', '.join(supporting)}.")
    return " ".join(notes)


def _format_help() -> str:
    opaque = ", ".join(name for name in OUTPUT_FORMATS if not stores_alpha(name))
    recording = ", ".join(name for name in OUTPUT_FORMATS if carries_metadata(name))
    return (
        "Save each image in this format, converting it unless it came in that format. "
        "Default: save it as the model returned it (a JPEG, or a PNG with --transparent). "
        "An image saved as it came keeps Google's Content Credentials; a converted one "
        f"has none. Not combinable with --transparent: {opaque}. Always converted, to "
        f"record the prompt and options in the file: {recording}"
    )


def _counted(count: int, noun: str) -> str:
    """'1 image', '3 images'."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _model_list() -> str:
    """Every model and what it can do, as --list-models prints it, straight from MODEL_SPECS."""
    capabilities = [field.name for field in fields(ModelSpec) if field.name.startswith("supports_")]
    entries = []
    for alias, spec in MODEL_SPECS.items():
        default = " (default)" if alias == DEFAULT_MODEL else ""
        sizes = [*spec.image_sizes, *(["WIDTHxHEIGHT"] if spec.supports_custom_dimensions else [])]
        supported = [
            name.removeprefix("supports_").replace("_", " ")
            for name in capabilities
            if getattr(spec, name)
        ]
        entries.append(
            f"{alias}{default}: {spec.name}, {spec.model_id}\n"
            f"  Image sizes: {', '.join(sizes)}\n"
            f"  Thinking levels: {', '.join(spec.thinking_levels)}\n"
            f"  Aspect ratios: {', '.join(spec.aspect_ratios)}\n"
            f"  Also supports: {', '.join(supported) or 'nothing more'}"
        )
    return "\n\n".join(entries)


class _ListModels(argparse.Action):
    """Print the models and exit, as --version does the version."""

    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str | None = None,
    ) -> None:
        super().__init__(option_strings, dest, nargs=0, default=default, help=help)

    def __call__(self, parser: argparse.ArgumentParser, *_args: object) -> NoReturn:
        print(_model_list())
        parser.exit()


def _summary(request: ImageRequest) -> str:
    """What the request asks for, one option per line."""
    if request.upscale:
        lines = [f"Request: upscale {_counted(len(request.inputs), 'image')}"]
    else:
        # On one line, however many the prompt has.
        prompt = " ".join(request.prompt.split())
        lines = [
            f"Request: {_counted(request.number, 'image')}",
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


def build_parser() -> argparse.ArgumentParser:
    """The command line's parser, with its help derived from MODEL_SPECS."""
    return _parser()[0]


def _options(actions: Iterable[argparse.Action]) -> tuple[Option, ...]:
    """The parser's actions as settings.py knows options."""
    return tuple(
        Option(
            action.dest,
            # A flag's --no- form is not a name of its own.
            tuple(
                name.removeprefix("--")
                for name in action.option_strings
                if name.startswith("--") and not name.startswith("--no-")
            ),
            action.type if callable(action.type) else None,
        )
        for action in actions
    )


def _parser() -> tuple[argparse.ArgumentParser, tuple[Option, ...]]:
    """The parser, and its options that have a value to set: see settings.py."""
    parser = _Parser(
        prog="gemini-imagegen",
        description="Generate images using Gemini (Nano Banana) image models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # An option that is not given is left out of the result, so that what
        # was given can be told from a default.
        argument_default=argparse.SUPPRESS,
        epilog="""
Examples:
  %(prog)s "A serene Japanese garden at sunset"
  %(prog)s --model pro "A cyberpunk cityscape"
  %(prog)s --aspect 16:9 "Mountain landscape"
  %(prog)s -f prompt.txt --model pro
  %(prog)s -o posters --name eclipse "Poster of a solar eclipse"
  %(prog)s -i photo.jpg "Convert to watercolor painting"
  %(prog)s -n 4 "Generate four variations"
  %(prog)s -t 1.5 "More creative output"
  %(prog)s --format webp "A crystal ball"
  %(prog)s --model nb21 --image-size 4K "Ultra high-res poster"
  %(prog)s --model nb21 --aspect 8:1 --image-size 2K "Panoramic skyline banner"
  %(prog)s --thinking high "Detailed infographic explaining solar eclipses"
  %(prog)s --search "5-day weather forecast poster for Tokyo"
  %(prog)s --model nb3 --image-size 8K "Print-resolution botanical poster"
  %(prog)s --transparent "Die-cut sticker of a smiling red apple"
  %(prog)s --svg "Flat coffee shop logo with the text HELLO BREW"
  %(prog)s --format png "Photo of a lighthouse at dusk"
  %(prog)s --image-size 1280x720 "Video thumbnail of a rocket launch"
  %(prog)s -i photo.jpg --mask sky.png "Add a hot air balloon"
  %(prog)s --upscale -i photo.jpg --image-size 4K
  %(prog)s -i talk.mp4 "Poster summarising this video"
  %(prog)s -i report.pdf "Infographic of the key figures"
  %(prog)s --sidecar "A fox in fresh snow"
  %(prog)s --like output/gemini_20261219_123456_1.jpg --temperature 1.5
  %(prog)s --like output/gemini_20261219_123456_1.jpg --unset temperature
  %(prog)s --sweep model=pro,nb3 --sweep temperature=0.5,1.5 "A paper boat"
  %(prog)s --quiet "A tin robot"
  %(prog)s --json "A tin robot"
        """,
    )
    add = parser.add_argument
    add("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    add("--list-models", action=_ListModels, help="Show what each model can do, and exit")
    options = _options([*_request_arguments(parser), *_file_arguments(parser)])
    _repeating_arguments(parser, options)
    _printing_arguments(parser)
    return parser, options


def _request_arguments(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """Add what says what to ask for; returns the options among it that have a value to set."""
    add = parser.add_argument_group("the request").add_argument
    add(
        "prompt",
        nargs="?",
        help="Text description of the image to generate; - reads it from standard input",
    )
    add(
        "--prompt-file",
        "--file",
        "-f",
        type=Path,
        metavar="FILE",
        help="Read the prompt from a UTF-8 text file",
    )
    return [
        add(
            "--input",
            "--image",
            "-i",
            action="append",
            dest="inputs",
            metavar="INPUT",
            help=(
                "Input(s), repeatable: reference image(s) for editing, PDF "
                "files, and video files or YouTube URLs. Video is supported by: "
                f"{_models(lambda s: s.supports_video)}"
            ),
        ),
        add("--model", "-m", metavar=_one_of(MODEL_SPECS), help=_model_help()),
        add(
            "--aspect",
            "--aspect-ratio",
            "-a",
            dest="aspect_ratio",
            metavar=_one_of(ASPECT_RATIOS),
            help=(
                f"Aspect ratio. Default: {DEFAULT_ASPECT_RATIO}. Not combinable with a custom "
                "WIDTHxHEIGHT --image-size. Panoramic ratios "
                f"({', '.join(PANORAMIC_ASPECT_RATIOS)}) are supported by: "
                f"{_models(lambda s: s.supports_panoramic)}"
            ),
        ),
        add(
            "--image-size",
            metavar=_one_of((*IMAGE_SIZES, "WIDTHxHEIGHT")),
            help=(
                f"Output image size. {_size_limits_help()} "
                "Custom WIDTHxHEIGHT pixel dimensions "
                f"({CUSTOM_DIMENSION_MIN}-{CUSTOM_DIMENSION_MAX} per side, not combinable "
                "with --aspect) are supported by: "
                f"{_models(lambda s: s.supports_custom_dimensions)}"
            ),
        ),
        add(
            "--thinking",
            "--thinking-level",
            dest="thinking_level",
            metavar=_one_of(THINKING_LEVELS),
            help=(
                "Reasoning depth. "
                + "; ".join(
                    f"{alias}: {'/'.join(spec.thinking_levels)}"
                    for alias, spec in MODEL_SPECS.items()
                )
            ),
        ),
        add(
            "--temperature",
            "-t",
            type=float,
            help=f"Generation temperature, {TEMPERATURE_RANGE[0]}-{TEMPERATURE_RANGE[1]}",
        ),
        add("--number", "-n", type=int, help="Number of images to generate. Default: 1"),
        add(
            "--search",
            "--google-search",
            dest="google_search",
            action="store_true",
            help=(
                "Enable Google Search grounding for real-world/current facts. Supported by: "
                f"{_models(lambda s: s.supports_search)}"
            ),
        ),
        add(
            "--transparent",
            action="store_true",
            help=(
                "Generate on a transparent background (RGBA). Supported by: "
                f"{_models(lambda s: s.supports_transparent)}"
            ),
        ),
        add(
            "--svg",
            action="store_true",
            help=(
                "Generate a layered SVG with editable text, saved as .svg plus a raster "
                "preview. Not combinable with --search or --image-size 8K. "
                f"Supported by: {_models(lambda s: s.supports_svg)}"
            ),
        ),
        add(
            "--mask",
            type=Path,
            help=(
                "Binary PNG mask for the first --input: only its white area is edited. "
                "Must match that image in pixel dimensions; the image must be opaque. "
                f"Not combinable with --svg. Supported by: {_models(lambda s: s.supports_mask)}"
            ),
        ),
        add(
            "--upscale",
            action="store_true",
            help=(
                "Enlarge the --input image(s) to --image-size "
                f"({'/'.join(UPSCALE_IMAGE_SIZES)}) without changing their content; takes no "
                "prompt. Not combinable with --aspect, --search, --svg, --transparent, --mask "
                f"or -n. Supported by: {_models(lambda s: s.supports_upscale)}"
            ),
        ),
    ]


def _file_arguments(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """Add what says where the images go; returns the options among it that have a value to set."""
    add = parser.add_argument_group("the files").add_argument
    add(
        "--name",
        help=(
            "What to call the files: NAME_1, NAME_2 and so on, each with its format's "
            "extension. Default: gemini_<date>_<time>. No file is overwritten: a name "
            "that is taken gains a suffix (NAME-2_1)"
        ),
    )
    return [
        add("--format", dest="output_format", metavar=_one_of(OUTPUT_FORMATS), help=_format_help()),
        add(
            "--output-dir",
            "--output",
            "-o",
            type=Path,
            metavar="DIR",
            help=(
                f"Directory to save the files in, created if need be. Default: {DEFAULT_OUTPUT_DIR}"
            ),
        ),
        add(
            "--sidecar",
            action=argparse.BooleanOptionalAction,
            help=(
                "Record the prompt, the options and the names of the inputs in a .json file "
                "beside each image, which --like and gemini-imageinfo read. It is how an image "
                "saved as the model returned it keeps a record of what made it"
            ),
        ),
    ]


def _repeating_arguments(parser: argparse.ArgumentParser, options: Sequence[Option]) -> None:
    """Add what asks again for an earlier request, or several times for this one.

    options are the ones that --unset and --sweep can name.
    """
    add = parser.add_argument_group("asking again, and asking several times").add_argument
    add(
        "--like",
        type=Path,
        metavar="IMAGE",
        help=(
            "Ask again for what made IMAGE: its prompt and options are read from its "
            "sidecar, or from the image if it is a PNG saved with --format png, which "
            "records no inputs. Anything given on the command line replaces what is "
            "recorded, and --unset leaves something out"
        ),
    )
    add(
        "--unset",
        action="append",
        metavar="OPTION",
        help=(
            "Leave OPTION as it is by default, whatever the config file and the --like "
            "record say of it; repeatable. OPTION is one of: "
            f"{listed(names_of(options, UNSETTABLE))}"
        ),
    )
    add(
        "--sweep",
        action="append",
        metavar="OPTION=VALUE,VALUE",
        help=(
            "Run once for each of the values of an option, the files of each run named "
            "for its value; repeatable, for every combination. Every request is checked "
            "before any is sent, and a run that fails does not stop the ones after it. "
            f"OPTION is one of: {listed(names_of(options, SWEPT))}"
        ),
    )


def _printing_arguments(parser: argparse.ArgumentParser) -> None:
    """Add what says how the command reports, for a program that reads it."""
    group = parser.add_argument_group("what is printed")
    printed = group.add_mutually_exclusive_group()
    printed.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Print only the path of each file, as it is saved, one to a line",
    )
    printed.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help=(
            "Print one JSON document when the command ends, and nothing else: the files "
            "saved, and for each run its files, its sidecars, each response's files and "
            "text and why it held no image, and its error if it failed"
        ),
    )


def _resolve_prompt(parser: argparse.ArgumentParser, given: Mapping[str, Any]) -> str | None:
    """The prompt from the command line, standard input or --prompt-file; None if none was given.

    Raises _UsageError if the place named cannot supply one. Whether the run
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
        # One the environment sets is not looked at: it would not be used.
        if name in _ENV_FILE_VARIABLES and value and name not in os.environ:
            if "\0" in value:  # which the environment cannot hold; the key itself is not shown
                raise RequestError(f"Cannot use {name} from {path}: it has a null character in it")
            os.environ[name] = value


def _document(outcomes: Sequence[_RunOutcome], stopped: str | None) -> dict[str, object]:
    """What --json prints: every file saved, what each run came to, and the first error if any.

    stopped is the error that ended the command, if one did; the runs' own
    errors came before it.
    """

    def paths(files: Iterable[Path]) -> list[str]:
        return [str(path) for path in files]

    def shown(path: Path | None) -> str | None:
        return None if path is None else str(path)

    errors = [outcome.error for outcome in outcomes if outcome.error is not None]
    return {
        "files": paths(path for outcome in outcomes for path in outcome.result.files),
        "runs": [
            {
                "sweep": dict(outcome.run.swept),
                "files": paths(outcome.result.files),
                "sidecars": paths(outcome.result.sidecars),
                "responses": [
                    {
                        "images": [
                            {
                                "path": str(image.path),
                                "preview": shown(image.preview),
                                "sidecar": shown(image.sidecar),
                            }
                            for image in response.images
                        ],
                        "text": list(response.text),
                        "no_image_reason": response.no_image_reason,
                    }
                    for response in outcome.result.responses
                ],
                "error": outcome.error,
            }
            for outcome in outcomes
        ],
        "error": next(iter(errors), stopped),
    }


def _print_document(outcomes: Sequence[_RunOutcome], stopped: str | None) -> None:
    _say(json.dumps(_document(outcomes, stopped), indent=2, ensure_ascii=False))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    arguments = sys.argv[1:] if argv is None else list(argv)
    try:
        return _run(arguments)
    except _OutputClosedError:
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
    parser, options = _parser()
    try:
        given = vars(parser.parse_args(arguments))
        prompt = _resolve_prompt(parser, given)
    except _UsageError as e:
        # Not parsed, so --json is looked for as it is written in full.
        if "--json" in arguments:
            _print_document([], str(e))
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:  # while the prompt was being read
        print("\nInterrupted.", file=sys.stderr)
        if "--json" in arguments:
            _print_document([], "Interrupted")
        return EXIT_INTERRUPTED
    given = {key: value for key, value in given.items() if key not in ("prompt", "prompt_file")}
    if prompt is not None:
        given["prompt"] = prompt
    as_json: bool = given.get("as_json", False)
    quiet: bool = given.get("quiet", False)
    progress = not (as_json or quiet)

    outcomes: list[_RunOutcome] = []
    try:
        _load_api_key_file()
        plan = planned(given, options)
        for notice in plan.notices:
            print(notice, file=sys.stderr)
        is_sweep = len(plan.runs) > 1
        if is_sweep and progress:
            # How much is about to be asked for, before any of it is.
            requests = sum(run.request.number for run in plan.runs)
            _say(f"Sweep: {len(plan.runs)} runs, {_counted(requests, 'request')}")
        with ExitStack() as stack:
            stack.enter_context(_library_log_sent_to(_Console(progress=progress)))
            # The runs of a sweep share a client; one run leaves generate() to make its own.
            client = stack.enter_context(closing(create_client())) if is_sweep else None
            for number, run in enumerate(plan.runs, start=1):
                if progress:
                    if run.swept:
                        _say(f"Sweep {number}/{len(plan.runs)}: {run.sweep}")
                    _say(_summary(run.request))
                try:
                    outcome = _execute(run, plan, client, _say if quiet else None)
                except GenerationInterrupted as e:
                    outcomes.append(_RunOutcome(run, e.result, "Interrupted"))
                    raise
                # Kept before it is reported: a stop during the report does not lose it.
                outcomes.append(outcome)
                if outcome.error is not None:
                    _report_failure(outcome, progress)
    except ImagegenError as e:
        # Nothing a later run could do better: a mistake in the command, or no credentials.
        if as_json:
            _print_document(outcomes, str(e))
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_USAGE if isinstance(e, RequestError) else EXIT_FAILED
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        if as_json:
            _print_document(outcomes, "Interrupted")
        return EXIT_INTERRUPTED

    if as_json:
        _print_document(outcomes, None)
    failed = sum(outcome.error is not None for outcome in outcomes)
    if failed:
        if len(outcomes) > 1:
            print(f"{failed} of {_counted(len(outcomes), 'run')} failed.", file=sys.stderr)
        return EXIT_FAILED
    saved = sum(len(outcome.result.files) for outcome in outcomes)
    if not saved:
        print("No image was saved.", file=sys.stderr)
        return EXIT_FAILED
    if progress:
        _say(f"\nSaved {_counted(saved, 'file')}")
    return 0


def _execute(
    run: Run,
    plan: Plan,
    client: genai.Client | None,
    on_saved: Callable[[Path], None] | None,
) -> _RunOutcome:
    """Send run's request; returns what it came to, a failure included.

    A run that fails is not the end of the command: the next one may fare
    better. What generate() raises before anything is sent is raised here
    too, and so is an interrupt.
    """
    try:
        result = generate(
            run.request,
            plan.output_dir,
            name=run.name,
            sidecar=plan.sidecar,
            client=client,
            on_saved=on_saved,
        )
    except GenerationError as e:
        return _RunOutcome(run, e.result, str(e))
    return _RunOutcome(run, result)


def _report_failure(outcome: _RunOutcome, progress: bool) -> None:
    """Say on standard error that outcome's run failed, and what it had saved by then."""
    where = f" ({outcome.run.sweep})" if outcome.run.swept else ""
    print(f"Error generating image{where}: {outcome.error}", file=sys.stderr)
    files = outcome.result.files
    if progress and files:
        print(
            f"The run stopped early, after saving {_counted(len(files), 'file')}:", file=sys.stderr
        )
        for saved_file in files:
            print(f"  {saved_file}", file=sys.stderr)
