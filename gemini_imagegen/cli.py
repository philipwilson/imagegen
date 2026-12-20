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
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, NoReturn

from dotenv import find_dotenv, load_dotenv

from . import __version__
from .core import DEFAULT_OUTPUT_DIR, generate
from .errors import GenerationError, ImagegenError, RequestError
from .formats import OUTPUT_FORMATS, carries_metadata, stores_alpha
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
from .output import SAVED_FILE
from .records import sidecar_of
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    UPSCALE_IMAGE_SIZES,
    ImageRequest,
)
from .result import ResponseOutcome
from .settings import SWEPT, UNSETTABLE, Run, listed, long_names, planned

__all__ = ["build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # what argparse itself exits with
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
# Given as the prompt, it stands for standard input, as it does for a file elsewhere.
_STDIN = "-"


@dataclass(frozen=True)
class _Done:
    """What a run came to, whether it ended, failed or was interrupted."""

    run: Run
    sidecar: bool  # whether each image has one
    files: tuple[Path, ...]
    responses: tuple[ResponseOutcome, ...]
    error: str | None = None  # why it stopped early, if it did
    interrupted: bool = False  # the user stopped it, and the command with it


class _Console(logging.Handler):
    """Print the library's log records, and remember the files they say were saved.

    Warnings go to stderr. To stdout goes the progress, if that is wanted,
    or else, if paths are, the path of each file as it is saved.
    """

    def __init__(self, *, progress: bool, paths: bool) -> None:
        super().__init__()
        self._progress = progress
        self._paths = paths
        self.saved: list[Path] = []

    def emit(self, record: logging.LogRecord) -> None:
        saved = getattr(record, SAVED_FILE, None)
        if saved is not None:
            self.saved.append(saved)
        if record.levelno >= logging.WARNING:
            print(f"Warning: {record.getMessage()}", file=sys.stderr)
        elif self._progress:
            # Flushed, so that into a pipe it still comes before a later warning.
            print(record.getMessage(), flush=True)
        elif self._paths and saved is not None:
            # Flushed, so that whatever reads the paths has each as soon as its file is there.
            print(saved, flush=True)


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
        takers = [alias for alias, spec in MODEL_SPECS.items() if size in spec.image_sizes]
        if len(takers) < len(MODEL_SPECS):
            notes.append(f"{size} is supported by: {', '.join(takers)}.")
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
    if request.inputs:
        lines.append(f"  Inputs: {len(request.inputs)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The command line's parser, with its help derived from MODEL_SPECS."""
    return _parser()[0]


def _parser() -> tuple[argparse.ArgumentParser, list[argparse.Action]]:
    """The parser, and its options that have a value to set: see settings.py."""
    settable: list[argparse.Action] = []
    parser = argparse.ArgumentParser(
        prog="gemini-imagegen",
        description="Generate images using Gemini (Nano Banana) image models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # An option that is not given is left out of the result, so that what
        # was given can be told from a default: see _settings().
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
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--list-models", action=_ListModels, help="Show what each model can do, and exit"
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Text description of the image to generate; - reads it from standard input",
    )
    parser.add_argument(
        "--prompt-file",
        "--file",
        "-f",
        type=Path,
        metavar="FILE",
        help="Read the prompt from a UTF-8 text file",
    )
    settable.append(
        parser.add_argument(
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
        )
    )
    settable.append(
        parser.add_argument("--model", "-m", metavar=_one_of(MODEL_SPECS), help=_model_help())
    )
    settable.append(
        parser.add_argument(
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
        )
    )
    settable.append(
        parser.add_argument(
            "--number", "-n", type=int, help="Number of images to generate. Default: 1"
        )
    )
    settable.append(
        parser.add_argument(
            "--temperature",
            "-t",
            type=float,
            help=f"Generation temperature, {TEMPERATURE_RANGE[0]}-{TEMPERATURE_RANGE[1]}",
        )
    )
    settable.append(
        parser.add_argument(
            "--format", dest="output_format", metavar=_one_of(OUTPUT_FORMATS), help=_format_help()
        )
    )
    settable.append(
        parser.add_argument(
            "--output-dir",
            "--output",
            "-o",
            type=Path,
            metavar="DIR",
            help=(
                f"Directory to save the files in, created if need be. Default: {DEFAULT_OUTPUT_DIR}"
            ),
        )
    )
    parser.add_argument(
        "--name",
        help=(
            "What to call the files: NAME_1, NAME_2 and so on, each with its format's "
            "extension. Default: gemini_<date>_<time>. No file is overwritten: a name "
            "that is taken gains a suffix (NAME-2_1)"
        ),
    )
    settable.append(
        parser.add_argument(
            "--image-size",
            metavar=_one_of((*IMAGE_SIZES, "WIDTHxHEIGHT")),
            help=(
                f"Output image size. {_size_limits_help()} "
                "Custom WIDTHxHEIGHT pixel dimensions "
                f"({CUSTOM_DIMENSION_MIN}-{CUSTOM_DIMENSION_MAX} per side, not combinable "
                "with --aspect) are supported by: "
                f"{_models(lambda s: s.supports_custom_dimensions)}"
            ),
        )
    )
    settable.append(
        parser.add_argument(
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
        )
    )
    settable.append(
        parser.add_argument(
            "--search",
            "--google-search",
            dest="google_search",
            action="store_true",
            help=(
                "Enable Google Search grounding for real-world/current facts. Supported by: "
                f"{_models(lambda s: s.supports_search)}"
            ),
        )
    )
    settable.append(
        parser.add_argument(
            "--transparent",
            action="store_true",
            help=(
                "Generate on a transparent background (RGBA). Supported by: "
                f"{_models(lambda s: s.supports_transparent)}"
            ),
        )
    )
    settable.append(
        parser.add_argument(
            "--svg",
            action="store_true",
            help=(
                "Generate a layered SVG with editable text, saved as .svg plus a raster "
                "preview. Not combinable with --search or --image-size 8K. "
                f"Supported by: {_models(lambda s: s.supports_svg)}"
            ),
        )
    )
    settable.append(
        parser.add_argument(
            "--mask",
            type=Path,
            help=(
                "Binary PNG mask for the first --input: only its white area is edited. "
                "Must match that image in pixel dimensions; the image must be opaque. "
                f"Not combinable with --svg. Supported by: {_models(lambda s: s.supports_mask)}"
            ),
        )
    )
    settable.append(
        parser.add_argument(
            "--upscale",
            action="store_true",
            help=(
                "Enlarge the --input image(s) to --image-size "
                f"({'/'.join(UPSCALE_IMAGE_SIZES)}) without changing their content; takes no "
                "prompt. Not combinable with --aspect, --search, --svg, --transparent, --mask "
                f"or -n. Supported by: {_models(lambda s: s.supports_upscale)}"
            ),
        )
    )
    settable.append(
        parser.add_argument(
            "--sidecar",
            action=argparse.BooleanOptionalAction,
            help=(
                "Record the prompt, the options and the names of the inputs in a .json file "
                "beside each image, which --like and gemini-imageinfo read. It is how an image "
                "saved as the model returned it keeps a record of what made it"
            ),
        )
    )
    parser.add_argument(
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
    parser.add_argument(
        "--unset",
        action="append",
        metavar="OPTION",
        help=(
            "Leave OPTION as it is by default, whatever the config file and the --like "
            "record say of it; repeatable. OPTION is one of: "
            f"{listed(long_names(settable, UNSETTABLE))}"
        ),
    )
    parser.add_argument(
        "--sweep",
        action="append",
        metavar="OPTION=VALUE,VALUE",
        help=(
            "Run once for each of the values of an option, the files of each run named "
            "for its value; repeatable, for every combination. Every request is checked "
            "before any is sent, and a run that fails does not stop the ones after it. "
            f"OPTION is one of: {listed(long_names(settable, SWEPT))}"
        ),
    )
    printed = parser.add_mutually_exclusive_group()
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
    return parser, settable


def _resolve_prompt(parser: argparse.ArgumentParser, given: Mapping[str, Any]) -> str:
    """The prompt from the command line, standard input or --prompt-file, or none.

    Exits if the place named cannot supply one. Whether the run needs a
    prompt is for ImageRequest to say.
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
    return prompt or ""


def _document(done: Sequence[_Done], error: str | None) -> dict[str, object]:
    """What --json prints: every file saved, what each run came to, and the first error if any."""

    def paths(files: Iterable[Path]) -> list[str]:
        return [str(path) for path in files]

    def sidecars(files: Iterable[Path]) -> list[str]:
        # An SVG and its preview share one.
        return paths(dict.fromkeys(sidecar_of(path) for path in files))

    return {
        "files": paths(path for run in done for path in run.files),
        "runs": [
            {
                "sweep": dict(run.run.swept),
                "files": paths(run.files),
                "sidecars": sidecars(run.files) if run.sidecar else [],
                "responses": [
                    {
                        "files": paths(response.files),
                        "text": list(response.text),
                        "no_image_reason": response.no_image_reason,
                    }
                    for response in run.responses
                ],
                "error": run.error,
            }
            for run in done
        ],
        "error": error or next((run.error for run in done if run.error is not None), None),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser, settable = _parser()
    given = vars(parser.parse_args(argv))
    prompt = _resolve_prompt(parser, given)
    given = {key: value for key, value in given.items() if key not in ("prompt", "prompt_file")}
    if prompt:
        given["prompt"] = prompt
    as_json: bool = given.get("as_json", False)
    quiet: bool = given.get("quiet", False)
    progress = not (as_json or quiet)
    # A .env file in the working directory, or the nearest one above it, can
    # supply the credentials.
    load_dotenv(find_dotenv(usecwd=True))

    console = _Console(progress=progress, paths=quiet)
    done: list[_Done] = []
    try:
        plan = planned(given, settable)
        with _library_log_sent_to(console):
            for number, run in enumerate(plan.runs, start=1):
                if progress:
                    if run.swept:
                        print(f"Sweep {number}/{len(plan.runs)}: {run.sweep}")
                    print(_summary(run.request), flush=True)
                done.append(_carried_out(run, plan.output_dir, plan.sidecar, console, progress))
                if done[-1].interrupted:
                    raise KeyboardInterrupt
    except ImagegenError as e:
        # Nothing a later run could do better: a mistake in the command, or no credentials.
        if as_json:
            _print_document(done, str(e))
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_USAGE if isinstance(e, RequestError) else EXIT_FAILED
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        if as_json:
            _print_document(done, None)
        return EXIT_INTERRUPTED

    if as_json:
        _print_document(done, None)
    failed = sum(run.error is not None for run in done)
    if failed:
        if len(done) > 1:
            print(f"{failed} of {_counted(len(done), 'run')} failed.", file=sys.stderr)
        return EXIT_FAILED
    saved = sum(len(run.files) for run in done)
    if not saved:
        print("No image was saved.", file=sys.stderr)
        return EXIT_FAILED
    if progress:
        print(f"\nSaved {_counted(saved, 'file')}")
    return 0


def _carried_out(
    run: Run, output_dir: Path, sidecar: bool, console: _Console, progress: bool
) -> _Done:
    """Send run's request and say what it came to, reporting it if it failed.

    A run that fails is not the end of the command: the next one may fare
    better. Raises what generate() does before anything is sent. An
    interrupt is not raised but marked on what is returned.
    """
    saved_before = len(console.saved)
    try:
        result = generate(run.request, output_dir, name=run.name, sidecar=sidecar)
    except GenerationError as e:
        where = f" ({run.sweep})" if run.swept else ""
        print(f"Error generating image{where}: {e}", file=sys.stderr)
        if progress and e.result.files:
            print(
                f"The run stopped early, after saving {_counted(len(e.result.files), 'file')}:",
                file=sys.stderr,
            )
            for saved_file in e.result.files:
                print(f"  {saved_file}", file=sys.stderr)
        return _Done(run, sidecar, e.result.files, e.result.responses, str(e))
    except KeyboardInterrupt:
        # The run returned nothing, so its files are the ones the log announced.
        files = tuple(console.saved[saved_before:])
        return _Done(run, sidecar, files, (), "Interrupted", interrupted=True)
    return _Done(run, sidecar, result.files, result.responses)


def _print_document(done: Sequence[_Done], error: str | None) -> None:
    print(json.dumps(_document(done, error), indent=2, ensure_ascii=False))
