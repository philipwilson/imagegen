"""Command-line interface for Gemini image generation.

Exit status: 0 if at least one file was saved, 1 if the run failed or saved
nothing, 2 for a request that could not be sent as written (a mistake on the
command line or in the config file, an unusable input file or an output
directory that cannot be written to), 130 if interrupted.

Standard output carries the progress of the run, or with --quiet only the
paths of the files saved, or with --json one JSON document; warnings and
errors always go to standard error.

An option's value is the one given on the command line, else the one recorded
with the image named by --like, else the config file's, else the default.
"""

import argparse
import itertools
import json
import logging
import os
import re
import sys
import tomllib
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
from .output import timed_name
from .records import read_record
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    UPSCALE_IMAGE_SIZES,
    ImageOptions,
    ImageRequest,
    custom_dimensions_of,
    options_from_record,
)
from .result import GenerationResult

__all__ = ["CONFIG_VARIABLE", "build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # what argparse itself exits with
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
# Given as the prompt, it stands for standard input, as it does for a file elsewhere.
_STDIN = "-"

# The config file is the one this variable names, which must exist, or else
# gemini-imagegen/config.toml under $XDG_CONFIG_HOME (~/.config if unset).
CONFIG_VARIABLE = "GEMINI_IMAGEGEN_CONFIG"
_CONFIG_FILE = Path("gemini-imagegen", "config.toml")
# An option as the command line spells it, without its dashes, and the field
# of ImageRequest it sets. These are the options --sweep can vary.
_SWEPT = {
    "model": "model",
    "aspect": "aspect_ratio",
    "aspect-ratio": "aspect_ratio",
    "format": "output_format",
    "image-size": "image_size",
    "thinking": "thinking_level",
    "thinking-level": "thinking_level",
    "temperature": "temperature",
}
# What the config file can set, spelt the same way, and where the value goes:
# those, and three options that make sense as a standing choice.
_SETTINGS = {**_SWEPT, "number": "number", "output-dir": "output_dir", "sidecar": "sidecar"}
# The prompt and options a request is built from; the parser stores each
# under the field's own name.
_REQUEST_FIELDS = frozenset({"prompt", *ImageOptions.__annotations__})


@dataclass(frozen=True)
class _Run:
    """One request of the command, and what its files are to be called."""

    request: ImageRequest
    name: str | None  # None leaves the name to generate()
    swept: Mapping[str, str]  # the values --sweep gave it, by option; empty without a sweep


class _ConsoleHandler(logging.Handler):
    """Print the library's log records: progress to stdout, if wanted, warnings to stderr."""

    def __init__(self, *, progress: bool) -> None:
        super().__init__()
        self._progress = progress

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            print(f"Warning: {record.getMessage()}", file=sys.stderr)
        elif self._progress:
            # Flushed, so that into a pipe it still comes before a later warning.
            print(record.getMessage(), flush=True)


@contextmanager
def _library_log_printed(*, progress: bool) -> Iterator[None]:
    """Show the library's warnings, and its progress if wanted, while the block runs."""
    logger = logging.getLogger(__package__)
    handler = _ConsoleHandler(progress=progress)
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
    parser.add_argument("--model", "-m", metavar=_one_of(MODEL_SPECS), help=_model_help())
    parser.add_argument(
        "--aspect",
        "--aspect-ratio",
        "-a",
        dest="aspect_ratio",
        metavar=_one_of(ASPECT_RATIOS),
        help=(
            f"Aspect ratio. Default: {DEFAULT_ASPECT_RATIO}. Not combinable with a custom "
            f"WIDTHxHEIGHT --image-size. Panoramic ratios ({', '.join(PANORAMIC_ASPECT_RATIOS)}) "
            f"are supported by: {_models(lambda s: s.supports_panoramic)}"
        ),
    )
    parser.add_argument("--number", "-n", type=int, help="Number of images to generate. Default: 1")
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        help=f"Generation temperature, {TEMPERATURE_RANGE[0]}-{TEMPERATURE_RANGE[1]}",
    )
    parser.add_argument(
        "--format", dest="output_format", metavar=_one_of(OUTPUT_FORMATS), help=_format_help()
    )
    parser.add_argument(
        "--output-dir",
        "--output",
        "-o",
        type=Path,
        metavar="DIR",
        help=f"Directory to save the files in, created if need be. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--name",
        help=(
            "What to call the files: NAME_1, NAME_2 and so on, each with its format's "
            "extension. Default: gemini_<date>_<time>. No file is overwritten: a name "
            "that is taken gains a suffix (NAME-2_1)"
        ),
    )
    parser.add_argument(
        "--image-size",
        metavar=_one_of((*IMAGE_SIZES, "WIDTHxHEIGHT")),
        help=(
            f"Output image size. {_size_limits_help()} "
            f"Custom WIDTHxHEIGHT pixel dimensions ({CUSTOM_DIMENSION_MIN}-{CUSTOM_DIMENSION_MAX} "
            "per side, not combinable with --aspect) are supported by: "
            f"{_models(lambda s: s.supports_custom_dimensions)}"
        ),
    )
    parser.add_argument(
        "--thinking",
        "--thinking-level",
        dest="thinking_level",
        metavar=_one_of(THINKING_LEVELS),
        help=(
            "Reasoning depth. "
            + "; ".join(
                f"{alias}: {'/'.join(spec.thinking_levels)}" for alias, spec in MODEL_SPECS.items()
            )
        ),
    )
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
    parser.add_argument(
        "--transparent",
        action="store_true",
        help=(
            "Generate on a transparent background (RGBA). Supported by: "
            f"{_models(lambda s: s.supports_transparent)}"
        ),
    )
    parser.add_argument(
        "--svg",
        action="store_true",
        help=(
            "Generate a layered SVG with editable text, saved as .svg plus a raster "
            "preview. Not combinable with --search or --image-size 8K. "
            f"Supported by: {_models(lambda s: s.supports_svg)}"
        ),
    )
    parser.add_argument(
        "--mask",
        type=Path,
        help=(
            "Binary PNG mask for the first --input: only its white area is edited. "
            "Must match that image in pixel dimensions; the image must be opaque. "
            f"Not combinable with --svg. Supported by: {_models(lambda s: s.supports_mask)}"
        ),
    )
    parser.add_argument(
        "--upscale",
        action="store_true",
        help=(
            "Enlarge the --input image(s) to --image-size "
            f"({'/'.join(UPSCALE_IMAGE_SIZES)}) without changing their content; takes no "
            "prompt. Not combinable with --aspect, --search, --svg, --transparent, --mask or -n. "
            f"Supported by: {_models(lambda s: s.supports_upscale)}"
        ),
    )
    parser.add_argument(
        "--sidecar",
        action=argparse.BooleanOptionalAction,
        help=(
            "Record the prompt, the options and the names of the inputs in a .json file "
            "beside each image, which --like and gemini-imageinfo read. It is how an image "
            "saved as the model returned it keeps a record of what made it"
        ),
    )
    parser.add_argument(
        "--like",
        type=Path,
        metavar="IMAGE",
        help=(
            "Ask again for what made IMAGE: its prompt and options are read from its "
            "sidecar, or from the image if it is a PNG saved with --format png, which "
            "records no inputs. Anything given on the command line replaces what is recorded"
        ),
    )
    parser.add_argument(
        "--sweep",
        action="append",
        metavar="OPTION=VALUE,VALUE",
        help=(
            "Run once for each of the values of an option, the files of each run named "
            "for its value; repeatable, for every combination. Every request is checked "
            f"before any is sent. OPTION is one of: {', '.join(_SWEPT)}"
        ),
    )
    printed = parser.add_mutually_exclusive_group()
    printed.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Print only the paths of the files saved, one to a line",
    )
    printed.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help=(
            "Print one JSON document when the run ends, and nothing else: the files "
            "saved, each response's files and text and why it held no image, and the error "
            "if the run failed"
        ),
    )
    return parser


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


def _config_file() -> Path | None:
    """The config file to read, if there is one. Raises RequestError if a named one is missing."""
    named = os.environ.get(CONFIG_VARIABLE)
    if named:
        path = Path(named).expanduser()
        if not path.is_file():
            raise RequestError(f"The config file {CONFIG_VARIABLE} names is not there: {path}")
        return path
    home = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser()
    path = home / _CONFIG_FILE
    return path if path.is_file() else None


def _config() -> dict[str, object]:
    """The config file's settings, each under the name the parser stores that option under.

    Whether a value suits its option is for ImageRequest to say, as it is of
    one from the command line. Raises RequestError for a file that cannot be
    read or holds something it cannot set.
    """
    path = _config_file()
    if path is None:
        return {}
    try:
        written = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:  # ValueError: not UTF-8, or not TOML
        raise RequestError(f"Cannot read the config file {path}: {e}") from e
    config: dict[str, object] = {}
    for key, value in written.items():
        setting = key.replace("_", "-")
        if setting not in _SETTINGS:
            raise RequestError(
                f"Unknown setting '{key}' in the config file {path}. "
                f"Choose from: {', '.join(_SETTINGS)}"
            )
        config[_SETTINGS[setting]] = value
    output_dir = config.get("output_dir")
    if output_dir is not None:
        if not isinstance(output_dir, str):
            raise RequestError(f"output-dir must be a path, in the config file {path}")
        # No shell has been at it.
        config["output_dir"] = Path(output_dir).expanduser()
    if not isinstance(config.get("sidecar", False), bool):
        raise RequestError(f"sidecar must be true or false, in the config file {path}")
    return config


def _recorded(image: Path, given: Mapping[str, object]) -> dict[str, object]:
    """The prompt and options recorded with image, for --like.

    given is what the command line gives. Raises RequestError if nothing was
    recorded, or if what was cannot make the request again.
    """
    record = read_record(image)
    if not record:
        raise RequestError(
            f"No recorded options found for {image}: a sidecar (--sidecar) or a PNG "
            "saved with --format png holds them"
        )
    options = options_from_record(record)
    if record.get("mask_edit") == "true" and "mask" not in options and "mask" not in given:
        raise RequestError(
            f"{image} was a mask edit, and its record does not name the files: "
            "give them again with --input and --mask"
        )
    return options


def _over(lower: Mapping[str, object], upper: Mapping[str, object]) -> dict[str, object]:
    """upper's values over lower's.

    A custom image size and an aspect ratio cannot be combined, so one of the
    two given in upper drops the other, where only lower gave it.
    """
    merged = {**lower, **upper}
    size = merged.get("image_size")
    is_custom = isinstance(size, str) and custom_dimensions_of(size) is not None
    if is_custom and merged.get("aspect_ratio") is not None:
        if "aspect_ratio" not in upper:
            del merged["aspect_ratio"]
        elif "image_size" not in upper:
            del merged["image_size"]
    return merged


def _settings(given: Mapping[str, object]) -> dict[str, Any]:
    """Every option's value, by the name the parser stores it under, wherever it comes from."""
    settings = _over({"output_dir": Path(DEFAULT_OUTPUT_DIR), "sidecar": False}, _config())
    like = given.get("like")
    if isinstance(like, Path):
        settings = _over(settings, _recorded(like, given))
    return _over(settings, given)


def _combinations(sweeps: Iterable[str]) -> list[dict[str, str]]:
    """Each combination of the values that --sweep OPTION=VALUE,VALUE gave, by option.

    One empty combination if there was no sweep. Raises RequestError for a
    sweep that is not written that way.
    """
    values: dict[str, list[str]] = {}
    for sweep in sweeps:
        option, _, listed = sweep.partition("=")
        option = option.strip()
        chosen = [value.strip() for value in listed.split(",")]
        if option not in _SWEPT or not all(chosen):
            raise RequestError(
                f"--sweep takes OPTION=VALUE,VALUE, not '{sweep}'. "
                f"OPTION is one of: {', '.join(_SWEPT)}"
            )
        if any(_SWEPT[option] == _SWEPT[other] for other in values):
            raise RequestError(f"--sweep was given '{option}' twice")
        values[option] = chosen
    return [
        dict(zip(values, combination, strict=True))
        for combination in itertools.product(*values.values())
    ]


def _request(options: Mapping[str, Any]) -> ImageRequest:
    # The values come from the command line and from files, so their types
    # are for ImageRequest to check, which it does.
    return ImageRequest(**options)


def _runs(settings: Mapping[str, Any]) -> list[_Run]:
    """The requests the command makes: one, or one for each combination of a sweep.

    All of them are built here, so that none is sent if one cannot be.
    """
    options = {key: value for key, value in settings.items() if key in _REQUEST_FIELDS}
    name: str | None = settings.get("name")
    combinations = _combinations(settings.get("sweep", ()))
    if combinations == [{}]:
        return [_Run(_request(options), name, {})]
    # One name for the whole sweep, with each run's values after it.
    base = timed_name() if name is None else name
    runs = []
    for swept in combinations:
        varied: dict[str, object] = {}
        for option, value in swept.items():
            varied[_SWEPT[option]] = value
        if "temperature" in varied:
            try:
                varied["temperature"] = float(str(varied["temperature"]))
            except ValueError as e:
                raise RequestError(
                    f"A temperature in --sweep must be a number, not '{varied['temperature']}'"
                ) from e
        try:
            request = _request(_over(options, varied))
        except RequestError as e:
            raise RequestError(f"{e} (in the sweep: {_described(swept)})") from e
        spelt = "_".join(
            re.sub(r"[^A-Za-z0-9.]+", "-", value).strip("-") for value in swept.values()
        )
        runs.append(_Run(request, f"{base}_{spelt}", swept))
    return runs


def _described(swept: Mapping[str, str]) -> str:
    return ", ".join(f"{option}={value}" for option, value in swept.items())


def _document(
    done: Sequence[tuple[_Run, GenerationResult]], failure: ImagegenError | None
) -> dict[str, object]:
    """What --json prints: every file saved, each run's responses, and the error if any."""
    return {
        "files": [str(path) for _, result in done for path in result.files],
        "runs": [
            {
                "sweep": dict(run.swept),
                "files": [str(path) for path in result.files],
                "responses": [
                    {
                        "files": [str(path) for path in response.files],
                        "text": list(response.text),
                        "no_image_reason": response.no_image_reason,
                    }
                    for response in result.responses
                ],
            }
            for run, result in done
        ],
        "error": None if failure is None else str(failure),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser = build_parser()
    given = vars(parser.parse_args(argv))
    prompt = _resolve_prompt(parser, given)
    given = {key: value for key, value in given.items() if key not in ("prompt", "prompt_file")}
    if prompt:
        given["prompt"] = prompt
    as_json: bool = given.get("as_json", False)
    progress = not (as_json or given.get("quiet", False))
    # A .env file in the working directory, or the nearest one above it, can
    # supply the credentials.
    load_dotenv(find_dotenv(usecwd=True))

    # What each run came to, a run that failed part-way included.
    done: list[tuple[_Run, GenerationResult]] = []
    failure: ImagegenError | None = None
    try:
        settings = _settings(given)
        runs = _runs(settings)
        with _library_log_printed(progress=progress):
            for number, run in enumerate(runs, start=1):
                if progress:
                    if run.swept:
                        print(f"Sweep {number}/{len(runs)}: {_described(run.swept)}")
                    print(_summary(run.request), flush=True)
                try:
                    result = generate(
                        run.request,
                        settings["output_dir"],
                        name=run.name,
                        sidecar=settings["sidecar"],
                    )
                except GenerationError as e:
                    done.append((run, e.result))
                    raise
                done.append((run, result))
    except ImagegenError as e:
        failure = e
    except KeyboardInterrupt:
        # Each file was reported as it was saved, so nothing more needs listing.
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED

    saved_files = [path for _, result in done for path in result.files]
    if as_json:
        print(json.dumps(_document(done, failure), indent=2, ensure_ascii=False))
    elif not progress:
        for saved_file in saved_files:
            print(saved_file)
    if failure is not None:
        return _failed(failure, saved_files if progress else ())
    if not saved_files:
        print("No image was saved.", file=sys.stderr)
        return EXIT_FAILED
    if progress:
        print(f"\nSaved {_counted(len(saved_files), 'file')}")
    return 0


def _failed(failure: ImagegenError, saved_files: Sequence[Path]) -> int:
    """Report the error that ended the command, and the files it listed nowhere else."""
    if not isinstance(failure, GenerationError):
        print(f"Error: {failure}", file=sys.stderr)
        return EXIT_USAGE if isinstance(failure, RequestError) else EXIT_FAILED
    print(f"Error generating image: {failure}", file=sys.stderr)
    if saved_files:
        print(
            f"The run stopped early, after saving {_counted(len(saved_files), 'file')}:",
            file=sys.stderr,
        )
        for saved_file in saved_files:
            print(f"  {saved_file}", file=sys.stderr)
    return EXIT_FAILED
