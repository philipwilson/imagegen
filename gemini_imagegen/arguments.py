"""The command line parser: the options and their help."""

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import fields
from enum import Enum, auto
from pathlib import Path
from typing import NoReturn

from . import __version__
from .formats import OUTPUT_FORMATS, carries_record, stores_alpha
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
from .naming import DEFAULT_OUTPUT_DIR
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    UPSCALE_IMAGE_SIZES,
)
from .settings import SWEPT, UNSETTABLE, Option, listed, names_of

__all__ = [
    "OutputMode",
    "Parser",
    "UsageError",
    "build_parser",
    "output_mode",
    "parser_and_options",
]


class UsageError(Exception):
    """The command line is invalid, or it names a prompt that cannot be read."""


class Parser(argparse.ArgumentParser):
    """An ArgumentParser that raises UsageError instead of printing it and exiting."""

    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


class OutputMode(Enum):
    """What the command prints to standard output."""

    PROGRESS = auto()
    QUIET = auto()
    JSON = auto()


def output_mode(arguments: Sequence[str]) -> OutputMode:
    """Return the output mode that an invalid command line asks for, as far as can be told."""
    parser = Parser(add_help=False, argument_default=argparse.SUPPRESS)
    _printing_arguments(parser)
    try:
        chosen, _ = parser.parse_known_args(arguments)
    except UsageError:  # such as -qx, in Python 3.11
        return OutputMode.PROGRESS
    return getattr(chosen, "output", OutputMode.PROGRESS)


def _model_help() -> str:
    models = ", ".join(f"{alias} ({spec.name})" for alias, spec in MODEL_SPECS.items())
    return f"Model: {models}. Default: {DEFAULT_MODEL}"


def _models(predicate: Callable[[ModelSpec], bool]) -> str:
    """Return the models that satisfy predicate, for a help text."""
    return ", ".join(models_supporting(predicate))


def _one_of(choices: Iterable[str]) -> str:
    """Return the choices for the usage line, as {a,b,c}.

    They are not passed to argparse as choices, because ImageRequest checks them.
    """
    return f"{{{','.join(choices)}}}"


def _size_limits_help() -> str:
    """Return which models take each size that some models do not, for a help text."""
    notes = []
    for size in IMAGE_SIZES:
        supporting = [alias for alias, spec in MODEL_SPECS.items() if size in spec.image_sizes]
        if len(supporting) < len(MODEL_SPECS):
            notes.append(f"{size} is supported by: {', '.join(supporting)}.")
    return " ".join(notes)


def _format_help() -> str:
    opaque = ", ".join(name for name in OUTPUT_FORMATS if not stores_alpha(name))
    recording = ", ".join(name for name in OUTPUT_FORMATS if carries_record(name))
    return (
        "Save each image in this format, converting it unless it came in that format. "
        "Default: save it as the model returned it (a JPEG, or a PNG with --transparent). "
        "An image saved as it came keeps Google's Content Credentials; a converted one "
        f"has none. Not combinable with --transparent: {opaque}. Always converted, to "
        f"record the prompt and options in the file: {recording}"
    )


def _model_list() -> str:
    """Return the text of --list-models, generated from MODEL_SPECS."""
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
    """Prints the models and exits, as argparse's version action does for the version."""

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


def build_parser() -> argparse.ArgumentParser:
    """Return the command line's parser. Its help is generated from MODEL_SPECS."""
    return parser_and_options()[0]


def _options(actions: Iterable[argparse.Action]) -> tuple[Option, ...]:
    """Convert argparse actions to the Option type of settings.py."""
    return tuple(
        Option(
            action.dest,
            # Skip the --no- form of a flag, which is not a separate option.
            tuple(
                name.removeprefix("--")
                for name in action.option_strings
                if name.startswith("--") and not name.startswith("--no-")
            ),
            action.type if callable(action.type) else None,
        )
        for action in actions
    )


def parser_and_options() -> tuple[argparse.ArgumentParser, tuple[Option, ...]]:
    """Return the parser, and the options that the config file, --sweep or --unset can name."""
    parser = Parser(
        prog="gemini-imagegen",
        description="Generate images using Gemini (Nano Banana) image models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # Leave out options that are not given, so that settings.py can tell them
        # from options given with their default value.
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
    printed = parser.add_argument_group("what is printed")
    _printing_arguments(printed.add_mutually_exclusive_group())
    return parser, options


def _request_arguments(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """Add the options that describe the request. Returns those that --unset can name."""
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
        add("--number", "-n", type=int, help="How many times to send the request. Default: 1"),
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
                "prompt. Not combinable with --aspect, --search, --svg, --transparent or --mask. "
                f"Supported by: {_models(lambda s: s.supports_upscale)}"
            ),
        ),
    ]


def _file_arguments(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    """Add the options for the output files. Returns those that --unset can name."""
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
    """Add --like, --unset and --sweep. options are the ones that the last two can name."""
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
            "before any is sent. "
            f"OPTION is one of: {listed(names_of(options, SWEPT))}"
        ),
    )


def _printing_arguments(container: argparse._ActionsContainer) -> None:
    container.add_argument(
        "--quiet",
        "-q",
        dest="output",
        action="store_const",
        const=OutputMode.QUIET,
        help="Print only the path of each file, as it is saved, one to a line",
    )
    container.add_argument(
        "--json",
        dest="output",
        action="store_const",
        const=OutputMode.JSON,
        help=(
            "Print one JSON document when the command ends, and nothing else: the files "
            "saved, and what came of each request"
        ),
    )
