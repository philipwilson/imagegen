"""The command line's options: the parser, its help, and what each option sets."""

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import fields
from pathlib import Path
from typing import NoReturn

from . import __version__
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
from .naming import DEFAULT_OUTPUT_DIR
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    UPSCALE_IMAGE_SIZES,
)
from .settings import SWEPT, UNSETTABLE, Option, listed, names_of

__all__ = ["Parser", "UsageError", "build_parser", "parser_and_options"]


class UsageError(Exception):
    """The command line cannot be parsed, or names a prompt that cannot be read."""


class Parser(argparse.ArgumentParser):
    """A parser that raises UsageError where argparse would print and exit."""

    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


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


def build_parser() -> argparse.ArgumentParser:
    """The command line's parser, with its help derived from MODEL_SPECS."""
    return parser_and_options()[0]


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


def parser_and_options() -> tuple[argparse.ArgumentParser, tuple[Option, ...]]:
    """The parser, and its options that have a value to set: see settings.py."""
    parser = Parser(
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
    """Register the options that describe the request; returns those that take a value."""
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
    """Register the options that say where the files go; returns those that take a value."""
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
    """Register the options that choose what the command prints."""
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
