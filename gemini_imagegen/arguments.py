"""The command line parser. options.py has the options that describe a request."""

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import fields
from enum import Enum, auto
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .models import DEFAULT_MODEL, MODEL_SPECS, ModelSpec
from .options import (
    FILE_OPTIONS,
    IN_SWEEP,
    REQUEST_OPTIONS,
    UNSETTABLE,
    Option,
    conflicts_of,
    listed,
)

__all__ = ["OutputMode", "Parser", "UsageError", "asks_for_json", "build_parser"]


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


def asks_for_json(arguments: Sequence[str]) -> bool:
    """Return whether an invalid command line asks for JSON, as far as can be told."""
    parser = Parser(add_help=False)
    parser.add_argument("--json", action="store_true")
    try:
        known, _ = parser.parse_known_args(arguments)
    except UsageError:  # such as --json=yes
        return True
    return bool(known.json)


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
    """Return the command line's parser."""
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
    request = parser.add_argument_group("the request")
    _prompt_arguments(request)
    _add(request, REQUEST_OPTIONS)
    files = parser.add_argument_group("the files")
    files.add_argument(
        "--name",
        help=(
            "What to call the files: NAME_1, NAME_2 and so on, each with its format's "
            "extension. Default: gemini_<date>_<time>. No file is overwritten: a name "
            "that is taken gains a suffix (NAME-2_1)"
        ),
    )
    _add(files, FILE_OPTIONS)
    _repeating_arguments(parser.add_argument_group("asking again, and asking several times"))
    printed = parser.add_argument_group("what is printed")
    _printing_arguments(printed.add_mutually_exclusive_group())
    return parser


def _add(container: argparse._ActionsContainer, options: Iterable[Option]) -> None:
    """Add options to the parser, with what each cannot be combined with in its help."""
    for option in options:
        conflicts = conflicts_of(option)
        settings: dict[str, Any] = {
            "dest": option.field,
            "action": option.action,
            "help": option.help + (f". Not combinable with: {conflicts}" if conflicts else ""),
        }
        if option.metavar is not None:
            settings["metavar"] = option.metavar
        if option.parse is not None:
            settings["type"] = option.parse
        container.add_argument(*option.flags, **settings)


def _prompt_arguments(container: argparse._ActionsContainer) -> None:
    container.add_argument(
        "prompt",
        nargs="?",
        help="Text description of the image to generate; - reads it from standard input",
    )
    container.add_argument(
        "--prompt-file",
        "--file",
        "-f",
        type=Path,
        metavar="FILE",
        help="Read the prompt from a UTF-8 text file",
    )


def _repeating_arguments(container: argparse._ActionsContainer) -> None:
    add = container.add_argument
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
            f"{listed(UNSETTABLE)}"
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
            f"OPTION is one of: {listed(IN_SWEEP)}"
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
