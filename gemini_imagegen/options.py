"""The table of the command line's options for a request and its files.

arguments.py makes the parser from it. settings.py takes from it what the config file,
--sweep and --unset can name, and reporting.py how to describe a request.
"""

import argparse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .formats import OUTPUT_FORMATS, carries_record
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
    CONFLICTS,
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    UPSCALE_IMAGE_SIZES,
    ImageOptions,
    UpscaleRequest,
)

__all__ = [
    "FILE_OPTIONS",
    "IN_CONFIG",
    "IN_SWEEP",
    "NOT_FOR_UPSCALES",
    "OPTIONS",
    "REQUEST_OPTIONS",
    "UNSETTABLE",
    "Option",
    "by_name",
    "conflicts_of",
    "flag_of",
    "listed",
]


@dataclass(frozen=True)
class Option:
    """An option of the command line.

    Attributes:
        field: What it sets: a field of ImageRequest or UpscaleRequest, or number,
            upscale, output_dir or sidecar.
        flags: Its names. Messages use the first.
        help: Its help, without the options that it cannot be combined with.
        metavar: What the help calls its value.
        action: What argparse does with it.
        parse: Converts the text of a value. None keeps the text.
        in_config: Whether the config file can set it.
        in_sweep: Whether --sweep can vary it.
        summary: The line for it when a request is described, with {} for its value.
    """

    field: str
    flags: tuple[str, ...]
    help: str
    metavar: str | None = None
    action: str | type[argparse.Action] = "store"
    parse: Callable[[str], object] | None = None
    in_config: bool = False
    in_sweep: bool = False
    summary: str | None = None

    @property
    def names(self) -> tuple[str, ...]:
        """Its long names without dashes, as the config file, --sweep and --unset take them."""
        return tuple(flag.removeprefix("--") for flag in self.flags if flag.startswith("--"))


def by_name(options: Iterable[Option]) -> dict[str, Option]:
    """Return options by each of their names, in order."""
    return {name: option for option in options for name in option.names}


def listed(named: Mapping[str, Option]) -> str:
    """Return the options as a list for messages, each by its first name."""
    return ", ".join(dict.fromkeys(option.names[0] for option in named.values()))


def _models(predicate: Callable[[ModelSpec], bool]) -> str:
    return ", ".join(models_supporting(predicate))


def _one_of(choices: Iterable[str]) -> str:
    """Return the choices for the usage line, as {a,b,c}.

    They are not passed to argparse as choices, because the request checks them.
    """
    return f"{{{','.join(choices)}}}"


def _sizes_of_some_models() -> str:
    """Return which models take each size that some models do not."""
    notes = []
    for size in IMAGE_SIZES:
        supporting = [alias for alias, spec in MODEL_SPECS.items() if size in spec.image_sizes]
        if len(supporting) < len(MODEL_SPECS):
            notes.append(f"{size} is supported by: {', '.join(supporting)}.")
    return " ".join(notes)


REQUEST_OPTIONS = (
    Option(
        "inputs",
        ("--input", "--image", "-i"),
        "Input(s), repeatable: reference image(s) for editing, PDF files, and video files or "
        f"YouTube URLs. Video is supported by: {_models(lambda spec: spec.supports_video)}",
        metavar="INPUT",
        action="append",
    ),
    Option(
        "model",
        ("--model", "-m"),
        "Model: "
        + ", ".join(f"{alias} ({spec.name})" for alias, spec in MODEL_SPECS.items())
        + f". Default: {DEFAULT_MODEL}",
        metavar=_one_of(MODEL_SPECS),
        in_config=True,
        in_sweep=True,
    ),
    Option(
        "aspect_ratio",
        ("--aspect", "--aspect-ratio", "-a"),
        f"Aspect ratio. Default: {DEFAULT_ASPECT_RATIO}. Panoramic ratios "
        f"({', '.join(PANORAMIC_ASPECT_RATIOS)}) are supported by: "
        f"{_models(lambda spec: spec.supports_panoramic)}",
        metavar=_one_of(ASPECT_RATIOS),
        in_config=True,
        in_sweep=True,
        summary="Aspect ratio: {}",
    ),
    Option(
        "image_size",
        ("--image-size",),
        f"Output image size. {_sizes_of_some_models()} Custom WIDTHxHEIGHT pixel dimensions "
        f"({CUSTOM_DIMENSION_MIN}-{CUSTOM_DIMENSION_MAX} per side) are supported by: "
        f"{_models(lambda spec: spec.supports_custom_dimensions)}",
        metavar=_one_of((*IMAGE_SIZES, "WIDTHxHEIGHT")),
        in_config=True,
        in_sweep=True,
        summary="Image size: {}",
    ),
    Option(
        "thinking_level",
        ("--thinking", "--thinking-level"),
        "Reasoning depth. "
        + "; ".join(
            f"{alias}: {'/'.join(spec.thinking_levels)}" for alias, spec in MODEL_SPECS.items()
        ),
        metavar=_one_of(THINKING_LEVELS),
        in_config=True,
        in_sweep=True,
        summary="Thinking level: {}",
    ),
    Option(
        "temperature",
        ("--temperature", "-t"),
        f"Generation temperature, {TEMPERATURE_RANGE[0]}-{TEMPERATURE_RANGE[1]}",
        parse=float,
        in_config=True,
        in_sweep=True,
        summary="Temperature: {}",
    ),
    Option(
        "number",
        ("--number", "-n"),
        "How many times to send the request. Default: 1",
        parse=int,
        in_config=True,
    ),
    Option(
        "google_search",
        ("--search", "--google-search"),
        "Enable Google Search grounding for real-world/current facts. "
        f"Supported by: {_models(lambda spec: spec.supports_search)}",
        action="store_true",
        summary="Google Search grounding: enabled",
    ),
    Option(
        "transparent",
        ("--transparent",),
        "Generate on a transparent background (RGBA). "
        f"Supported by: {_models(lambda spec: spec.supports_transparent)}",
        action="store_true",
        summary="Background: transparent",
    ),
    Option(
        "svg",
        ("--svg",),
        "Generate a layered SVG with editable text, saved as .svg plus a raster preview. "
        f"Supported by: {_models(lambda spec: spec.supports_svg)}",
        action="store_true",
        summary="Output: layered SVG with raster preview",
    ),
    Option(
        "mask",
        ("--mask",),
        "Binary PNG mask for the first --input: only its white area is edited. Must match "
        "that image in pixel dimensions; the image must be opaque. "
        f"Supported by: {_models(lambda spec: spec.supports_mask)}",
        parse=Path,
        summary="Mask: {} (edits limited to its white area)",
    ),
    Option(
        "upscale",
        ("--upscale",),
        f"Enlarge the --input image(s) to --image-size ({'/'.join(UPSCALE_IMAGE_SIZES)}). "
        "The picture is kept, but fine detail is redrawn and can change. Takes no prompt. "
        f"Supported by: {_models(lambda spec: spec.supports_upscale)}",
        action="store_true",
    ),
)
FILE_OPTIONS = (
    Option(
        "output_format",
        ("--format",),
        "Save each image in this format, converting it unless it came in that format. "
        "Default: save it as the model returned it (a JPEG, or a PNG with --transparent). "
        "An image saved as it came keeps Google's Content Credentials; a converted one has "
        "none. Always converted, to record the prompt and options in the file: "
        f"{', '.join(name for name in OUTPUT_FORMATS if carries_record(name))}",
        metavar=_one_of(OUTPUT_FORMATS),
        in_config=True,
        in_sweep=True,
        summary="Format: {}",
    ),
    Option(
        "output_dir",
        ("--output-dir", "--output", "-o"),
        f"Directory to save the files in, created if need be. Default: {DEFAULT_OUTPUT_DIR}",
        metavar="DIR",
        parse=Path,
        in_config=True,
    ),
    Option(
        "sidecar",
        ("--sidecar",),
        "Record the prompt, the options and the names of the inputs in a .json file beside "
        "each image, which --like and gemini-imageinfo read. It is how an image saved as the "
        "model returned it keeps a record of what made it",
        action=argparse.BooleanOptionalAction,
        in_config=True,
    ),
)
OPTIONS = (*REQUEST_OPTIONS, *FILE_OPTIONS)
# What the config file, --sweep and --unset can name.
IN_CONFIG = by_name(option for option in OPTIONS if option.in_config)
IN_SWEEP = by_name(option for option in OPTIONS if option.in_sweep)
UNSETTABLE = by_name(OPTIONS)
# The options for an image that an upscale does not take.
NOT_FOR_UPSCALES = tuple(
    name for name in ImageOptions.__annotations__ if name not in UpscaleRequest.__annotations__
)
_FLAGS = {option.field: option.flags[0] for option in OPTIONS}


def flag_of(field: str) -> str:
    """Return the first flag of the option that sets field, or field itself if none does."""
    return _FLAGS.get(field, field)


def conflicts_of(option: Option) -> str:
    """Return what option cannot be combined with, for its help: '--search, --image-size 8K'."""
    if option.field == "upscale":
        return ", ".join(map(flag_of, NOT_FOR_UPSCALES))
    others = []
    for conflict in CONFLICTS:
        if option.field in conflict.options:
            (other,) = set(conflict.options) - {option.field}
            own_values, values = conflict.only.get(option.field), conflict.only.get(other)
            others.append(
                f"{own_values.words + ' with ' if own_values else ''}{flag_of(other)}"
                f"{' ' + values.words if values else ''}"
            )
    return ", ".join(others)
