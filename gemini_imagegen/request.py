"""The requests: ImageRequest and UpscaleRequest, checked against MODEL_SPECS."""

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import NamedTuple, TypedDict

from .errors import RequestError
from .formats import OUTPUT_FORMATS, stores_alpha
from .inputs import ImageFile, Input, VideoFile, YouTubeVideo, parse_input
from .models import DEFAULT_MODEL, MODEL_SPECS, TEMPERATURE_RANGE, ModelSpec

__all__ = [
    "CONFLICTS",
    "CUSTOM_DIMENSION_MAX",
    "CUSTOM_DIMENSION_MIN",
    "DEFAULT_ASPECT_RATIO",
    "UPSCALE_IMAGE_SIZES",
    "Conflict",
    "ImageOptions",
    "ImageRequest",
    "Request",
    "UpscaleRequest",
    "is_set",
]

DEFAULT_ASPECT_RATIO = "1:1"
# Custom dimensions are nb3 only. Google's docs give a range of roughly 512x512 to
# 2048x2048, and do not allow an aspect ratio with them. Both were verified against
# the Gemini API in December 2026. The pattern drops leading zeros and allows more
# digits than any valid size, so that the error can say the size is out of range.
_CUSTOM_DIMENSIONS = re.compile(r"0*([0-9]{1,9})x0*([0-9]{1,9})")
CUSTOM_DIMENSION_MIN = 512
CUSTOM_DIMENSION_MAX = 2048
# The Gemini API answered HTTP 400 to 1K (verified December 2026). According to
# Google's docs, 8K needs an input of at least 2K.
UPSCALE_IMAGE_SIZES = ("2K", "4K", "8K")


def _custom_dimensions_of(image_size: object) -> tuple[int, int] | None:
    """Return (width, height) if image_size is WIDTHxHEIGHT, else None."""
    match = (
        _CUSTOM_DIMENSIONS.fullmatch(image_size.lower()) if isinstance(image_size, str) else None
    )
    return (int(match[1]), int(match[2])) if match else None


def is_set(value: object) -> bool:
    """Return whether an option with this value is in use: it is neither None nor False."""
    # Compared by identity, because 0 equals False.
    return value is not None and value is not False


class Values(NamedTuple):
    """Some of the values of an option.

    words says which, for the help. includes says whether a value, which can be of any
    type, is one of them.
    """

    words: str
    includes: Callable[[object], bool]


def _these(names: Sequence[str]) -> Values:
    """Return the values that are one of names, in any case."""
    known = {name.lower() for name in names}
    return Values(", ".join(names), lambda value: isinstance(value, str) and value.lower() in known)


@dataclass(frozen=True)
class Conflict:
    """Two options of an ImageRequest that cannot be combined.

    Attributes:
        options: Their names.
        message: The error. It can quote the options' values, as {image_size}.
        only: The values that conflict, by the option's name, if not all of them do.
        gives_way: The options whose value from a config file or a record is dropped if
            the other option is given on the command line. An option that is not listed
            here is never dropped: the pair is an error wherever the values come from.
    """

    options: tuple[str, str]
    message: str
    only: Mapping[str, Values] = field(default_factory=dict)
    gives_way: tuple[str, ...] = ()

    def applies(self, values: Mapping[str, object]) -> bool:
        """Return whether both options are set in values, by name, and conflict."""
        return all(
            is_set(values.get(name))
            and (name not in self.only or self.only[name].includes(values[name]))
            for name in self.options
        )


# ImageRequest refuses these pairs. settings.py decides from them which value gives way to
# another, and options.py lists them in the help.
CONFLICTS = (
    # Both set the shape.
    Conflict(
        ("image_size", "aspect_ratio"),
        "Custom dimensions cannot be combined with an aspect ratio",
        {"image_size": Values("WIDTHxHEIGHT", lambda s: _custom_dimensions_of(s) is not None)},
        gives_way=("image_size", "aspect_ratio"),
    ),
    Conflict(
        ("output_format", "transparent"),
        "Output format '{output_format}' cannot be combined with a transparent background: "
        "it cannot store an alpha channel",
        {"output_format": _these([name for name in OUTPUT_FORMATS if not stores_alpha(name)])},
        gives_way=("output_format",),
    ),
    # The Gemini API answered HTTP 400 to this pair (verified December 2026).
    Conflict(
        ("svg", "google_search"), "SVG output cannot be combined with Google Search grounding"
    ),
    # It answered HTTP 400 to this too. It accepted 4K, although the preview was still 2048
    # pixels wide, and custom dimensions, which the preview matched (verified December 2026).
    Conflict(
        ("image_size", "svg"),
        "Image size '{image_size}' is not supported with SVG output",
        {"image_size": _these(["8K"])},
    ),
    # "Masked editing is not enabled for this model", HTTP 400 (verified December 2026).
    Conflict(("mask", "svg"), "Mask editing cannot be combined with SVG output"),
)


class ImageOptions(TypedDict, total=False):
    """The keyword arguments of ImageRequest, as a type for generate_image().

    ImageRequest documents them. inputs and mask accept more types than the
    fields of the same name store.
    """

    model: str
    aspect_ratio: str | None
    inputs: Iterable[Path | str | Input]
    temperature: float | None
    output_format: str | None
    image_size: str | None
    thinking_level: str | None
    google_search: bool
    transparent: bool
    svg: bool
    mask: Path | str | None


class _ForModel:
    """A request to one of the models in MODEL_SPECS."""

    model: str

    @property
    def spec(self) -> ModelSpec:
        return MODEL_SPECS[self.model]

    @property
    def model_id(self) -> str:
        return self.spec.model_id


@dataclass(frozen=True, init=False)
class ImageRequest(_ForModel):
    """A request for an image that a prompt describes.

    The constructor checks the options against the model's spec and raises
    RequestError for the first problem. It does not read any files: generate()
    does, and raises RequestError for one that it cannot use.

    Values are normalised: inputs are classified by parse_input(), mask becomes a
    Path, and names are stored in one case ('nb3', 'png', '4K', 'high').

    Attributes:
        prompt: Description of the image.
        model: Model alias, a key of MODEL_SPECS. The spec fields named below say
            which models support an option.
        aspect_ratio: One of spec.aspect_ratios, such as '16:9'. The default is
            '1:1', but mask edits keep the input's shape. Cannot be combined with
            custom dimensions.
        inputs: Paths of reference images, PDFs and videos, or YouTube URLs
            (videos need spec.supports_video).
        temperature: A number within TEMPERATURE_RANGE.
        output_format: One of OUTPUT_FORMATS, to convert each image to. By
            default, images are saved as returned (JPEG, or PNG if transparent)
            and keep Google's Content Credentials, which a conversion loses.
            'png' also records the options in the file. 'jpeg' cannot be
            combined with transparent.
        image_size: One of spec.image_sizes, or 'WIDTHxHEIGHT' in pixels
            (spec.supports_custom_dimensions), with each side between
            CUSTOM_DIMENSION_MIN and CUSTOM_DIMENSION_MAX.
        thinking_level: One of spec.thinking_levels.
        google_search: Ground the image in Google Search (spec.supports_search).
        transparent: Request a transparent background (spec.supports_transparent).
        svg: Request a layered SVG with editable text (spec.supports_svg). It is
            saved with a raster preview. Cannot be combined with google_search or
            an image_size of '8K'.
        mask: Black and white PNG whose white area marks what to edit in the
            first input (spec.supports_mask). That image must be opaque and have
            the same pixel dimensions. Cannot be combined with svg.
    """

    prompt: str
    model: str
    aspect_ratio: str | None
    inputs: tuple[Input, ...]
    temperature: float | None
    output_format: str | None
    image_size: str | None
    thinking_level: str | None
    google_search: bool
    transparent: bool
    svg: bool
    mask: Path | None

    # Written by hand because some parameters accept more types than their fields.
    def __init__(
        self,
        prompt: str,
        *,
        model: str = DEFAULT_MODEL,
        aspect_ratio: str | None = None,
        inputs: Iterable[Path | str | Input] = (),
        temperature: float | None = None,
        output_format: str | None = None,
        image_size: str | None = None,
        thinking_level: str | None = None,
        google_search: bool = False,
        transparent: bool = False,
        svg: bool = False,
        mask: Path | str | None = None,
    ) -> None:
        # The class is frozen, so set fields the way a generated __init__ does.
        store = partial(object.__setattr__, self)
        store("prompt", _prompt(prompt))
        store("model", _model(model))
        store("aspect_ratio", _aspect_ratio(aspect_ratio, self.model))
        store("inputs", _classified(inputs))
        store("temperature", _temperature(temperature))
        store("output_format", _output_format(output_format))
        store("image_size", _image_size(image_size, self.model))
        store("thinking_level", _thinking_level(thinking_level, self.model))
        store("google_search", _flag(google_search, "google_search"))
        store("transparent", _flag(transparent, "transparent"))
        store("svg", _flag(svg, "svg"))
        store("mask", _optional_path(mask, "mask"))

        spec = self.spec
        has_video = any(isinstance(item, (VideoFile, YouTubeVideo)) for item in self.inputs)
        for option, is_used, is_supported, what in (
            (
                "google_search",
                self.google_search,
                spec.supports_search,
                "Google Search grounding is",
            ),
            (
                "transparent",
                self.transparent,
                spec.supports_transparent,
                "Transparent backgrounds are",
            ),
            ("svg", self.svg, spec.supports_svg, "SVG output is"),
            ("mask", self.mask is not None, spec.supports_mask, "Mask editing is"),
            ("inputs", has_video, spec.supports_video, "Video inputs are"),
        ):
            if is_used and not is_supported:
                raise _unsupported(what, option, self.model)
        for conflict in CONFLICTS:
            if conflict.applies(vars(self)):
                raise RequestError(conflict.message.format(**vars(self)), conflict.options)
        if self.mask is not None and self.mask_edit is None:
            raise RequestError(
                "Mask editing needs an image, the one to edit, as the first input",
                ("mask", "inputs"),
            )

    @property
    def effective_aspect_ratio(self) -> str | None:
        """The aspect ratio to send, or None to let the API choose.

        None applies to custom dimensions, which already fix the shape, and to mask
        edits without a ratio, which keep the input's shape.
        """
        if self.aspect_ratio is not None:
            return self.aspect_ratio
        shape_is_given = self.mask is not None or _custom_dimensions_of(self.image_size) is not None
        return None if shape_is_given else DEFAULT_ASPECT_RATIO

    @property
    def mask_edit(self) -> tuple[Path, Path] | None:
        """(base image, mask) for a mask edit, else None. The base is the first input."""
        match self.inputs:
            case (ImageFile(base), *_) if self.mask is not None:
                return base, self.mask
        return None


@dataclass(frozen=True, init=False)
class UpscaleRequest(_ForModel):
    """A request to enlarge images.

    The model keeps the picture but redraws its fine detail. Where the input was
    blurred, it made some up (seen December 2026).

    The constructor checks and normalises the options as ImageRequest's does.

    Attributes:
        inputs: The images to enlarge. A response normally holds one image for each,
            in the same order.
        image_size: One of UPSCALE_IMAGE_SIZES.
        model: Model alias, a key of MODEL_SPECS (needs spec.supports_upscale).
        temperature, output_format, thinking_level: As for ImageRequest.
    """

    inputs: tuple[ImageFile, ...]
    image_size: str
    model: str
    temperature: float | None
    output_format: str | None
    thinking_level: str | None

    def __init__(
        self,
        inputs: Iterable[Path | str | ImageFile],
        image_size: str,
        *,
        model: str = DEFAULT_MODEL,
        temperature: float | None = None,
        output_format: str | None = None,
        thinking_level: str | None = None,
    ) -> None:
        store = partial(object.__setattr__, self)
        store("model", _model(model))
        if not self.spec.supports_upscale:
            raise _unsupported("Upscaling is", "model", self.model)
        store("inputs", _classified(inputs))
        if not self.inputs or not all(isinstance(item, ImageFile) for item in self.inputs):
            raise RequestError("Upscaling needs one or more image inputs", ("inputs",))
        store("image_size", _upscale_size(image_size))
        store("temperature", _temperature(temperature))
        store("output_format", _output_format(output_format))
        store("thinking_level", _thinking_level(thinking_level, self.model))


Request = ImageRequest | UpscaleRequest


# Each of these takes an option's value as the caller gave it, and returns it as it is
# stored. They raise RequestError for a value that the option does not take, and quote it
# as it was given.


def _prompt(value: object) -> str:
    prompt = _text(value, "prompt")
    if not prompt.strip():
        raise RequestError("A prompt is required", ("prompt",))
    return prompt


def _model(value: object) -> str:
    model = _text(value, "model").lower()
    if model not in MODEL_SPECS:
        raise RequestError(f"Unknown model '{value}'. {_choose_from(MODEL_SPECS)}", ("model",))
    return model


def _aspect_ratio(value: object, model: str) -> str | None:
    if value is None:
        return None
    choices = MODEL_SPECS[model].aspect_ratios
    return _chosen(_text(value, "aspect_ratio"), choices, "Aspect ratio", "aspect_ratio", model)


def _thinking_level(value: object, model: str) -> str | None:
    if value is None:
        return None
    choices = MODEL_SPECS[model].thinking_levels
    return _chosen(
        _text(value, "thinking_level"), choices, "Thinking level", "thinking_level", model
    )


def _image_size(value: object, model: str) -> str | None:
    """Return '4K' or '1280x720', in which there are no leading zeros."""
    if value is None:
        return None
    size, spec = _text(value, "image_size"), MODEL_SPECS[model]
    dimensions = _custom_dimensions_of(size)
    if dimensions is None:
        custom = ", or WIDTHxHEIGHT in pixels" if spec.supports_custom_dimensions else ""
        return _chosen(size, spec.image_sizes, "Image size", "image_size", model, custom)
    if not spec.supports_custom_dimensions:
        raise _unsupported("Custom dimensions are", "image_size", model)
    if not all(CUSTOM_DIMENSION_MIN <= side <= CUSTOM_DIMENSION_MAX for side in dimensions):
        raise RequestError(
            f"Custom dimension '{size}' is out of range: each side must be "
            f"between {CUSTOM_DIMENSION_MIN} and {CUSTOM_DIMENSION_MAX} pixels",
            ("image_size",),
        )
    return "{}x{}".format(*dimensions)


def _upscale_size(value: object) -> str:
    if value is None:
        raise RequestError(
            f"Upscaling needs an image size. {_choose_from(UPSCALE_IMAGE_SIZES)}", ("image_size",)
        )
    size = _text(value, "image_size")
    if size.upper() not in UPSCALE_IMAGE_SIZES:
        raise RequestError(
            f"Image size '{size}' is not supported for upscaling. "
            f"{_choose_from(UPSCALE_IMAGE_SIZES)}",
            ("image_size",),
        )
    return size.upper()


def _output_format(value: object) -> str | None:
    if value is None:
        return None
    name = _text(value, "output_format").lower()
    if name not in OUTPUT_FORMATS:
        raise RequestError(
            f"Unknown output format '{value}'. {_choose_from(OUTPUT_FORMATS)}", ("output_format",)
        )
    return name


def _temperature(value: object) -> float | None:
    if value is None:
        return None
    # bool is a subclass of int.
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise RequestError(
            f"temperature must be a number, not {type(value).__name__}", ("temperature",)
        )
    lowest, highest = TEMPERATURE_RANGE
    if not lowest <= value <= highest:
        raise RequestError(f"Temperature must be between {lowest} and {highest}", ("temperature",))
    return value


def _classified(inputs: object) -> tuple[Input, ...]:
    """Return inputs as a tuple of classified inputs."""
    # Reject a single string, which would iterate as characters.
    if isinstance(inputs, (str, Path, Input)) or not isinstance(inputs, Iterable):
        raise RequestError(
            "inputs must be a list of paths or URLs, not a single value", ("inputs",)
        )
    classified = []
    for ref in inputs:
        if not isinstance(ref, (str, Path, Input)):
            raise RequestError(
                f"An input must be a path or a URL, not {type(ref).__name__}", ("inputs",)
            )
        try:
            classified.append(parse_input(ref))
        except RequestError as e:
            raise RequestError(str(e), ("inputs",)) from e
    return tuple(classified)


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise RequestError(f"{name} must be True or False, not {type(value).__name__}", (name,))
    return value


def _optional_path(value: object, name: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, Path)):
        raise RequestError(f"{name} must be a path, not {type(value).__name__}", (name,))
    return Path(value)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise RequestError(f"{name} must be a string, not {type(value).__name__}", (name,))
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as e:
        # A lone surrogate, which JSON can spell but UTF-8 cannot encode.
        raise RequestError(f"{name} holds text that is not valid Unicode", (name,)) from e
    return value


def _chosen(
    value: str, choices: Iterable[str], what: str, option: str, model: str, others: str = ""
) -> str:
    """Return the one of choices that value names, in any case.

    Raises RequestError if the model has no such choice. others adds to the list of them.
    """
    for choice in choices:
        if choice.lower() == value.lower():
            return choice
    raise RequestError(
        f"{what} '{value}' is not supported by {_label(model)}. {_choose_from(choices)}{others}",
        (option, "model"),
    )


def _unsupported(what: str, option: str, model: str) -> RequestError:
    """Return the error for something that the model cannot do. what ends in a verb."""
    options = (option,) if option == "model" else (option, "model")
    return RequestError(f"{what} not supported by {_label(model)}", options)


def _label(model: str) -> str:
    return f"'{model}' ({MODEL_SPECS[model].model_id})"


def _choose_from(choices: Iterable[str]) -> str:
    """Return the sentence that lists the valid choices in an error message."""
    return f"Choose from: {', '.join(choices)}"
