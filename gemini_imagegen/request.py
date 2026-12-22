"""ImageRequest: the options of one run, validated against MODEL_SPECS."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TypedDict

from .errors import RequestError
from .formats import OUTPUT_FORMATS, stores_alpha
from .inputs import ImageFile, Input, VideoFile, YouTubeVideo, parse_input
from .models import DEFAULT_MODEL, MODEL_SPECS, TEMPERATURE_RANGE, ModelSpec

__all__ = [
    "CUSTOM_DIMENSION_MAX",
    "CUSTOM_DIMENSION_MIN",
    "DEFAULT_ASPECT_RATIO",
    "METADATA_KEYS",
    "METADATA_VERSION",
    "UPSCALE_IMAGE_SIZES",
    "ImageOptions",
    "ImageRequest",
    "custom_dimensions_of",
]

DEFAULT_ASPECT_RATIO = "1:1"
# The Gemini API answered HTTP 400 to 8K with SVG output. It accepted 4K, although
# the preview was still 2048 pixels wide, and custom dimensions, which the preview
# matched (verified December 2026).
_SIZES_REFUSED_WITH_SVG = ("8K",)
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
# The version of the text that ImageRequest.metadata() writes, stored under
# record_version. Since version 2, an option in METADATA_KEYS that is missing had its
# default value. In older text, which has no version, its value is unknown.
# Increase the number for any change that an older reader would misread.
METADATA_VERSION = "2"
# The keys that ImageRequest.metadata() can write. gemini-imageinfo shows them.
METADATA_KEYS = (
    "record_version",
    "prompt",
    "model",
    "aspect_ratio",
    "temperature",
    "image_size",
    "thinking_level",
    "google_search",
    "background",
    "svg_preview",
    "mask_edit",
    "upscale",
    "inputs",
)


class ImageOptions(TypedDict, total=False):
    """The keyword arguments of ImageRequest, as a type for generate_image().

    ImageRequest documents them. inputs and mask accept more types than the
    fields of the same name store.
    """

    model: str
    aspect_ratio: str | None
    inputs: Iterable[Path | str | Input]
    number: int
    temperature: float | None
    output_format: str | None
    image_size: str | None
    thinking_level: str | None
    google_search: bool
    transparent: bool
    svg: bool
    mask: Path | str | None
    upscale: bool


@dataclass(frozen=True, init=False)
class ImageRequest:
    """The options of one run.

    The constructor checks the options against the model's spec and raises
    RequestError for the first problem. It does not read any files: generate()
    does, and raises RequestError for one that it cannot use.

    Values are normalised: inputs are classified by parse_input(), mask becomes a
    Path, and names are stored in one case ('nb3', 'png', '4K', 'high').

    Attributes:
        prompt: Description of the image. Required, except when upscaling, which
            takes none.
        model: Model alias, a key of MODEL_SPECS. The spec fields named below say
            which models support an option.
        aspect_ratio: One of spec.aspect_ratios, such as '16:9'. The default is
            '1:1', but mask edits and upscales keep the input's shape. Cannot be
            combined with custom dimensions.
        inputs: Paths of reference images, PDFs and videos, or YouTube URLs
            (videos need spec.supports_video).
        number: How many times to send the request. Each normally yields one
            image.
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
        upscale: Enlarge each input to image_size, one of UPSCALE_IMAGE_SIZES,
            without changing its content (spec.supports_upscale). Takes no
            prompt, aspect_ratio, google_search, transparent, svg or mask, and
            number must be 1.
    """

    prompt: str
    model: str
    aspect_ratio: str | None
    inputs: tuple[Input, ...]
    number: int
    temperature: float | None
    output_format: str | None
    image_size: str | None
    thinking_level: str | None
    google_search: bool
    transparent: bool
    svg: bool
    mask: Path | None
    upscale: bool

    # Written by hand because some parameters accept more types than their fields.
    def __init__(
        self,
        prompt: str = "",
        *,
        model: str = DEFAULT_MODEL,
        aspect_ratio: str | None = None,
        inputs: Iterable[Path | str | Input] = (),
        number: int = 1,
        temperature: float | None = None,
        output_format: str | None = None,
        image_size: str | None = None,
        thinking_level: str | None = None,
        google_search: bool = False,
        transparent: bool = False,
        svg: bool = False,
        mask: Path | str | None = None,
        upscale: bool = False,
    ) -> None:
        # The class is frozen, so set fields the way a generated __init__ does.
        store = partial(object.__setattr__, self)
        store("prompt", _text(prompt, "prompt"))
        store("model", _text(model, "model").lower())
        store("aspect_ratio", _optional_text(aspect_ratio, "aspect_ratio"))
        store("inputs", _classified(inputs))
        store("number", _whole_number(number, "number"))
        store("temperature", _optional_number(temperature, "temperature"))
        store("output_format", _lower(_optional_text(output_format, "output_format")))
        store("image_size", _normalised_size(_optional_text(image_size, "image_size")))
        store("thinking_level", _lower(_optional_text(thinking_level, "thinking_level")))
        store("google_search", _flag(google_search, "google_search"))
        store("transparent", _flag(transparent, "transparent"))
        store("svg", _flag(svg, "svg"))
        store("mask", _optional_path(mask, "mask"))
        store("upscale", _flag(upscale, "upscale"))

        # Error messages quote the value as given, not as normalised.
        if self.model not in MODEL_SPECS:
            raise RequestError(f"Unknown model '{model}'. {_choose_from(MODEL_SPECS)}", ("model",))
        if self.output_format is not None and self.output_format not in OUTPUT_FORMATS:
            raise RequestError(
                f"Unknown output format '{output_format}'. {_choose_from(OUTPUT_FORMATS)}",
                ("output_format",),
            )
        if self.number < 1:
            raise RequestError("number must be at least 1", ("number",))
        if not self.upscale and not self.prompt.strip():
            raise RequestError("A prompt is required", ("prompt",))
        _check_image_size(self, image_size)
        _check_aspect_ratio(self)
        _check_thinking_level(self, thinking_level)
        _check_search(self)
        _check_transparent(self)
        _check_svg(self)
        _check_inputs(self)
        _check_mask(self)
        _check_upscale(self)
        _check_temperature(self)

    @property
    def spec(self) -> ModelSpec:
        return MODEL_SPECS[self.model]

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    @property
    def label(self) -> str:
        """The model's name for error messages."""
        return f"'{self.model}' ({self.model_id})"

    @property
    def custom_dimensions(self) -> tuple[int, int] | None:
        """(width, height) if image_size is WIDTHxHEIGHT, else None."""
        return custom_dimensions_of(self.image_size or "")

    @property
    def effective_aspect_ratio(self) -> str | None:
        """The aspect ratio to send, or None to let the API choose.

        None applies to custom dimensions, which already fix the shape, and to mask
        edits and upscales without a ratio, which keep the input's shape.
        """
        if self.aspect_ratio is not None:
            return self.aspect_ratio
        shape_is_given = self.custom_dimensions is not None or self.mask is not None or self.upscale
        return None if shape_is_given else DEFAULT_ASPECT_RATIO

    @property
    def mask_edit(self) -> tuple[Path, Path] | None:
        """(base image, mask) for a mask edit, else None. The base is the first input."""
        match self.inputs:
            case (ImageFile(base), *_) if self.mask is not None:
                return base, self.mask
        return None

    def metadata(self) -> dict[str, str]:
        """Return the options as text to embed in the output, keyed by METADATA_KEYS."""
        optional = {
            "record_version": METADATA_VERSION,
            "prompt": self.prompt or None,
            "model": self.model_id,
            "aspect_ratio": self.effective_aspect_ratio,
            "temperature": None if self.temperature is None else str(self.temperature),
            "image_size": self.image_size,
            "thinking_level": self.thinking_level,
            "google_search": "true" if self.google_search else None,
            "background": "transparent" if self.transparent else None,
            "svg_preview": "true" if self.svg else None,
            "mask_edit": "true" if self.mask is not None else None,
            "upscale": "true" if self.upscale else None,
            # Only the number of inputs: their paths should not travel with the image.
            "inputs": str(len(self.inputs)) if self.inputs else None,
        }
        return {key: value for key, value in optional.items() if value is not None}


def custom_dimensions_of(image_size: str) -> tuple[int, int] | None:
    """Return (width, height) if image_size is WIDTHxHEIGHT, else None."""
    match = _CUSTOM_DIMENSIONS.fullmatch(image_size.lower())
    return (int(match[1]), int(match[2])) if match else None


def _choose_from(choices: Iterable[str]) -> str:
    """Return the sentence that lists the valid choices in an error message."""
    return f"Choose from: {', '.join(choices)}"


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


def _lower(value: str | None) -> str | None:
    return None if value is None else value.lower()


def _normalised_size(image_size: str | None) -> str | None:
    """Return image_size as stored and sent: '4K' or '1280x720'."""
    if image_size is None:
        return None
    dimensions = custom_dimensions_of(image_size)
    return image_size.upper() if dimensions is None else "{}x{}".format(*dimensions)


# Type checks for untyped callers. Each returns the value, or raises RequestError
# with the option's name.


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise RequestError(f"{name} must be a string, not {type(value).__name__}", (name,))
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as e:
        # A lone surrogate, which JSON can spell but UTF-8 cannot encode.
        raise RequestError(f"{name} holds text that is not valid Unicode", (name,)) from e
    return value


def _optional_text(value: object, name: str) -> str | None:
    return None if value is None else _text(value, name)


def _whole_number(value: object, name: str) -> int:
    # bool is a subclass of int.
    if not isinstance(value, int) or isinstance(value, bool):
        raise RequestError(f"{name} must be a whole number", (name,))
    return value


def _optional_number(value: object, name: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise RequestError(f"{name} must be a number, not {type(value).__name__}", (name,))
    return value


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


def _check_image_size(request: ImageRequest, given: str | None) -> None:
    """Check image_size. given is the original spelling, for error messages."""
    spec, label, image_size = request.spec, request.label, request.image_size
    if image_size is None:
        return
    dimensions = request.custom_dimensions
    if dimensions is not None:
        if not spec.supports_custom_dimensions:
            raise RequestError(
                f"Custom dimensions are not supported by {label}", ("image_size", "model")
            )
        if not all(CUSTOM_DIMENSION_MIN <= side <= CUSTOM_DIMENSION_MAX for side in dimensions):
            raise RequestError(
                f"Custom dimension '{given}' is out of range: each side must be "
                f"between {CUSTOM_DIMENSION_MIN} and {CUSTOM_DIMENSION_MAX} pixels",
                ("image_size",),
            )
        return
    if image_size not in spec.image_sizes:
        custom = ", or WIDTHxHEIGHT in pixels" if spec.supports_custom_dimensions else ""
        raise RequestError(
            f"Image size '{given}' is not supported by {label}. "
            f"{_choose_from(spec.image_sizes)}{custom}",
            ("image_size", "model"),
        )


def _check_aspect_ratio(request: ImageRequest) -> None:
    aspect_ratio = request.aspect_ratio
    if aspect_ratio is None:
        return
    if request.custom_dimensions is not None:
        raise RequestError(
            "Custom dimensions cannot be combined with an aspect ratio",
            ("image_size", "aspect_ratio"),
        )
    if aspect_ratio not in request.spec.aspect_ratios:
        raise RequestError(
            f"Aspect ratio '{aspect_ratio}' is not supported by {request.label}. "
            f"{_choose_from(request.spec.aspect_ratios)}",
            ("aspect_ratio", "model"),
        )


def _check_thinking_level(request: ImageRequest, given: str | None) -> None:
    thinking_level = request.thinking_level
    if thinking_level is None:
        return
    if thinking_level not in request.spec.thinking_levels:
        raise RequestError(
            f"Thinking level '{given}' is not supported by {request.label}. "
            f"{_choose_from(request.spec.thinking_levels)}",
            ("thinking_level", "model"),
        )


def _check_search(request: ImageRequest) -> None:
    if request.google_search and not request.spec.supports_search:
        raise RequestError(
            f"Google Search grounding is not supported by {request.label}",
            ("google_search", "model"),
        )


def _check_svg(request: ImageRequest) -> None:
    if not request.svg:
        return
    if not request.spec.supports_svg:
        raise RequestError(f"SVG output is not supported by {request.label}", ("svg", "model"))
    # The Gemini API answered HTTP 400 to this pair (verified December 2026).
    if request.google_search:
        raise RequestError(
            "SVG output cannot be combined with Google Search grounding", ("svg", "google_search")
        )
    if request.image_size in _SIZES_REFUSED_WITH_SVG:
        raise RequestError(
            f"Image size '{request.image_size}' is not supported with SVG output",
            ("image_size", "svg"),
        )


def _check_transparent(request: ImageRequest) -> None:
    if not request.transparent:
        return
    if not request.spec.supports_transparent:
        raise RequestError(
            f"Transparent backgrounds are not supported by {request.label}",
            ("transparent", "model"),
        )
    if request.output_format is not None and not stores_alpha(request.output_format):
        raise RequestError(
            f"{request.output_format.upper()} output cannot be combined with a transparent "
            "background: the format cannot store an alpha channel",
            ("output_format", "transparent"),
        )


def _check_inputs(request: ImageRequest) -> None:
    has_video = any(isinstance(item, (VideoFile, YouTubeVideo)) for item in request.inputs)
    if has_video and not request.spec.supports_video:
        raise RequestError(
            f"Video inputs are not supported by {request.label}", ("inputs", "model")
        )


def _check_mask(request: ImageRequest) -> None:
    if request.mask is None:
        return
    if not request.spec.supports_mask:
        raise RequestError(f"Mask editing is not supported by {request.label}", ("mask", "model"))
    if request.upscale:
        raise RequestError("Mask editing cannot be combined with upscaling", ("mask", "upscale"))
    if request.svg:
        raise RequestError("Mask editing cannot be combined with SVG output", ("mask", "svg"))
    if request.mask_edit is None:
        raise RequestError(
            "Mask editing needs an image, the one to edit, as the first input", ("mask", "inputs")
        )


def _check_upscale(request: ImageRequest) -> None:
    if not request.upscale:
        return
    if not request.spec.supports_upscale:
        raise RequestError(f"Upscaling is not supported by {request.label}", ("upscale", "model"))
    if request.prompt.strip():
        raise RequestError(
            "Upscaling takes no prompt: it enlarges the inputs unchanged", ("upscale", "prompt")
        )
    inputs = request.inputs
    if not inputs or not all(isinstance(item, ImageFile) for item in inputs):
        raise RequestError("Upscaling needs one or more image inputs", ("upscale", "inputs"))
    if request.image_size is None:
        raise RequestError(
            f"Upscaling needs an image size. {_choose_from(UPSCALE_IMAGE_SIZES)}",
            ("upscale", "image_size"),
        )
    if request.image_size not in UPSCALE_IMAGE_SIZES:
        raise RequestError(
            f"Image size '{request.image_size}' is not supported for upscaling. "
            f"{_choose_from(UPSCALE_IMAGE_SIZES)}",
            ("upscale", "image_size"),
        )
    if request.aspect_ratio is not None:
        raise RequestError(
            "Upscaling cannot be combined with an aspect ratio", ("upscale", "aspect_ratio")
        )
    if request.google_search:
        raise RequestError(
            "Upscaling cannot be combined with Google Search grounding",
            ("upscale", "google_search"),
        )
    if request.svg:
        raise RequestError("Upscaling cannot be combined with SVG output", ("upscale", "svg"))
    if request.transparent:
        raise RequestError(
            "Upscaling cannot be combined with a transparent background: "
            "the output keeps the input's background",
            ("upscale", "transparent"),
        )
    if request.number != 1:
        raise RequestError(
            "Upscaling returns one image per input; number must be 1", ("upscale", "number")
        )


def _check_temperature(request: ImageRequest) -> None:
    if request.temperature is None:
        return
    lo, hi = TEMPERATURE_RANGE
    if not (lo <= request.temperature <= hi):
        raise RequestError(f"Temperature must be between {lo} and {hi}", ("temperature",))
