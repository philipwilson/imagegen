"""The image request: every option of one run, checked against MODEL_SPECS."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from .errors import RequestError
from .inputs import ImageFile, Input, VideoFile, YouTubeVideo, parse_input
from .models import DEFAULT_MODEL, MODEL_SPECS, TEMPERATURE_RANGE, ModelSpec
from .output import OUTPUT_FORMATS, stores_alpha

__all__ = [
    "CUSTOM_DIMENSION_MAX",
    "CUSTOM_DIMENSION_MIN",
    "DEFAULT_ASPECT_RATIO",
    "METADATA_KEYS",
    "UPSCALE_IMAGE_SIZES",
    "ImageOptions",
    "ImageRequest",
]

DEFAULT_ASPECT_RATIO = "1:1"
# The one size the Gemini API refused together with SVG output (HTTP 400). It
# took 4K, though the preview still came back 2048 pixels wide, and a custom
# WIDTHxHEIGHT, whose preview had that size (all verified December 2026).
_SIZES_REFUSED_WITH_SVG = ("8K",)
# A custom WIDTHxHEIGHT image size (nb3 only). Google's docs describe roughly
# 512x512 to 2048x2048, mutually exclusive with aspect_ratio; verified against
# the Gemini API December 2026.
# Leading zeros are dropped; nine digits is far more than any size needs.
_CUSTOM_DIMENSIONS = re.compile(r"0*([0-9]{1,9})x0*([0-9]{1,9})")
CUSTOM_DIMENSION_MIN = 512
CUSTOM_DIMENSION_MAX = 2048
# Sizes an upscale can target; the Gemini API answered HTTP 400 to 1K (verified
# December 2026). 8K needs an input of at least 2K (Google's docs).
UPSCALE_IMAGE_SIZES = ("2K", "4K", "8K")
# The keys ImageRequest.metadata() writes, which gemini-imageinfo shows.
METADATA_KEYS = (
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
)


@dataclass(frozen=True, init=False)
class ImageRequest:
    """Everything one run asks for.

    Building one checks every option against the model's spec and raises
    RequestError (a ValueError) on the first problem. That reads nothing from
    disk and contacts nothing: generate() reads the input files, and raises
    RequestError for one it cannot use.

    Four fields are stored in one form whatever form they were given in:
    inputs as a tuple with each one classified by its name (an ImageFile,
    PdfFile, VideoFile or YouTubeVideo), mask as a Path, and image_size and
    thinking_level in one case ('4K', '1280x720', 'high').

    Attributes:
        prompt: Text description of the image to generate. Required, except
            with upscale, which takes none.
        model: Model alias, a key of MODEL_SPECS. The spec fields named below
            say which models accept an option.
        aspect_ratio: One of spec.aspect_ratios, e.g. '16:9'. Left unset it is
            '1:1', except for a mask edit or upscale, which keep the input's
            shape. Not combinable with a custom WIDTHxHEIGHT image_size.
        inputs: Reference image paths, PDF paths and, with
            spec.supports_video, video paths or YouTube URLs. Each is
            classified by its name. Local videos and PDFs are sent inline.
        number: How many times to send the request; each normally yields one image.
        temperature: Within TEMPERATURE_RANGE.
        output_format: One of OUTPUT_FORMATS to convert each image to, or None
            to save it as the model returned it: a JPEG, or a PNG when
            transparent, with the Content Credentials Google embeds, which a
            conversion loses. 'png' records these options in the file.
            'jpeg' cannot hold transparent output.
        image_size: One of spec.image_sizes, or with
            spec.supports_custom_dimensions a custom 'WIDTHxHEIGHT' in pixels,
            each side from CUSTOM_DIMENSION_MIN to CUSTOM_DIMENSION_MAX. In
            any case.
        thinking_level: One of spec.thinking_levels, in any case.
        google_search: Ground the image in Google Search (spec.supports_search).
        transparent: Ask for a transparent background (spec.supports_transparent).
        svg: Ask for a layered SVG with editable text (spec.supports_svg); each
            image is saved as an .svg plus a flattened raster preview. Not
            combinable with google_search or an image_size of '8K'.
        mask: A binary PNG mask for the first input, the base image
            (spec.supports_mask); only its white area is edited. It must match
            the base image's pixel dimensions, and the base image must be
            opaque. Not combinable with svg.
        upscale: Enlarge every input to image_size, one of UPSCALE_IMAGE_SIZES,
            without changing its content (spec.supports_upscale). Takes no
            prompt, aspect_ratio, google_search, svg, transparent or mask, and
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

    # Written out, not generated, because four parameters accept more forms
    # than their fields store.
    def __init__(
        self,
        prompt: str = "",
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
        fields: dict[str, object] = {
            "prompt": prompt,
            "model": model,
            "aspect_ratio": aspect_ratio,
            "inputs": _classified(inputs),
            "number": number,
            "temperature": temperature,
            "output_format": output_format,
            "image_size": image_size,
            "thinking_level": thinking_level,
            "google_search": google_search,
            "transparent": transparent,
            "svg": svg,
            "mask": mask,
            "upscale": upscale,
        }
        _check_types(fields)
        fields["mask"] = None if mask is None else Path(mask)
        fields["image_size"] = None if image_size is None else _normalised_size(image_size)
        fields["thinking_level"] = None if thinking_level is None else thinking_level.lower()
        # Frozen, so the fields are set the way a generated __init__ sets them.
        for name, value in fields.items():
            object.__setattr__(self, name, value)

        if self.model not in MODEL_SPECS:
            raise RequestError(f"Unknown model '{self.model}'. {_choose_from(MODEL_SPECS)}")
        if self.output_format is not None and self.output_format not in OUTPUT_FORMATS:
            raise RequestError(
                f"Unknown output format '{self.output_format}'. {_choose_from(OUTPUT_FORMATS)}"
            )
        if self.number < 1:
            raise RequestError("number must be at least 1")
        if not self.upscale and not self.prompt.strip():
            raise RequestError("A prompt is required")
        _check_image_size(self)
        _check_aspect_ratio(self)
        _check_thinking_level(self)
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
        """The model as named in error messages."""
        return f"'{self.model}' ({self.model_id})"

    @property
    def custom_dimensions(self) -> tuple[int, int] | None:
        """(width, height) if image_size is a custom WIDTHxHEIGHT value, else None."""
        match = _CUSTOM_DIMENSIONS.fullmatch(self.image_size or "")
        return (int(match[1]), int(match[2])) if match else None

    @property
    def effective_aspect_ratio(self) -> str | None:
        """The aspect ratio to send; None leaves the shape to the API.

        That is the case for custom dimensions, which fix the shape
        themselves, and for a mask edit or upscale that names no ratio and so
        keeps the shape of its input.
        """
        if self.aspect_ratio is not None:
            return self.aspect_ratio
        shape_is_given = self.custom_dimensions is not None or self.mask is not None or self.upscale
        return None if shape_is_given else DEFAULT_ASPECT_RATIO

    @property
    def mask_edit(self) -> tuple[Path, Path] | None:
        """(base image, mask) of a mask edit: the first input and the mask."""
        match self.inputs:
            case (ImageFile(base), *_) if self.mask is not None:
                return base, self.mask
        return None

    def metadata(self) -> dict[str, str]:
        """The options as text, under some of METADATA_KEYS, for embedding in the output."""
        optional = {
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
        }
        return {key: value for key, value in optional.items() if value is not None}


class ImageOptions(TypedDict, total=False):
    """The options of an ImageRequest other than its prompt, as keyword arguments.

    This is what generate_image() takes; ImageRequest documents each one.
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


def _choose_from(choices: Iterable[str]) -> str:
    """The closing sentence of a message about a value that is not one of choices."""
    return f"Choose from: {', '.join(choices)}"


def _classified(inputs: object) -> tuple[Input, ...]:
    """inputs as a tuple, whatever iterable it came in, each one classified."""
    # A lone string is iterable too, as its characters.
    if isinstance(inputs, (str, Path, Input)) or not isinstance(inputs, Iterable):
        raise RequestError("inputs must be a list of paths or URLs, not a single value")
    classified = []
    for ref in inputs:
        if not isinstance(ref, (str, Path, Input)):
            raise RequestError(f"An input must be a path or a URL, not {type(ref).__name__}")
        classified.append(parse_input(ref))
    return tuple(classified)


def _normalised_size(image_size: str) -> str:
    """image_size in the form it is stored and sent in: '4K', but '1280x720'."""
    dimensions = _CUSTOM_DIMENSIONS.fullmatch(image_size.lower())
    if dimensions is None:
        return image_size.upper()
    return f"{int(dimensions[1])}x{int(dimensions[2])}"


def _check_types(given: Mapping[str, object]) -> None:
    """Report a wrongly typed option as a RequestError, not a TypeError from further down.

    given holds every option by name, as it was passed; inputs are checked as
    they are classified.
    """
    optional = ("aspect_ratio", "output_format", "image_size", "thinking_level")
    for name in ("prompt", "model", *optional):
        value = given[name]
        if not isinstance(value, str) and not (value is None and name in optional):
            raise RequestError(f"{name} must be a string, not {type(value).__name__}")
    # bool is an int to isinstance, but True images or a temperature of False are mistakes.
    number, temperature = given["number"], given["temperature"]
    if not isinstance(number, int) or isinstance(number, bool):
        raise RequestError("number must be a whole number")
    if temperature is not None and (
        not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
    ):
        raise RequestError("temperature must be a number")
    for name in ("google_search", "transparent", "svg", "upscale"):
        value = given[name]
        if not isinstance(value, bool):
            raise RequestError(f"{name} must be True or False, not {type(value).__name__}")
    mask = given["mask"]
    if mask is not None and not isinstance(mask, (str, Path)):
        raise RequestError(f"mask must be a path, not {type(mask).__name__}")


def _check_image_size(request: ImageRequest) -> None:
    spec, label, image_size = request.spec, request.label, request.image_size
    if image_size is None:
        return
    dimensions = request.custom_dimensions
    if dimensions is not None:
        if not spec.supports_custom_dimensions:
            raise RequestError(f"Custom dimensions are not supported by {label}")
        if not all(CUSTOM_DIMENSION_MIN <= side <= CUSTOM_DIMENSION_MAX for side in dimensions):
            raise RequestError(
                f"Custom dimension '{image_size}' is out of range: each side must be "
                f"between {CUSTOM_DIMENSION_MIN} and {CUSTOM_DIMENSION_MAX} pixels"
            )
        return
    if image_size not in spec.image_sizes:
        custom = ", or WIDTHxHEIGHT in pixels" if spec.supports_custom_dimensions else ""
        raise RequestError(
            f"Image size '{image_size}' is not supported by {label}. "
            f"{_choose_from(spec.image_sizes)}{custom}"
        )


def _check_aspect_ratio(request: ImageRequest) -> None:
    aspect_ratio = request.aspect_ratio
    if aspect_ratio is None:
        return
    if request.custom_dimensions is not None:
        raise RequestError("Custom dimensions cannot be combined with an aspect ratio")
    if aspect_ratio not in request.spec.aspect_ratios:
        raise RequestError(
            f"Aspect ratio '{aspect_ratio}' is not supported by {request.label}. "
            f"{_choose_from(request.spec.aspect_ratios)}"
        )


def _check_thinking_level(request: ImageRequest) -> None:
    thinking_level = request.thinking_level
    if thinking_level is None:
        return
    if thinking_level not in request.spec.thinking_levels:
        raise RequestError(
            f"Thinking level '{thinking_level}' is not supported by {request.label}. "
            f"{_choose_from(request.spec.thinking_levels)}"
        )


def _check_search(request: ImageRequest) -> None:
    if request.google_search and not request.spec.supports_search:
        raise RequestError(f"Google Search grounding is not supported by {request.label}")


def _check_svg(request: ImageRequest) -> None:
    if not request.svg:
        return
    if not request.spec.supports_svg:
        raise RequestError(f"SVG output is not supported by {request.label}")
    # The Gemini API answered HTTP 400 to the pair (verified December 2026).
    if request.google_search:
        raise RequestError("SVG output cannot be combined with Google Search grounding")
    if request.image_size in _SIZES_REFUSED_WITH_SVG:
        raise RequestError(f"Image size '{request.image_size}' is not supported with SVG output")


def _check_transparent(request: ImageRequest) -> None:
    if not request.transparent:
        return
    if not request.spec.supports_transparent:
        raise RequestError(f"Transparent backgrounds are not supported by {request.label}")
    if request.output_format is not None and not stores_alpha(request.output_format):
        raise RequestError(
            f"{request.output_format.upper()} output cannot be combined with a transparent "
            "background: the format cannot store an alpha channel"
        )


def _check_inputs(request: ImageRequest) -> None:
    has_video = any(isinstance(item, (VideoFile, YouTubeVideo)) for item in request.inputs)
    if has_video and not request.spec.supports_video:
        raise RequestError(f"Video inputs are not supported by {request.label}")


def _check_mask(request: ImageRequest) -> None:
    if request.mask is None:
        return
    if not request.spec.supports_mask:
        raise RequestError(f"Mask editing is not supported by {request.label}")
    if request.upscale:
        raise RequestError("Mask editing cannot be combined with upscaling")
    if request.svg:
        raise RequestError("Mask editing cannot be combined with SVG output")
    if request.mask_edit is None:
        raise RequestError("Mask editing needs an image, the one to edit, as the first input")


def _check_upscale(request: ImageRequest) -> None:
    if not request.upscale:
        return
    if not request.spec.supports_upscale:
        raise RequestError(f"Upscaling is not supported by {request.label}")
    if request.prompt.strip():
        raise RequestError("Upscaling takes no prompt: it enlarges the inputs unchanged")
    inputs = request.inputs
    if not inputs or not all(isinstance(item, ImageFile) for item in inputs):
        raise RequestError("Upscaling needs one or more image inputs")
    if request.image_size is None:
        raise RequestError(f"Upscaling needs an image size. {_choose_from(UPSCALE_IMAGE_SIZES)}")
    if request.image_size not in UPSCALE_IMAGE_SIZES:
        raise RequestError(
            f"Image size '{request.image_size}' is not supported for upscaling. "
            f"{_choose_from(UPSCALE_IMAGE_SIZES)}"
        )
    if request.aspect_ratio is not None:
        raise RequestError("Upscaling cannot be combined with an aspect ratio")
    if request.google_search:
        raise RequestError("Upscaling cannot be combined with Google Search grounding")
    if request.svg:
        raise RequestError("Upscaling cannot be combined with SVG output")
    if request.transparent:
        raise RequestError(
            "Upscaling cannot be combined with a transparent background: "
            "the output keeps the input's background"
        )
    if request.number != 1:
        raise RequestError("Upscaling returns one image per input; number must be 1")


def _check_temperature(request: ImageRequest) -> None:
    if request.temperature is None:
        return
    lo, hi = TEMPERATURE_RANGE
    if not (lo <= request.temperature <= hi):
        raise RequestError(f"Temperature must be between {lo} and {hi}")
