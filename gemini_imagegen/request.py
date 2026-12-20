"""The image request: every option of one run, checked against MODEL_SPECS."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypedDict, Unpack

from .errors import RequestError
from .formats import OUTPUT_FORMATS, stores_alpha
from .inputs import ImageFile, Input, VideoFile, YouTubeVideo, parse_input
from .models import DEFAULT_MODEL, MODEL_SPECS, TEMPERATURE_RANGE, ModelSpec

__all__ = [
    "CUSTOM_DIMENSION_MAX",
    "CUSTOM_DIMENSION_MIN",
    "DEFAULT_ASPECT_RATIO",
    "METADATA_KEYS",
    "RECORD_KEYS",
    "UPSCALE_IMAGE_SIZES",
    "ImageOptions",
    "ImageRequest",
    "custom_dimensions_of",
    "options_from_record",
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
# The keys of ImageRequest.record(): those, and what a PNG's text leaves out.
RECORD_KEYS = (*METADATA_KEYS, "inputs", "mask")


class ImageOptions(TypedDict, total=False):
    """The options of an ImageRequest other than its prompt, as keyword arguments.

    This is what ImageRequest and generate_image() take; ImageRequest
    documents each one. Each is a field of ImageRequest too, where its default
    is; inputs and mask are accepted in more forms than their fields store.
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
    """Everything one run asks for.

    Building one checks every option against the model's spec and raises
    RequestError (a ValueError) on the first problem. That reads nothing from
    disk and contacts nothing: generate() reads the input files, and raises
    RequestError for one it cannot use.

    Everything but the prompt is given by keyword (see ImageOptions); one
    that is not a field is a RequestError.

    Some fields are stored in one form whatever form they were given in:
    inputs as a tuple with each one classified by its name (an ImageFile,
    PdfFile, VideoFile or YouTubeVideo), mask as a Path, and model,
    output_format, image_size and thinking_level in one case ('nb3', 'png',
    '4K', '1280x720', 'high').

    Attributes:
        prompt: Text description of the image to generate. Required, except
            with upscale, which takes none.
        model: Model alias, a key of MODEL_SPECS, in any case. The spec fields
            named below say which models accept an option.
        aspect_ratio: One of spec.aspect_ratios, e.g. '16:9'. Left unset it is
            '1:1', except for a mask edit or upscale, which keep the input's
            shape. Not combinable with a custom WIDTHxHEIGHT image_size.
        inputs: Reference image paths, PDF paths and, with
            spec.supports_video, video paths or YouTube URLs. Each is
            classified by its name. Local videos and PDFs are sent inline.
        number: How many times to send the request; each normally yields one image.
        temperature: Within TEMPERATURE_RANGE.
        output_format: One of OUTPUT_FORMATS, in any case, to convert each image to, or None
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

    prompt: str = ""
    model: str = DEFAULT_MODEL
    aspect_ratio: str | None = None
    inputs: tuple[Input, ...] = ()
    number: int = 1
    temperature: float | None = None
    output_format: str | None = None
    image_size: str | None = None
    thinking_level: str | None = None
    google_search: bool = False
    transparent: bool = False
    svg: bool = False
    mask: Path | None = None
    upscale: bool = False

    # Written out, not generated, because some options are accepted in more
    # forms than their fields store. The fields above give the defaults.
    def __init__(self, prompt: str = "", **options: Unpack[ImageOptions]) -> None:
        known = ImageOptions.__annotations__
        unknown = sorted(options.keys() - known.keys())
        if unknown:
            raise RequestError(f"Unknown option '{unknown[0]}'. {_choose_from(known)}")
        given: dict[str, object] = {field.name: field.default for field in fields(self)}
        given |= {"prompt": prompt, **options}
        given["inputs"] = _classified(given["inputs"])
        _check_types(given)
        stored = dict(given)
        for name in ("model", "output_format", "thinking_level"):
            stored[name] = _in_lower_case(given[name])
        stored["image_size"] = _normalised_size(given["image_size"])
        stored["mask"] = None if given["mask"] is None else Path(str(given["mask"]))
        # Frozen, so the fields are set the way a generated __init__ sets them.
        for name, value in stored.items():
            object.__setattr__(self, name, value)

        # A message quotes a value as it was given, not as it is stored.
        if self.model not in MODEL_SPECS:
            raise RequestError(f"Unknown model '{given['model']}'. {_choose_from(MODEL_SPECS)}")
        if self.output_format is not None and self.output_format not in OUTPUT_FORMATS:
            raise RequestError(
                f"Unknown output format '{given['output_format']}'. {_choose_from(OUTPUT_FORMATS)}"
            )
        if self.number < 1:
            raise RequestError("number must be at least 1")
        if not self.upscale and not self.prompt.strip():
            raise RequestError("A prompt is required")
        _check_image_size(self, given["image_size"])
        _check_aspect_ratio(self)
        _check_thinking_level(self, given["thinking_level"])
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
        return custom_dimensions_of(self.image_size or "")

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

    def record(self) -> dict[str, object]:
        """metadata() and, by name, the inputs and the mask: what a sidecar file holds.

        Its keys are among RECORD_KEYS; options_from_record() turns it back
        into the options of a request.
        """
        record: dict[str, object] = dict(self.metadata())
        if self.inputs:
            record["inputs"] = [
                item.url if isinstance(item, YouTubeVideo) else str(item.path)
                for item in self.inputs
            ]
        if self.mask is not None:
            record["mask"] = str(self.mask)
        return record


def custom_dimensions_of(image_size: str) -> tuple[int, int] | None:
    """(width, height) if image_size is a custom WIDTHxHEIGHT value, in any case, else None."""
    match = _CUSTOM_DIMENSIONS.fullmatch(image_size.lower())
    return (int(match[1]), int(match[2])) if match else None


# The options a record states as a word under a key of its own.
_RECORDED_FLAGS = {
    "google_search": ("google_search", "true"),
    "transparent": ("background", "transparent"),
    "svg": ("svg_preview", "true"),
    "upscale": ("upscale", "true"),
}


def options_from_record(record: Mapping[str, object]) -> dict[str, object]:
    """The options, prompt included, of the request that record was made from.

    record is what ImageRequest.record() gave, or metadata() as a PNG holds
    it, which names neither inputs nor mask. What it does not say is left
    out, for the defaults to fill; number and output_format are never
    recorded. The values are passed on as they are for ImageRequest to check,
    but a model is named by its alias if it still has one.

    Raises RequestError if the temperature is not a number.
    """
    options = {
        key: record[key]
        for key in ("prompt", "aspect_ratio", "image_size", "thinking_level", "inputs", "mask")
        if key in record
    }
    # What is recorded is the ratio that was sent, so the default may be one
    # nobody asked for. Leaving it out asks for the same image, except of a
    # mask edit or an upscale, which keep their input's shape without one.
    keeps_shape = any(key in record for key in ("mask", "mask_edit", "upscale"))
    if options.get("aspect_ratio") == DEFAULT_ASPECT_RATIO and not keeps_shape:
        del options["aspect_ratio"]
    if "model" in record:
        aliases = {spec.model_id: alias for alias, spec in MODEL_SPECS.items()}
        options["model"] = aliases.get(str(record["model"]), record["model"])
    if "temperature" in record:
        try:
            options["temperature"] = float(str(record["temperature"]))
        except ValueError as e:
            raise RequestError(
                f"The recorded temperature is not a number: '{record['temperature']}'"
            ) from e
    for option, (key, word) in _RECORDED_FLAGS.items():
        if record.get(key) == word:
            options[option] = True
    return options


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


def _in_lower_case(value: object) -> object:
    return value.lower() if isinstance(value, str) else value


def _normalised_size(image_size: object) -> object:
    """image_size in the form it is stored and sent in: '4K', but '1280x720'."""
    if not isinstance(image_size, str):
        return image_size
    dimensions = _CUSTOM_DIMENSIONS.fullmatch(image_size.lower())
    if dimensions is None:
        return image_size.upper()
    return f"{int(dimensions[1])}x{int(dimensions[2])}"


def _check_types(given: Mapping[str, object]) -> None:
    """Report a wrongly typed option as a RequestError, not a TypeError from further down.

    given holds every option by name, as it was passed; inputs were checked
    as they were classified.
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


def _check_image_size(request: ImageRequest, given: object) -> None:
    """given is the size as it was passed, for the messages to quote."""
    spec, label, image_size = request.spec, request.label, request.image_size
    if image_size is None:
        return
    dimensions = request.custom_dimensions
    if dimensions is not None:
        if not spec.supports_custom_dimensions:
            raise RequestError(f"Custom dimensions are not supported by {label}")
        if not all(CUSTOM_DIMENSION_MIN <= side <= CUSTOM_DIMENSION_MAX for side in dimensions):
            raise RequestError(
                f"Custom dimension '{given}' is out of range: each side must be "
                f"between {CUSTOM_DIMENSION_MIN} and {CUSTOM_DIMENSION_MAX} pixels"
            )
        return
    if image_size not in spec.image_sizes:
        custom = ", or WIDTHxHEIGHT in pixels" if spec.supports_custom_dimensions else ""
        raise RequestError(
            f"Image size '{given}' is not supported by {label}. "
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


def _check_thinking_level(request: ImageRequest, given: object) -> None:
    thinking_level = request.thinking_level
    if thinking_level is None:
        return
    if thinking_level not in request.spec.thinking_levels:
        raise RequestError(
            f"Thinking level '{given}' is not supported by {request.label}. "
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
