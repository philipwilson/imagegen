"""The image request: every option of one run, checked against MODEL_SPECS."""

import mimetypes
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Literal

from PIL import Image, ImageOps

from .errors import RequestError
from .models import DEFAULT_MODEL, MODEL_SPECS, TEMPERATURE_RANGE, ModelSpec
from .output import DEFAULT_OUTPUT_FORMAT, OUTPUT_FORMATS

DEFAULT_ASPECT_RATIO = "1:1"
# Sizes accepted together with SVG output; larger sizes only upsample the preview.
SVG_IMAGE_SIZES = ("1K", "2K")
# A custom WIDTHxHEIGHT image size (nb3 only). Google's docs describe roughly
# 512x512 to 2048x2048, mutually exclusive with aspect_ratio; verified against
# the Gemini API December 2026.
_CUSTOM_DIMENSIONS = re.compile(r"(\d+)x(\d+)")
CUSTOM_DIMENSION_MIN = 512
CUSTOM_DIMENSION_MAX = 2048
# Sizes an upscale can target. 8K needs an input of at least 2K (Google's docs).
UPSCALE_IMAGE_SIZES = ("2K", "4K", "8K")
# A video is a local file or a YouTube URL (any youtube.com or youtu.be
# address; the API decides which it can read); other URLs are not fetched.
# Local videos and PDFs are sent inline. No size limit is enforced here:
# inline videos up to 210 MB were accepted by the Gemini API (verified
# December 2026).
_YOUTUBE_URL = re.compile(r"https?://([a-z0-9-]+\.)*(youtube\.com|youtu\.be)/\S+", re.IGNORECASE)
PDF_MIME_TYPE = "application/pdf"
# What Pillow raises for a file it cannot open as an image.
_UNREADABLE_IMAGE = (OSError, Image.DecompressionBombError)

InputKind = Literal["image", "video", "pdf"]
_KIND_NOUNS: dict[InputKind, str] = {"image": "Image", "video": "Video", "pdf": "PDF"}


@dataclass(frozen=True)
class LocalFile:
    """An input file, classified by its name.

    mime_type is what the name says, None if it says nothing (the file is
    then taken for an image, and Pillow decides when it is opened).
    """

    path: Path
    kind: InputKind
    mime_type: str | None


@dataclass(frozen=True)
class YouTubeVideo:
    """A video the API fetches itself from a YouTube URL."""

    url: str
    kind: ClassVar[InputKind] = "video"
    mime_type: ClassVar[str] = "video/mp4"


Input = LocalFile | YouTubeVideo


def parse_input(ref: Path | str) -> Input:
    """Classify one input by its name alone; raise RequestError if it cannot be sent."""
    if isinstance(ref, str) and ref.lower().startswith(("http://", "https://")):
        if not _YOUTUBE_URL.fullmatch(ref):
            raise RequestError(
                f"Unsupported URL input: {ref}. Only YouTube URLs are accepted; "
                "download other files and pass the local path"
            )
        return YouTubeVideo(ref)
    path = Path(ref)
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type == PDF_MIME_TYPE:
        return LocalFile(path, "pdf", mime_type)
    family = mime_type.split("/")[0] if mime_type else "image"
    if family == "video":
        return LocalFile(path, "video", mime_type)
    if family == "image":
        return LocalFile(path, "image", mime_type)
    raise RequestError(
        f"Unsupported input type {mime_type}: {path}. Inputs are images, PDFs and videos"
    )


def parse_custom_dimensions(image_size: str | None) -> tuple[int, int] | None:
    """(width, height) if image_size is a custom WIDTHxHEIGHT value, else None."""
    match = _CUSTOM_DIMENSIONS.fullmatch(image_size) if image_size else None
    return (int(match[1]), int(match[2])) if match else None


@dataclass(frozen=True)
class ImageRequest:
    """Everything one run asks for.

    Building one checks every option against the model's spec and raises
    RequestError (a ValueError) on the first problem, so a request that
    exists can be sent. That reads nothing from disk and contacts nothing;
    check_files() covers the input files themselves.

    Attributes:
        prompt: Text description of the image to generate (empty with upscale).
        model: Model alias, a key of MODEL_SPECS. The spec fields named below
            say which models accept an option.
        aspect_ratio: One of spec.aspect_ratios, e.g. '16:9'. Left unset it is
            '1:1', except for a mask edit or upscale, which keep the input's
            shape. Not combinable with a custom WIDTHxHEIGHT image_size.
        inputs: At most spec.max_inputs of: reference image paths, PDF paths
            and, with spec.supports_video, video paths or YouTube URLs. Each
            is classified by its name. Local videos and PDFs are sent inline.
        number: How many times to send the request; each normally yields one image.
        temperature: Within TEMPERATURE_RANGE, with spec.supports_temperature.
        output_format: One of OUTPUT_FORMATS. 'jpeg' cannot hold transparent output.
        image_size: One of spec.image_sizes, or with
            spec.supports_custom_dimensions a custom 'WIDTHxHEIGHT' in pixels.
        thinking_level: One of spec.thinking_levels, in any case.
        google_search: Ground the image in Google Search (spec.supports_search).
        transparent: Ask for a transparent background (spec.supports_transparent).
        svg: Ask for a layered SVG with editable text (spec.supports_svg); each
            image is saved as an .svg plus a flattened raster preview. Not
            combinable with google_search; image_size is limited to SVG_IMAGE_SIZES.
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
    model: str = DEFAULT_MODEL
    aspect_ratio: str | None = None
    inputs: Sequence[Path | str] = ()
    number: int = 1
    temperature: float | None = None
    output_format: str = DEFAULT_OUTPUT_FORMAT
    image_size: str | None = None
    thinking_level: str | None = None
    google_search: bool = False
    transparent: bool = False
    svg: bool = False
    mask: Path | str | None = None
    upscale: bool = False

    def __post_init__(self) -> None:
        _check_types(self)
        # Frozen, so the two normalised fields are set the way dataclasses do it.
        object.__setattr__(self, "inputs", tuple(self.inputs))
        if self.thinking_level is not None:
            object.__setattr__(self, "thinking_level", self.thinking_level.lower())

        if self.model not in MODEL_SPECS:
            raise RequestError(f"Unknown model '{self.model}'. Choose from: {list(MODEL_SPECS)}")
        if self.output_format not in OUTPUT_FORMATS:
            raise RequestError(
                f"Unknown output format '{self.output_format}'. Choose from: {OUTPUT_FORMATS}"
            )
        if self.number < 1:
            raise RequestError("number must be at least 1")
        if not self.upscale and not (self.prompt and self.prompt.strip()):
            raise RequestError("A prompt is required")
        _check_image_size(self)
        _check_aspect_ratio(self)
        _check_thinking_level(self)
        _check_output_options(self)
        _check_inputs(self)
        if self.mask is not None:
            _check_mask_options(self)
        if self.upscale:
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

    @cached_property
    def parsed_inputs(self) -> tuple[Input, ...]:
        """inputs, each classified once."""
        return tuple(parse_input(ref) for ref in self.inputs)

    @property
    def custom_dimensions(self) -> tuple[int, int] | None:
        """(width, height) if image_size is a custom WIDTHxHEIGHT value, else None."""
        return parse_custom_dimensions(self.image_size)

    @property
    def effective_aspect_ratio(self) -> str | None:
        """The aspect ratio to send; None leaves the shape to the API.

        That is the case for custom dimensions, which fix the shape
        themselves, and for a mask edit or upscale that names no ratio and so
        keeps the shape of its input.
        """
        if self.aspect_ratio is not None or self.custom_dimensions is not None:
            return self.aspect_ratio
        if self.mask is not None or self.upscale:
            return None
        return DEFAULT_ASPECT_RATIO

    @property
    def mask_edit(self) -> tuple[Path, Path] | None:
        """(base image, mask) of a mask edit: the first input and the mask."""
        if self.mask is None:
            return None
        base = self.parsed_inputs[0]
        assert isinstance(base, LocalFile)  # checked when the request was built
        return base.path, Path(self.mask)

    def metadata(self) -> dict[str, str]:
        """The options as text, for embedding in the output (read back by gemini-imageinfo)."""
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

    def check_files(self) -> None:
        """Check the inputs on disk; raise RequestError on the first problem.

        Every local input must be a file, every image must be one Pillow can
        open, and a mask must fit its base image.
        """
        for item in self.parsed_inputs:
            if isinstance(item, LocalFile):
                _check_input_file(item)
        if self.mask_edit is not None:
            _check_mask_files(*self.mask_edit)


def _check_types(request: ImageRequest) -> None:
    """Report a wrongly typed option as a RequestError, not a TypeError from further down."""
    texts = {
        "prompt": request.prompt,
        "model": request.model,
        "aspect_ratio": request.aspect_ratio,
        "output_format": request.output_format,
        "image_size": request.image_size,
        "thinking_level": request.thinking_level,
    }
    for name, value in texts.items():
        if value is not None and not isinstance(value, str):
            raise RequestError(f"{name} must be a string, not {type(value).__name__}")
    # bool is an int to isinstance, but True images or a temperature of False are mistakes.
    if not isinstance(request.number, int) or isinstance(request.number, bool):
        raise RequestError("number must be a whole number")
    temperature = request.temperature
    if temperature is not None and (
        not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
    ):
        raise RequestError("temperature must be a number")
    refs = request.inputs
    # A lone string is a sequence too, of its characters.
    if isinstance(refs, (str, Path)) or not isinstance(refs, Iterable):
        raise RequestError("inputs must be a list of paths or URLs, not a single value")
    if not isinstance(refs, Sequence):
        raise RequestError("inputs must be a list or tuple, so that it can be read twice")
    for ref in (*refs, request.mask):
        if ref is not None and not isinstance(ref, (str, Path)):
            raise RequestError(f"An input must be a path or a URL, not {type(ref).__name__}")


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
    if not spec.image_sizes:
        raise RequestError(f"Image sizes are not supported by {label}")
    if image_size not in spec.image_sizes:
        raise RequestError(
            f"Image size '{image_size}' is not supported by {label}. "
            f"Choose from: {list(spec.image_sizes)}"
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
            f"Choose from: {list(request.spec.aspect_ratios)}"
        )


def _check_thinking_level(request: ImageRequest) -> None:
    thinking_level = request.thinking_level
    if thinking_level is None:
        return
    if not request.spec.thinking_levels:
        raise RequestError(f"Thinking levels are not supported by {request.label}")
    if thinking_level not in request.spec.thinking_levels:
        raise RequestError(
            f"Thinking level '{thinking_level}' is not supported by {request.label}. "
            f"Choose from: {list(request.spec.thinking_levels)}"
        )


def _check_output_options(request: ImageRequest) -> None:
    spec, label = request.spec, request.label
    if request.google_search and not spec.supports_search:
        raise RequestError(f"Google Search grounding is not supported by {label}")

    if request.transparent and not spec.supports_transparent:
        raise RequestError(f"Transparent backgrounds are not supported by {label}")

    if request.svg:
        if not spec.supports_svg:
            raise RequestError(f"SVG output is not supported by {label}")
        if request.google_search:
            raise RequestError("SVG output cannot be combined with Google Search grounding")
        if request.image_size is not None and request.image_size not in SVG_IMAGE_SIZES:
            raise RequestError(
                f"Image size '{request.image_size}' is not supported with SVG output. "
                f"Choose from: {list(SVG_IMAGE_SIZES)}"
            )

    if request.output_format == "jpeg" and request.transparent:
        raise RequestError(
            "JPEG output cannot be combined with a transparent background: "
            "JPEG cannot store an alpha channel"
        )


def _check_inputs(request: ImageRequest) -> None:
    spec, label, inputs = request.spec, request.label, request.parsed_inputs
    if not inputs:
        return
    if not spec.max_inputs:
        raise RequestError(f"Inputs are not supported by {label}")
    if len(inputs) > spec.max_inputs:
        raise RequestError(f"{label} accepts at most {spec.max_inputs} inputs")
    if not spec.supports_video and any(item.kind == "video" for item in inputs):
        raise RequestError(f"Video inputs are not supported by {label}")


def _check_mask_options(request: ImageRequest) -> None:
    if not request.spec.supports_mask:
        raise RequestError(f"Mask editing is not supported by {request.label}")
    if request.upscale:
        raise RequestError("Mask editing cannot be combined with upscaling")
    if request.svg:
        raise RequestError("Mask editing cannot be combined with SVG output")
    first = request.parsed_inputs[0] if request.parsed_inputs else None
    if not isinstance(first, LocalFile) or first.kind != "image":
        raise RequestError("Mask editing needs an image, the one to edit, as the first input")


def _check_upscale(request: ImageRequest) -> None:
    if not request.spec.supports_upscale:
        raise RequestError(f"Upscaling is not supported by {request.label}")
    if request.prompt and request.prompt.strip():
        raise RequestError("Upscaling takes no prompt: it enlarges the inputs unchanged")
    inputs = request.parsed_inputs
    if not inputs or any(item.kind != "image" for item in inputs):
        raise RequestError("Upscaling needs one or more image inputs")
    if request.image_size not in UPSCALE_IMAGE_SIZES:
        raise RequestError(f"Upscaling needs an image size, one of: {list(UPSCALE_IMAGE_SIZES)}")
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
    if not request.spec.supports_temperature:
        raise RequestError(f"Temperature is not supported by {request.label}")
    lo, hi = TEMPERATURE_RANGE
    if not (lo <= request.temperature <= hi):
        raise RequestError(f"Temperature must be between {lo} and {hi}")


def _check_input_file(item: LocalFile) -> None:
    if not item.path.is_file():
        raise RequestError(f"{_KIND_NOUNS[item.kind]} not found: {item.path}")
    if item.kind == "image":
        try:
            with Image.open(item.path):
                pass
        except _UNREADABLE_IMAGE as e:
            raise RequestError(f"Cannot read image {item.path}: {e}") from e


def _extrema(band: Image.Image) -> tuple[float, float]:
    """(lowest, highest) pixel value of a single-band image."""
    lowest, highest = band.getextrema()
    # Pillow returns a pair per band; with one band, the pair itself.
    assert isinstance(lowest, (int, float))
    assert isinstance(highest, (int, float))
    return lowest, highest


def _check_mask_files(base_path: Path, mask_path: Path) -> None:
    """Check the rules the API enforces on the two images of a binary mask edit."""
    if not mask_path.is_file():
        raise RequestError(f"Mask not found: {mask_path}")
    try:
        with Image.open(mask_path) as mask_image:
            mask_format = mask_image.format
            mask_size = mask_image.size
            _, brightest = _extrema(mask_image.convert("L"))
        with Image.open(base_path) as base_image:
            # The API compares against the base image as displayed.
            base_size = ImageOps.exif_transpose(base_image).size
            has_alpha = "A" in base_image.getbands() or "transparency" in base_image.info
            base_transparent = has_alpha and (
                _extrema(base_image.convert("RGBA").getchannel("A"))[0] < 255
            )
    except _UNREADABLE_IMAGE as e:
        raise RequestError(f"Cannot read image for mask edit: {e}") from e
    if base_transparent:
        raise RequestError(
            "The base image has transparent pixels, which mask editing does not accept: "
            f"{base_path}"
        )
    if mask_format != "PNG":
        raise RequestError(f"The mask must be a PNG file, got {mask_format}: {mask_path}")
    if mask_size != base_size:
        raise RequestError(
            f"The mask is {mask_size[0]}x{mask_size[1]} but the base image is "
            f"{base_size[0]}x{base_size[1]}; they must match exactly"
        )
    if brightest <= 127:
        raise RequestError("The mask has no white pixels; white marks the area to edit")
