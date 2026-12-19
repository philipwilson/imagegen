"""The image request: every option of one run, validated against MODEL_SPECS."""

import mimetypes
import re
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageOps

from .models import DEFAULT_MODEL, MODEL_SPECS, TEMPERATURE_RANGE, ModelSpec
from .output import OUTPUT_FORMATS

# Sizes accepted together with SVG output; larger sizes only upsample the preview.
SVG_IMAGE_SIZES = ('1K', '2K')
# Custom WIDTHxHEIGHT --image-size values (nb3 only). Google's docs describe
# roughly 512x512 to 2048x2048, mutually exclusive with aspect_ratio; verified
# against the Gemini API December 2026.
CUSTOM_DIMENSION_PATTERN = re.compile(r'(\d+)x(\d+)')
CUSTOM_DIMENSION_MIN = 512
CUSTOM_DIMENSION_MAX = 2048
# Sizes --upscale can target. 8K needs an input of at least 2K (Google's docs).
UPSCALE_IMAGE_SIZES = ('2K', '4K', '8K')
# Video and PDF inputs passed with -i. A video is a local file or a YouTube
# URL (any youtube.com or youtu.be address; the API decides which it can
# read); other URLs are not fetched. Local videos and PDFs are sent inline.
# No size limit is enforced here: inline videos up to 210 MB were accepted by
# the Gemini API (verified December 2026).
YOUTUBE_URL_PATTERN = re.compile(
    r'https?://([a-z0-9-]+\.)*(youtube\.com|youtu\.be)/\S+', re.IGNORECASE
)
PDF_MIME_TYPE = 'application/pdf'


def is_url(ref) -> bool:
    return isinstance(ref, str) and ref.lower().startswith(('http://', 'https://'))


def input_kind(ref) -> tuple[str, str | None]:
    """Classify a -i input as ('image' | 'video' | 'pdf', MIME type or None)."""
    if is_url(ref):
        if not YOUTUBE_URL_PATTERN.fullmatch(ref):
            raise ValueError(
                f"Unsupported URL input: {ref}. Only YouTube URLs are accepted; "
                "download other files and pass the local path"
            )
        return 'video', 'video/mp4'
    mime_type, _ = mimetypes.guess_type(str(ref))
    if mime_type == PDF_MIME_TYPE:
        return 'pdf', mime_type
    if mime_type and mime_type.startswith('video/'):
        return 'video', mime_type
    return 'image', None


def _check_mask_files(base_path: Path, mask_path: Path) -> None:
    """Check the rules the API enforces on the two images of a binary mask edit."""
    if not mask_path.exists():
        raise ValueError(f"Mask not found: {mask_path}")
    try:
        with Image.open(mask_path) as mask_image:
            mask_format = mask_image.format
            mask_size = mask_image.size
            brightest = mask_image.convert('L').getextrema()[1]
        with Image.open(base_path) as base_image:
            # The API compares against the base image as displayed.
            base_size = ImageOps.exif_transpose(base_image).size
            has_alpha = 'A' in base_image.getbands() or 'transparency' in base_image.info
            base_transparent = (
                has_alpha and base_image.convert('RGBA').getchannel('A').getextrema()[0] < 255
            )
    except OSError as e:
        raise ValueError(f"Cannot read image for mask edit: {e}") from e
    if base_transparent:
        raise ValueError(
            f"The base image has transparent pixels, which mask editing does not accept: {base_path}"
        )
    if mask_format != 'PNG':
        raise ValueError(f"The mask must be a PNG file, got {mask_format}: {mask_path}")
    if mask_size != base_size:
        raise ValueError(
            f"The mask is {mask_size[0]}x{mask_size[1]} but the base image is "
            f"{base_size[0]}x{base_size[1]}; they must match exactly"
        )
    if brightest <= 127:
        raise ValueError("The mask has no white pixels; white marks the area to edit")


@dataclass(frozen=True)
class ImageRequest:
    """Everything one run asks for.

    Build it, then call validated() (the options, against the model's spec)
    and check_files() (the inputs on disk). images may be given as any
    sequence and mask as a str; both are normalised on construction.
    """

    prompt: str
    model: str = DEFAULT_MODEL
    aspect_ratio: str | None = None
    images: tuple[Path | str, ...] = ()
    number: int = 1
    temperature: float | None = None
    output_format: str = 'png'
    image_size: str | None = None
    thinking_level: str | None = None
    google_search: bool = False
    transparent: bool = False
    svg: bool = False
    mask: Path | None = None
    upscale: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, 'images', tuple(self.images or ()))
        if self.mask is not None:
            object.__setattr__(self, 'mask', Path(self.mask))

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

    def validated(self) -> 'ImageRequest':
        """Check every option against the model's spec; raise ValueError on the first problem.

        Returns the request to send: aspect_ratio defaulted to '1:1' where
        one applies, and thinking_level lower-cased. Reads nothing from disk
        and contacts nothing; check_files() covers the inputs themselves.
        """
        if self.model not in MODEL_SPECS:
            raise ValueError(f"Unknown model '{self.model}'. Choose from: {list(MODEL_SPECS)}")
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(f"Invalid output format. Choose from: {OUTPUT_FORMATS}")
        if self.number < 1:
            raise ValueError("Number of images must be at least 1")

        request = replace(
            self,
            aspect_ratio=_checked_aspect_ratio(self, _checked_custom_dimensions(self)),
            thinking_level=_checked_thinking_level(self),
        )
        _check_output_options(request)
        input_kinds = _checked_input_kinds(request)
        if request.mask is not None:
            _check_mask_options(request, input_kinds)
        if request.upscale:
            _check_upscale(request, input_kinds)
        _check_temperature(request)
        return request

    def check_files(self) -> None:
        """Check the inputs on disk; raise ValueError on the first problem.

        Every local input must exist, and a mask must fit its base image.
        Call on a validated request, before creating a client.
        """
        for ref in self.images:
            if is_url(ref):
                continue
            if not Path(ref).exists():
                noun = {'image': 'Image', 'video': 'Video', 'pdf': 'PDF'}[input_kind(ref)[0]]
                raise ValueError(f"{noun} not found: {ref}")
        if self.mask is not None:
            _check_mask_files(Path(self.images[0]), self.mask)


def _checked_custom_dimensions(request: ImageRequest) -> bool:
    """Validate image_size; True when it is a custom WIDTHxHEIGHT value."""
    spec, label, image_size = request.spec, request.label, request.image_size
    if image_size is None:
        return False
    dimensions = CUSTOM_DIMENSION_PATTERN.fullmatch(image_size)
    if dimensions:
        if not spec.supports_custom_dimensions:
            raise ValueError(f"Custom dimensions are not supported by {label}")
        width, height = int(dimensions[1]), int(dimensions[2])
        if not (CUSTOM_DIMENSION_MIN <= width <= CUSTOM_DIMENSION_MAX) or not (
            CUSTOM_DIMENSION_MIN <= height <= CUSTOM_DIMENSION_MAX
        ):
            raise ValueError(
                f"Custom dimension '{image_size}' is out of range: each side must be "
                f"between {CUSTOM_DIMENSION_MIN} and {CUSTOM_DIMENSION_MAX} pixels"
            )
        return True
    if not spec.image_sizes:
        raise ValueError(f"--image-size is not supported by {label}")
    if image_size not in spec.image_sizes:
        raise ValueError(
            f"Image size '{image_size}' is not supported by {label}. "
            f"Choose from: {list(spec.image_sizes)}"
        )
    return False


def _checked_aspect_ratio(request: ImageRequest, custom_dimensions: bool) -> str | None:
    """Validate aspect_ratio and return the value to send (None: leave unset)."""
    aspect_ratio = request.aspect_ratio
    if custom_dimensions:
        if aspect_ratio is not None:
            raise ValueError(
                "Custom --image-size dimensions cannot be combined with --aspect"
            )
        return None
    # A mask edit or upscale keeps the input's shape unless told otherwise.
    if aspect_ratio is None and request.mask is None and not request.upscale:
        aspect_ratio = '1:1'
    if aspect_ratio is not None and aspect_ratio not in request.spec.aspect_ratios:
        raise ValueError(
            f"Aspect ratio '{aspect_ratio}' is not supported by {request.label}. "
            f"Choose from: {list(request.spec.aspect_ratios)}"
        )
    return aspect_ratio


def _checked_thinking_level(request: ImageRequest) -> str | None:
    """Validate thinking_level and return it lower-cased."""
    if request.thinking_level is None:
        return None
    thinking_level = request.thinking_level.lower()
    if not request.spec.thinking_levels:
        raise ValueError(f"--thinking is not supported by {request.label}")
    if thinking_level not in request.spec.thinking_levels:
        raise ValueError(
            f"Thinking level '{thinking_level}' is not supported by {request.label}. "
            f"Choose from: {list(request.spec.thinking_levels)}"
        )
    return thinking_level


def _check_output_options(request: ImageRequest) -> None:
    spec, label = request.spec, request.label
    if request.google_search and not spec.supports_search:
        raise ValueError(f"--search is not supported by {label}")

    if request.transparent and not spec.supports_transparent:
        raise ValueError(f"--transparent is not supported by {label}")

    if request.svg:
        if not spec.supports_svg:
            raise ValueError(f"--svg is not supported by {label}")
        if request.google_search:
            raise ValueError("--svg cannot be combined with --search")
        if request.image_size is not None and request.image_size not in SVG_IMAGE_SIZES:
            raise ValueError(
                f"Image size '{request.image_size}' is not supported with --svg. "
                f"Choose from: {list(SVG_IMAGE_SIZES)}"
            )

    if request.output_format == 'jpeg' and request.transparent:
        raise ValueError(
            "--format jpeg cannot be combined with --transparent: "
            "JPEG cannot store an alpha channel"
        )


def _checked_input_kinds(request: ImageRequest) -> list[str]:
    """Validate the -i inputs by name; return each one's kind ('image' | 'video' | 'pdf')."""
    spec, label, images = request.spec, request.label, request.images
    input_kinds = [input_kind(ref)[0] for ref in images]
    if images:
        if not spec.max_reference_images:
            raise ValueError(f"Reference images are not supported by {label}")
        if len(images) > spec.max_reference_images:
            raise ValueError(f"{label} accepts at most {spec.max_reference_images} reference images")
        if 'video' in input_kinds and not spec.supports_video:
            raise ValueError(f"Video inputs are not supported by {label}")
    return input_kinds


def _check_mask_options(request: ImageRequest, input_kinds: list[str]) -> None:
    if not request.spec.supports_mask:
        raise ValueError(f"--mask is not supported by {request.label}")
    if request.upscale:
        raise ValueError("--mask cannot be combined with --upscale")
    if request.svg:
        raise ValueError("--mask cannot be combined with --svg")
    if not request.images or input_kinds[0] != 'image':
        raise ValueError("--mask needs a base image as the first --image/-i input")


def _check_upscale(request: ImageRequest, input_kinds: list[str]) -> None:
    if not request.spec.supports_upscale:
        raise ValueError(f"--upscale is not supported by {request.label}")
    if request.prompt and request.prompt.strip():
        raise ValueError("--upscale takes no prompt: it enlarges the inputs unchanged")
    if not request.images or any(kind != 'image' for kind in input_kinds):
        raise ValueError("--upscale needs one or more image inputs (--image/-i)")
    if request.image_size not in UPSCALE_IMAGE_SIZES:
        raise ValueError(
            f"--upscale needs --image-size set to one of: {list(UPSCALE_IMAGE_SIZES)}"
        )
    if request.aspect_ratio is not None:
        raise ValueError("--upscale cannot be combined with --aspect")
    if request.google_search:
        raise ValueError("--upscale cannot be combined with --search")
    if request.svg:
        raise ValueError("--upscale cannot be combined with --svg")
    if request.transparent:
        raise ValueError(
            "--upscale cannot be combined with --transparent: "
            "the output keeps the input's background"
        )
    if request.number != 1:
        raise ValueError("--upscale returns one image per input; --number must be 1")


def _check_temperature(request: ImageRequest) -> None:
    if request.temperature is None:
        return
    if not request.spec.supports_temperature:
        raise ValueError(f"Temperature is not supported by {request.label}")
    lo, hi = TEMPERATURE_RANGE
    if not (lo <= request.temperature <= hi):
        raise ValueError(f"Temperature must be between {lo} and {hi}")
