"""Core image generation functionality (Gemini image models via generate_content)."""

import io
import mimetypes
import os
import re
import sys
import warnings
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

# Load .env file if present
load_dotenv()


GEMINI_ASPECT_RATIOS = ('1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9')
# Wide/tall panoramic ratios. Accepted by gemini-3.1-flash-image,
# gemini-3.1-flash-lite-image, gemini-nano-banana-2.1 and gemini-nano-banana-3;
# rejected (HTTP 400) by gemini-2.5-flash-image and gemini-3-pro-image as of
# October 2026.
EXTREME_ASPECT_RATIOS = ('1:4', '4:1', '1:8', '8:1')
GEMINI3_ASPECT_RATIOS = GEMINI_ASPECT_RATIOS + EXTREME_ASPECT_RATIOS

# 'jpeg' is produced by converting the returned image locally: the SDK rejects
# ImageConfig.image_output_options (native JPEG output) outside Gemini
# Enterprise Agent Platform mode, so it is unavailable with an API key
# (verified December 2026).
OUTPUT_FORMATS = ['png', 'webp', 'jpeg']
# WebP cannot encode an image with a side longer than this. 8K panoramic
# output from nb3 exceeds it (8:1 at 8K is about 23000 px wide).
WEBP_MAX_DIMENSION = 16383
# Sizes accepted together with SVG output; larger sizes only upsample the preview.
SVG_IMAGE_SIZES = ('1K', '2K')
SVG_MIME_TYPE = 'image/svg+xml'
JPEG_MIME_TYPE = 'image/jpeg'
# Quality for locally converted JPEG output; Google's documented examples use 90.
JPEG_QUALITY = 90
# Custom WIDTHxHEIGHT --image-size values (nb3 only). Google's docs describe
# roughly 512x512 to 2048x2048, mutually exclusive with aspect_ratio; verified
# against the Gemini API December 2026.
CUSTOM_DIMENSION_PATTERN = re.compile(r'(\d+)x(\d+)')
CUSTOM_DIMENSION_MIN = 512
CUSTOM_DIMENSION_MAX = 2048
# File extension per output format.
OUTPUT_EXTENSIONS = {'png': 'png', 'webp': 'webp', 'jpeg': 'jpg'}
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
# The Gemini Developer API (API key) only accepts ImageConfig.background,
# ImageConfig.task and Part.image_metadata (mask editing) on this API version;
# the default version answers HTTP 400 "Unknown name" (verified December
# 2026). Vertex AI accepted background and task without an override when
# --transparent and --svg were added; mask editing and upscaling have not
# been tried on Vertex AI.
_NEW_IMAGE_FIELDS_API_VERSION = 'v1alpha'
TEMPERATURE_RANGE = (0.0, 2.0)
MAX_REFERENCE_IMAGES = 14


@dataclass(frozen=True)
class ModelSpec:
    """Capabilities of one model alias. All validation in generate_image() reads from this."""

    model_id: str
    description: str
    aspect_ratios: tuple[str, ...]
    image_sizes: tuple[str, ...] = ()     # empty: --image-size not accepted
    max_reference_images: int = MAX_REFERENCE_IMAGES   # 0: reference images not accepted
    supports_temperature: bool = True
    deprecated: str | None = None         # Google deprecation note; shown in help and warned at runtime
    # Modalities requested per generate_content call. TEXT lets a model explain
    # a refusal, but some models misbehave when it is requested.
    response_modalities: tuple[str, ...] = ('TEXT', 'IMAGE')
    thinking_levels: tuple[str, ...] = ()  # empty: --thinking not accepted
    supports_search: bool = False          # True: --search (Google Search grounding) accepted
    supports_transparent: bool = False     # True: --transparent (RGBA output) accepted
    supports_svg: bool = False             # True: --svg (layered SVG output) accepted
    supports_custom_dimensions: bool = False  # True: custom WIDTHxHEIGHT --image-size accepted
    supports_mask: bool = False            # True: --mask (binary mask editing) accepted
    supports_upscale: bool = False         # True: --upscale (enlarge inputs unchanged) accepted
    supports_video: bool = False           # True: video inputs (file or YouTube URL) accepted


def _gemini3(
    model_id: str,
    description: str,
    aspect_ratios: tuple[str, ...] = GEMINI3_ASPECT_RATIOS,
    image_sizes: tuple[str, ...] = ('1K', '2K', '4K'),
    deprecated: str | None = None,
    response_modalities: tuple[str, ...] = ('TEXT', 'IMAGE'),
    thinking_levels: tuple[str, ...] = ('minimal', 'high'),
    supports_search: bool = True,
    supports_transparent: bool = False,
    supports_svg: bool = False,
    supports_custom_dimensions: bool = False,
    supports_mask: bool = False,
    supports_upscale: bool = False,
    supports_video: bool = True,
) -> ModelSpec:
    """Shared capabilities of the Gemini 3 image family."""
    return ModelSpec(
        model_id=model_id,
        description=description,
        aspect_ratios=aspect_ratios,
        image_sizes=image_sizes,
        deprecated=deprecated,
        response_modalities=response_modalities,
        thinking_levels=thinking_levels,
        supports_search=supports_search,
        supports_transparent=supports_transparent,
        supports_svg=supports_svg,
        supports_custom_dimensions=supports_custom_dimensions,
        supports_mask=supports_mask,
        supports_upscale=supports_upscale,
        supports_video=supports_video,
    )


MODEL_SPECS: dict[str, ModelSpec] = {
    # The original Nano Banana: no --image-size, panoramic ratios, thinking or search.
    'flash': ModelSpec(
        model_id='gemini-2.5-flash-image',
        description='Nano Banana - original model',
        aspect_ratios=GEMINI_ASPECT_RATIOS,
        deprecated='shutdown 2027-03-15, use flash-lite or nb21',
    ),
    'flash2': _gemini3('gemini-3.1-flash-image', 'Nano Banana 2',
                       deprecated='since 2026-10-06, no shutdown date yet, use nb21 or nb3'),
    'flash-lite': _gemini3('gemini-3.1-flash-lite-image', 'Nano Banana 2 Lite',
                           supports_search=False),
    # Pro accepts --image-size and Google Search, but not panoramic ratios or
    # video inputs (verified against the API).
    'pro': _gemini3('gemini-3-pro-image', 'Nano Banana Pro - higher quality',
                    aspect_ratios=GEMINI_ASPECT_RATIOS,
                    thinking_levels=('low', 'high'),
                    supports_video=False),
    # nb21 returns every image twice (same pixels, re-encoded) when TEXT is
    # also requested, so -n 1 would save two files. Requesting IMAGE alone
    # yields exactly one part (verified October 2026).
    'nb21': _gemini3('gemini-nano-banana-2.1', 'Nano Banana 2.1',
                     response_modalities=('IMAGE',),
                     thinking_levels=('minimal', 'medium', 'high')),
    # Nano Banana 3 (released 2026-12-08, Gemini API paid tier only). Adds 8K
    # output, transparent backgrounds, layered SVG output and custom
    # WIDTHxHEIGHT dimensions, binary mask editing and upscaling. Unlike nb21
    # it returns a single image part when TEXT is also requested. Ratios,
    # sizes, thinking levels, search, temperature, transparency, SVG, custom
    # dimensions, mask editing, upscaling and video/PDF inputs were verified
    # against the Gemini API in December 2026.
    'nb3': _gemini3('gemini-nano-banana-3', 'Nano Banana 3 - latest, up to 8K',
                    image_sizes=('1K', '2K', '4K', '8K'),
                    thinking_levels=('minimal', 'medium', 'high'),
                    supports_transparent=True,
                    supports_svg=True,
                    supports_custom_dimensions=True,
                    supports_mask=True,
                    supports_upscale=True),
}

DEFAULT_MODEL = 'nb3'

# Alias -> model ID, kept for callers that only need the mapping.
MODELS = {alias: spec.model_id for alias, spec in MODEL_SPECS.items()}


def _union(attr: str) -> list[str]:
    """Ordered union of a tuple-valued spec attribute across all models."""
    seen: dict[str, None] = {}
    for spec in MODEL_SPECS.values():
        for value in getattr(spec, attr):
            seen.setdefault(value, None)
    return list(seen)


ASPECT_RATIOS = _union('aspect_ratios')   # every ratio some model accepts
IMAGE_SIZES = _union('image_sizes')       # every size some model accepts
_THINKING_ORDER = ('minimal', 'low', 'medium', 'high')
_thinking_union = _union('thinking_levels')
THINKING_LEVELS = [
    *(lvl for lvl in _THINKING_ORDER if lvl in _thinking_union),
    *(lvl for lvl in _thinking_union if lvl not in _THINKING_ORDER),
]


def models_supporting(predicate) -> list[str]:
    """Aliases whose spec satisfies predicate(spec). Used to build CLI help."""
    return [alias for alias, spec in MODEL_SPECS.items() if predicate(spec)]


def _is_url(ref) -> bool:
    return isinstance(ref, str) and ref.lower().startswith(('http://', 'https://'))


def _input_kind(ref) -> tuple[str, str | None]:
    """Classify a -i input as ('image' | 'video' | 'pdf', MIME type or None)."""
    if _is_url(ref):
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


def _validate_mask(base_path: Path, mask_path: Path) -> None:
    """Check the rules the API enforces for a binary mask edit."""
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


def _save_image(
    pil_image: Image.Image,
    filename: Path,
    output_format: str,
    prompt: str,
    model_id: str,
    aspect_ratio: str | None,
    temperature: float | None = None,
    image_size: str | None = None,
    thinking_level: str | None = None,
    google_search: bool = False,
    transparent: bool = False,
    svg: bool = False,
    mask: bool = False,
    upscale: bool = False,
) -> None:
    """Save a PIL image with optional PNG metadata."""
    if output_format == 'png':
        metadata = PngInfo()
        if prompt:
            metadata.add_text("prompt", prompt)
        metadata.add_text("model", model_id)
        if aspect_ratio is not None:
            metadata.add_text("aspect_ratio", aspect_ratio)
        if temperature is not None:
            metadata.add_text("temperature", str(temperature))
        if image_size is not None:
            metadata.add_text("image_size", image_size)
        if thinking_level is not None:
            metadata.add_text("thinking_level", thinking_level)
        if google_search:
            metadata.add_text("google_search", "true")
        if transparent:
            metadata.add_text("background", "transparent")
        if svg:
            metadata.add_text("svg_preview", "true")
        if mask:
            metadata.add_text("mask_edit", "true")
        if upscale:
            metadata.add_text("upscale", "true")
        pil_image.save(filename, pnginfo=metadata)
    elif output_format == 'webp':
        pil_image.save(filename, format='WEBP')
    else:
        # JPEG carries no PNG-style text metadata and no alpha channel.
        if pil_image.mode not in ('RGB', 'L'):
            pil_image = pil_image.convert('RGB')
        pil_image.save(filename, format='JPEG', quality=JPEG_QUALITY)


def _create_client() -> genai.Client:
    """
    Create a Gemini client using the first available auth method:

    1. API key from GOOGLE_GENERATIVE_AI_API_KEY (Gemini Developer API),
       unless GOOGLE_GENAI_USE_VERTEXAI is set to force Vertex AI.
    2. Application Default Credentials via the Vertex AI backend
       (set up with `gcloud auth application-default login`).
    """
    use_vertex = os.environ.get('GOOGLE_GENAI_USE_VERTEXAI', '').lower() in ('true', '1', 'yes')
    api_key = os.environ.get('GOOGLE_GENERATIVE_AI_API_KEY')

    if api_key and not use_vertex:
        return genai.Client(api_key=api_key)

    project = os.environ.get('GOOGLE_CLOUD_PROJECT')
    location = os.environ.get('GOOGLE_CLOUD_LOCATION', 'global')

    try:
        import google.auth
        import google.auth.exceptions

        credentials, adc_project = google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError:
        raise ValueError(
            "No credentials found. Either set GOOGLE_GENERATIVE_AI_API_KEY "
            "(get a key at https://aistudio.google.com/apikey) or run "
            "`gcloud auth application-default login` to use Application "
            "Default Credentials."
        )

    project = project or adc_project
    if not project:
        raise ValueError(
            "Application Default Credentials found, but no project is set. "
            "Set GOOGLE_CLOUD_PROJECT or run "
            "`gcloud auth application-default set-quota-project PROJECT_ID`."
        )

    return genai.Client(
        vertexai=True, project=project, location=location, credentials=credentials
    )


def generate_image(
    prompt: str,
    model: str = DEFAULT_MODEL,
    aspect_ratio: str | None = None,
    output_dir: str = 'output',
    images: list[Path | str] | None = None,
    number: int = 1,
    temperature: float | None = None,
    output_format: str = 'png',
    image_size: str | None = None,
    thinking_level: str | None = None,
    google_search: bool = False,
    transparent: bool = False,
    svg: bool = False,
    mask: Path | str | None = None,
    upscale: bool = False,
) -> list[Path]:
    """
    Generate images from a text prompt using a Gemini image model.

    Args:
        prompt: Text description of the image to generate (empty with upscale)
        model: Model alias, a key of MODEL_SPECS (default: 'nb3')
        aspect_ratio: Image aspect ratio (e.g., '1:1', '16:9'); allowed values
            depend on the model, see MODEL_SPECS[model].aspect_ratios.
            Defaults to '1:1'. Cannot be combined with custom WIDTHxHEIGHT
            image_size values (the API rejects both together)
        output_dir: Directory to save generated images
        images: Optional list of inputs (up to 14): reference image paths,
            PDF paths, and on models with MODEL_SPECS[model].supports_video
            video paths or YouTube URLs. Local videos and PDFs are sent inline
        number: Number of images to generate (default: 1)
        temperature: Generation temperature 0.0-2.0
        output_format: Output format 'png', 'webp' or 'jpeg' (default: 'png').
            JPEG cannot be combined with transparent output
        image_size: Output image size '1K', '2K', '4K' or '8K'; allowed values depend
            on the model, see MODEL_SPECS[model].image_sizes. Models with
            MODEL_SPECS[model].supports_custom_dimensions also accept custom
            'WIDTHxHEIGHT' pixel dimensions (mutually exclusive with aspect_ratio)
        thinking_level: Reasoning depth (e.g., 'minimal', 'low', 'medium', 'high');
            allowed values depend on the model, see MODEL_SPECS[model].thinking_levels
        google_search: Enable Google Search grounding for real-world/current facts;
            supported models have MODEL_SPECS[model].supports_search == True
        transparent: Request a transparent background (RGBA output);
            supported models have MODEL_SPECS[model].supports_transparent == True
        svg: Request a layered SVG with editable text. Each image is saved as
            an .svg file plus a flattened raster preview. Not combinable with
            google_search; image_size is limited to SVG_IMAGE_SIZES. Supported
            models have MODEL_SPECS[model].supports_svg == True
        mask: Path to a binary PNG mask for the first entry of images (the
            base image); only its white area is edited. Must match the base
            image's dimensions, and the base image must be opaque. Not
            combinable with svg. aspect_ratio stays unset unless given.
            Supported models have MODEL_SPECS[model].supports_mask == True
        upscale: Enlarge every entry of images to image_size (one of
            UPSCALE_IMAGE_SIZES) without changing its content; returns one
            image per input. Takes no prompt, aspect_ratio, google_search, svg,
            transparent or mask, and number must be 1. Supported models have
            MODEL_SPECS[model].supports_upscale == True

    Returns:
        List of paths to saved images (with svg, the .svg files and their previews)
    """
    spec = MODEL_SPECS.get(model)
    if not spec:
        raise ValueError(f"Unknown model '{model}'. Choose from: {list(MODEL_SPECS)}")
    model_id = spec.model_id
    label = f"'{model}' ({model_id})"

    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"Invalid output format. Choose from: {OUTPUT_FORMATS}")

    if number < 1:
        raise ValueError("Number of images must be at least 1")

    custom_dimensions = None
    if image_size is not None:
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
            custom_dimensions = image_size
        else:
            if not spec.image_sizes:
                raise ValueError(f"--image-size is not supported by {label}")
            if image_size not in spec.image_sizes:
                raise ValueError(
                    f"Image size '{image_size}' is not supported by {label}. "
                    f"Choose from: {list(spec.image_sizes)}"
                )

    if custom_dimensions is not None:
        if aspect_ratio is not None:
            raise ValueError(
                "Custom --image-size dimensions cannot be combined with --aspect"
            )
    else:
        # A mask edit or upscale keeps the input's shape unless told otherwise.
        if aspect_ratio is None and mask is None and not upscale:
            aspect_ratio = '1:1'
        if aspect_ratio is not None and aspect_ratio not in spec.aspect_ratios:
            raise ValueError(
                f"Aspect ratio '{aspect_ratio}' is not supported by {label}. "
                f"Choose from: {list(spec.aspect_ratios)}"
            )

    if thinking_level is not None:
        thinking_level = thinking_level.lower()
        if not spec.thinking_levels:
            raise ValueError(f"--thinking is not supported by {label}")
        if thinking_level not in spec.thinking_levels:
            raise ValueError(
                f"Thinking level '{thinking_level}' is not supported by {label}. "
                f"Choose from: {list(spec.thinking_levels)}"
            )

    if google_search and not spec.supports_search:
        raise ValueError(f"--search is not supported by {label}")

    if transparent and not spec.supports_transparent:
        raise ValueError(f"--transparent is not supported by {label}")

    if svg:
        if not spec.supports_svg:
            raise ValueError(f"--svg is not supported by {label}")
        if google_search:
            raise ValueError("--svg cannot be combined with --search")
        if image_size is not None and image_size not in SVG_IMAGE_SIZES:
            raise ValueError(
                f"Image size '{image_size}' is not supported with --svg. "
                f"Choose from: {list(SVG_IMAGE_SIZES)}"
            )

    if output_format == 'jpeg' and transparent:
        raise ValueError(
            "--format jpeg cannot be combined with --transparent: "
            "JPEG cannot store an alpha channel"
        )

    input_kinds = [_input_kind(ref)[0] for ref in images or ()]
    if images:
        if not spec.max_reference_images:
            raise ValueError(f"Reference images are not supported by {label}")
        if len(images) > spec.max_reference_images:
            raise ValueError(f"{label} accepts at most {spec.max_reference_images} reference images")
        if 'video' in input_kinds and not spec.supports_video:
            raise ValueError(f"Video inputs are not supported by {label}")
        for ref, kind in zip(images, input_kinds):
            if _is_url(ref):
                continue
            if not Path(ref).exists():
                noun = {'image': 'Image', 'video': 'Video', 'pdf': 'PDF'}[kind]
                raise ValueError(f"{noun} not found: {ref}")

    if mask is not None:
        if not spec.supports_mask:
            raise ValueError(f"--mask is not supported by {label}")
        if upscale:
            raise ValueError("--mask cannot be combined with --upscale")
        if svg:
            raise ValueError("--mask cannot be combined with --svg")
        if not images or input_kinds[0] != 'image':
            raise ValueError("--mask needs a base image as the first --image/-i input")
        _validate_mask(Path(images[0]), Path(mask))

    if upscale:
        if not spec.supports_upscale:
            raise ValueError(f"--upscale is not supported by {label}")
        if prompt and prompt.strip():
            raise ValueError("--upscale takes no prompt: it enlarges the inputs unchanged")
        if not images or any(kind != 'image' for kind in input_kinds):
            raise ValueError("--upscale needs one or more image inputs (--image/-i)")
        if image_size not in UPSCALE_IMAGE_SIZES:
            raise ValueError(
                f"--upscale needs --image-size set to one of: {list(UPSCALE_IMAGE_SIZES)}"
            )
        if aspect_ratio is not None:
            raise ValueError("--upscale cannot be combined with --aspect")
        if google_search:
            raise ValueError("--upscale cannot be combined with --search")
        if svg:
            raise ValueError("--upscale cannot be combined with --svg")
        if transparent:
            raise ValueError(
                "--upscale cannot be combined with --transparent: "
                "the output keeps the input's background"
            )
        if number != 1:
            raise ValueError("--upscale returns one image per input; --number must be 1")

    if temperature is not None:
        if not spec.supports_temperature:
            raise ValueError(f"Temperature is not supported by {label}")
        lo, hi = TEMPERATURE_RANGE
        if not (lo <= temperature <= hi):
            raise ValueError(f"Temperature must be between {lo} and {hi}")

    client = _create_client()

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if spec.deprecated:
        print(f"Warning: model {label} is deprecated by Google ({spec.deprecated}).", file=sys.stderr)

    if upscale:
        print(f"Upscaling {len(images)} image(s)...")
    else:
        print(f"Generating {number} image(s)...")
        print(f"  Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    print(f"  Model: {model_id}")
    if aspect_ratio:
        print(f"  Aspect ratio: {aspect_ratio}")
    if temperature is not None:
        print(f"  Temperature: {temperature}")
    if image_size:
        print(f"  Image size: {image_size}")
    if thinking_level:
        print(f"  Thinking level: {thinking_level}")
    if google_search:
        print("  Google Search grounding: enabled")
    if transparent:
        print("  Background: transparent")
    if svg:
        print("  Output: layered SVG with raster preview")
    if mask is not None:
        print(f"  Mask: {mask} (edits limited to its white area)")

    timestamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
    saved_files = _generate_gemini(
        client, model_id, prompt, number, aspect_ratio,
        temperature, output_format, images, image_size,
        output_path, timestamp, spec.response_modalities,
        thinking_level, google_search, transparent, svg,
        Path(mask) if mask is not None else None, upscale,
    )

    if not saved_files:
        print("No images were generated. The model may have declined the request.")

    return saved_files


def _generate_gemini(
    client: genai.Client,
    model_id: str,
    prompt: str,
    number: int,
    aspect_ratio: str | None,
    temperature: float | None,
    output_format: str,
    images: list[Path | str] | None,
    image_size: str | None,
    output_path: Path,
    timestamp: str,
    response_modalities: tuple[str, ...] = ('TEXT', 'IMAGE'),
    thinking_level: str | None = None,
    google_search: bool = False,
    transparent: bool = False,
    svg: bool = False,
    mask: Path | None = None,
    upscale: bool = False,
) -> list[Path]:
    """Generate images using Gemini models."""
    # Build generation config. Custom WIDTHxHEIGHT dimensions and aspect_ratio
    # are mutually exclusive, so aspect_ratio stays unset for custom sizes.
    image_config = types.ImageConfig()
    if aspect_ratio is not None:
        image_config.aspect_ratio = aspect_ratio
    if image_size:
        image_config.image_size = image_size
    if transparent:
        image_config.background = types.Background.TRANSPARENT
    if svg:
        image_config.task = types.ImageTask.SVG_LAYERING
    if upscale:
        image_config.task = types.ImageTask.UPSCALE
    gen_config = types.GenerateContentConfig(
        response_modalities=list(response_modalities),
        image_config=image_config,
    )
    needs_new_fields = transparent or svg or upscale or mask is not None
    if needs_new_fields and not getattr(client, 'vertexai', False):
        gen_config.http_options = types.HttpOptions(api_version=_NEW_IMAGE_FIELDS_API_VERSION)
    if temperature is not None:
        gen_config.temperature = temperature
    if thinking_level is not None:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*is not a valid ThinkingLevel",
                category=UserWarning,
            )
            gen_config.thinking_config = types.ThinkingConfig(
                thinking_level=thinking_level.upper(),
            )
    if google_search:
        gen_config.tools = [types.Tool(google_search=types.GoogleSearch())]

    saved_files = []
    image_count = 0

    with ExitStack() as stack:
        # Build contents: the prompt (none when upscaling), then the inputs.
        contents: list = [] if upscale else [prompt]
        if images:
            print(f"  Inputs: {len(images)}")
            for index, ref in enumerate(images):
                kind, mime_type = _input_kind(ref)
                if _is_url(ref):
                    contents.append(types.Part(
                        file_data=types.FileData(file_uri=ref, mime_type=mime_type)
                    ))
                    continue
                path = Path(ref)
                if not path.exists():
                    raise ValueError(f"Image not found: {ref}")
                if kind != 'image':
                    contents.append(types.Part(
                        inline_data=types.Blob(data=path.read_bytes(), mime_type=mime_type)
                    ))
                elif mask is not None and index == 0:
                    # The base image and its mask go as raw bytes so their
                    # pixel dimensions reach the API unchanged.
                    with Image.open(path) as base_image:
                        base_mime = Image.MIME.get(base_image.format, 'image/png')
                    contents.append(types.Part(
                        inline_data=types.Blob(data=path.read_bytes(), mime_type=base_mime),
                        image_metadata=types.ImageMetadata(
                            reference_type=types.ImageReferenceType.BASE_IMAGE
                        ),
                    ))
                    contents.append(types.Part(
                        inline_data=types.Blob(data=mask.read_bytes(), mime_type='image/png'),
                        image_metadata=types.ImageMetadata(
                            reference_type=types.ImageReferenceType.MASK
                        ),
                    ))
                else:
                    contents.append(stack.enter_context(Image.open(path)))

        for i in range(number):
            if number > 1:
                print(f"\n  Generating image {i + 1}/{number}...")

            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=gen_config,
            )

            # With --svg a response holds the SVG followed by a flattened
            # raster preview; the pair shares one file number.
            svg_awaiting_preview = False
            for part in response.parts or ():
                if getattr(part, 'thought', False):
                    continue
                if part.text is not None:
                    print(f"\nModel response: {part.text}")
                elif part.inline_data is not None:
                    image_bytes = part.inline_data.data
                    if (part.inline_data.mime_type or '').startswith(SVG_MIME_TYPE):
                        image_count += 1
                        filename = output_path / f"gemini_{timestamp}_{image_count}.svg"
                        filename.write_bytes(image_bytes)
                        saved_files.append(filename)
                        svg_awaiting_preview = True
                        print(f"  Saved: {filename}")
                        continue

                    is_preview = svg_awaiting_preview
                    if is_preview:
                        svg_awaiting_preview = False
                    else:
                        image_count += 1
                        if svg:
                            print(
                                "Warning: the model returned no SVG for this image, "
                                "only a raster image.",
                                file=sys.stderr,
                            )

                    if output_format == 'jpeg' and (
                        part.inline_data.mime_type or ''
                    ).startswith(JPEG_MIME_TYPE):
                        # The model already returned JPEG bytes: write them
                        # unchanged instead of re-encoding through Pillow.
                        filename = output_path / (
                            f"gemini_{timestamp}_{image_count}.{OUTPUT_EXTENSIONS['jpeg']}"
                        )
                        filename.write_bytes(image_bytes)
                    else:
                        with Image.open(io.BytesIO(image_bytes)) as pil_image:
                            # Never lose a generated image to an encoder limit.
                            save_format = output_format
                            if save_format == 'webp' and max(pil_image.size) > WEBP_MAX_DIMENSION:
                                width, height = pil_image.size
                                print(
                                    f"Warning: {width}x{height} exceeds WebP's "
                                    f"{WEBP_MAX_DIMENSION}-pixel limit; saving as PNG instead.",
                                    file=sys.stderr,
                                )
                                save_format = 'png'
                            filename = output_path / (
                                f"gemini_{timestamp}_{image_count}.{OUTPUT_EXTENSIONS[save_format]}"
                            )
                            _save_image(
                                pil_image, filename, save_format, prompt,
                                model_id, aspect_ratio, temperature, image_size,
                                thinking_level, google_search, transparent, svg,
                                mask is not None, upscale,
                            )
                    saved_files.append(filename)
                    print(f"  Saved: {filename}{' (SVG preview)' if is_preview else ''}")

    return saved_files

