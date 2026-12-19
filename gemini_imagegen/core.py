"""Image generation with Gemini image models (generate_content).

generate_image() is the entry point. The work is split across:
models.py (the MODEL_SPECS table), request.py (ImageRequest and its
validation), client.py (authentication) and output.py (saving results).
The names those modules define are re-exported here for existing callers.
"""

import sys
import warnings
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image

from .client import create_client as _create_client
from .models import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    EXTREME_ASPECT_RATIOS,
    GEMINI3_ASPECT_RATIOS,
    GEMINI_ASPECT_RATIOS,
    IMAGE_SIZES,
    MAX_REFERENCE_IMAGES,
    MODEL_SPECS,
    MODELS,
    TEMPERATURE_RANGE,
    THINKING_LEVELS,
    ModelSpec,
    models_supporting,
)
from .output import (
    JPEG_MIME_TYPE,
    JPEG_QUALITY,
    OUTPUT_EXTENSIONS,
    SVG_MIME_TYPE,
    WEBP_MAX_DIMENSION,
    save_response_parts,
)
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    CUSTOM_DIMENSION_PATTERN,
    OUTPUT_FORMATS,
    PDF_MIME_TYPE,
    SVG_IMAGE_SIZES,
    UPSCALE_IMAGE_SIZES,
    YOUTUBE_URL_PATTERN,
    ImageRequest,
    input_kind,
    is_url,
)

__all__ = [
    'ASPECT_RATIOS', 'CUSTOM_DIMENSION_MAX', 'CUSTOM_DIMENSION_MIN', 'CUSTOM_DIMENSION_PATTERN',
    'DEFAULT_MODEL', 'EXTREME_ASPECT_RATIOS', 'GEMINI3_ASPECT_RATIOS', 'GEMINI_ASPECT_RATIOS',
    'IMAGE_SIZES', 'JPEG_MIME_TYPE', 'JPEG_QUALITY', 'MAX_REFERENCE_IMAGES', 'MODELS',
    'MODEL_SPECS', 'OUTPUT_EXTENSIONS', 'OUTPUT_FORMATS', 'PDF_MIME_TYPE', 'SVG_IMAGE_SIZES',
    'SVG_MIME_TYPE', 'TEMPERATURE_RANGE', 'THINKING_LEVELS', 'UPSCALE_IMAGE_SIZES',
    'WEBP_MAX_DIMENSION', 'YOUTUBE_URL_PATTERN', 'ImageRequest', 'ModelSpec', 'generate_image',
    'models_supporting',
]

# The Gemini Developer API (API key) only accepts ImageConfig.background,
# ImageConfig.task and Part.image_metadata (mask editing) on this API version;
# the default version answers HTTP 400 "Unknown name" (verified December
# 2026). Vertex AI accepted background and task without an override when
# --transparent and --svg were added; mask editing and upscaling have not
# been tried on Vertex AI.
_NEW_IMAGE_FIELDS_API_VERSION = 'v1alpha'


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
    request = ImageRequest(
        prompt=prompt,
        model=model,
        aspect_ratio=aspect_ratio,
        images=tuple(images or ()),
        number=number,
        temperature=temperature,
        output_format=output_format,
        image_size=image_size,
        thinking_level=thinking_level,
        google_search=google_search,
        transparent=transparent,
        svg=svg,
        mask=Path(mask) if mask is not None else None,
        upscale=upscale,
    ).validated()

    client = _create_client()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if request.spec.deprecated:
        print(
            f"Warning: model {request.label} is deprecated by Google ({request.spec.deprecated}).",
            file=sys.stderr,
        )
    _print_summary(request)

    timestamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
    saved_files = _generate_gemini(client, request, output_path, timestamp)

    if not saved_files:
        print("No images were generated. The model may have declined the request.")

    return saved_files


def _print_summary(request: ImageRequest) -> None:
    """Tell the user what is about to be sent."""
    if request.upscale:
        print(f"Upscaling {len(request.images)} image(s)...")
    else:
        prompt = request.prompt
        print(f"Generating {request.number} image(s)...")
        print(f"  Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    print(f"  Model: {request.model_id}")
    if request.aspect_ratio:
        print(f"  Aspect ratio: {request.aspect_ratio}")
    if request.temperature is not None:
        print(f"  Temperature: {request.temperature}")
    if request.image_size:
        print(f"  Image size: {request.image_size}")
    if request.thinking_level:
        print(f"  Thinking level: {request.thinking_level}")
    if request.google_search:
        print("  Google Search grounding: enabled")
    if request.transparent:
        print("  Background: transparent")
    if request.svg:
        print("  Output: layered SVG with raster preview")
    if request.mask is not None:
        print(f"  Mask: {request.mask} (edits limited to its white area)")


def _build_config(request: ImageRequest, vertexai: bool) -> types.GenerateContentConfig:
    """Translate a validated request into the SDK's generation config."""
    # Custom WIDTHxHEIGHT dimensions and aspect_ratio are mutually exclusive,
    # so aspect_ratio stays unset for custom sizes.
    image_config = types.ImageConfig()
    if request.aspect_ratio is not None:
        image_config.aspect_ratio = request.aspect_ratio
    if request.image_size:
        image_config.image_size = request.image_size
    if request.transparent:
        image_config.background = types.Background.TRANSPARENT
    if request.svg:
        image_config.task = types.ImageTask.SVG_LAYERING
    if request.upscale:
        image_config.task = types.ImageTask.UPSCALE
    gen_config = types.GenerateContentConfig(
        response_modalities=list(request.spec.response_modalities),
        image_config=image_config,
    )
    needs_new_fields = (
        request.transparent or request.svg or request.upscale or request.mask is not None
    )
    if needs_new_fields and not vertexai:
        gen_config.http_options = types.HttpOptions(api_version=_NEW_IMAGE_FIELDS_API_VERSION)
    if request.temperature is not None:
        gen_config.temperature = request.temperature
    if request.thinking_level is not None:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*is not a valid ThinkingLevel",
                category=UserWarning,
            )
            gen_config.thinking_config = types.ThinkingConfig(
                thinking_level=request.thinking_level.upper(),
            )
    if request.google_search:
        gen_config.tools = [types.Tool(google_search=types.GoogleSearch())]
    return gen_config


def _build_contents(request: ImageRequest, stack: ExitStack) -> list:
    """The prompt (none when upscaling) followed by the inputs.

    Reference images are opened on stack, which closes them when it exits.
    """
    contents: list = [] if request.upscale else [request.prompt]
    for index, ref in enumerate(request.images):
        kind, mime_type = input_kind(ref)
        if is_url(ref):
            contents.append(types.Part(
                file_data=types.FileData(file_uri=ref, mime_type=mime_type)
            ))
            continue
        path = Path(ref)
        if kind != 'image':
            contents.append(types.Part(
                inline_data=types.Blob(data=path.read_bytes(), mime_type=mime_type)
            ))
        elif request.mask is not None and index == 0:
            # The base image and its mask go as raw bytes so their pixel
            # dimensions reach the API unchanged.
            with Image.open(path) as base_image:
                base_mime = Image.MIME.get(base_image.format, 'image/png')
            contents.append(types.Part(
                inline_data=types.Blob(data=path.read_bytes(), mime_type=base_mime),
                image_metadata=types.ImageMetadata(
                    reference_type=types.ImageReferenceType.BASE_IMAGE
                ),
            ))
            contents.append(types.Part(
                inline_data=types.Blob(data=request.mask.read_bytes(), mime_type='image/png'),
                image_metadata=types.ImageMetadata(
                    reference_type=types.ImageReferenceType.MASK
                ),
            ))
        else:
            contents.append(stack.enter_context(Image.open(path)))
    return contents


def _generate_gemini(
    client: genai.Client, request: ImageRequest, output_path: Path, timestamp: str
) -> list[Path]:
    """Send the request (once per image asked for) and save what comes back."""
    gen_config = _build_config(request, getattr(client, 'vertexai', False))
    saved_files: list[Path] = []
    image_count = 0

    with ExitStack() as stack:
        if request.images:
            print(f"  Inputs: {len(request.images)}")
        contents = _build_contents(request, stack)

        for i in range(request.number):
            if request.number > 1:
                print(f"\n  Generating image {i + 1}/{request.number}...")

            response = client.models.generate_content(
                model=request.model_id,
                contents=contents,
                config=gen_config,
            )
            saved, image_count = save_response_parts(
                response.parts, request, output_path, timestamp, image_count
            )
            saved_files.extend(saved)

    return saved_files
