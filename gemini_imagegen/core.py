"""Image generation with Gemini image models (generate_content).

generate() sends an ImageRequest; generate_image() builds the request from
keyword arguments first. The rest lives in models.py (the MODEL_SPECS table),
request.py (ImageRequest and its checks), client.py (authentication),
output.py (saving results) and errors.py (what all of them raise).

Progress and warnings go to the 'gemini_imagegen' logger; nothing is printed.
"""

import io
import logging
from pathlib import Path
from typing import Any

from google.genai import types
from PIL import Image, ImageOps

from .client import CLIENT_ERRORS, create_client
from .errors import GenerationError
from .output import OutputFiles
from .request import ImageRequest, YouTubeVideo

__all__ = ["generate", "generate_image"]

log = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = "output"
# What can stop a run for reasons outside this program: the API, the network,
# and reading or writing files (OSError also covers an undecodable image).
_EXPECTED_FAILURES: tuple[type[Exception], ...] = (
    *CLIENT_ERRORS,
    OSError,
    Image.DecompressionBombError,
)

# The Gemini Developer API (API key) only accepts ImageConfig.background,
# ImageConfig.task and Part.image_metadata (mask editing) on this API version;
# the default version answers HTTP 400 "Unknown name" (verified December
# 2026). Vertex AI accepted background and task without an override when
# --transparent and --svg were added; mask editing and upscaling have not
# been tried on Vertex AI.
_PREVIEW_API_VERSION = "v1alpha"

# Input images in these formats are sent as the file's own bytes, which keeps
# what re-encoding loses: the EXIF orientation of a phone photo, and the
# compression. The Gemini API accepted all three and showed the model a
# rotated JPEG the way it is displayed (verified December 2026). Any other
# image Pillow can read is converted to PNG.
_FORMATS_SENT_AS_THEY_ARE = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


def generate(request: ImageRequest, output_dir: Path | str = DEFAULT_OUTPUT_DIR) -> list[Path]:
    """Send request and save the images it returns into output_dir.

    Returns:
        The paths saved (with svg, the .svg files and their previews); empty
        if the model returned no image.

    Raises:
        RequestError: an input file is missing or unusable; nothing was sent.
        CredentialsError: no credentials were found; nothing was sent.
        GenerationError: the run failed; its saved_files lists any images
            saved before that and __cause__ is the failure.
    """
    request.check_files()
    client = create_client()

    if request.spec.deprecated:
        log.warning(
            "Model %s is deprecated by Google (%s).", request.label, request.spec.deprecated
        )
    log.info(_summary(request))

    directory = Path(output_dir)
    files = OutputFiles(directory, request.output_format, request.metadata(), svg=request.svg)
    config = _build_config(request, vertexai=bool(client.vertexai))
    try:
        directory.mkdir(parents=True, exist_ok=True)
        contents = _build_contents(request)
        for i in range(request.number):
            if request.number > 1:
                log.info("Generating image %d/%d...", i + 1, request.number)
            response = client.models.generate_content(
                model=request.model_id, contents=contents, config=config
            )
            files.save_parts(response.parts)
    except _EXPECTED_FAILURES as e:
        # Some failures, a network timeout among them, carry no message.
        raise GenerationError(str(e) or type(e).__name__, files.saved) from e

    if not files.saved:
        log.warning("No images were generated. The model may have declined the request.")
    return list(files.saved)


def generate_image(
    prompt: str = "", *, output_dir: Path | str = DEFAULT_OUTPUT_DIR, **options: Any
) -> list[Path]:
    """Generate images from a prompt: generate(ImageRequest(prompt, **options), output_dir).

    options are the fields of ImageRequest, which documents them. Raises
    RequestError if one is invalid for the model, and whatever generate() raises.
    """
    return generate(ImageRequest(prompt=prompt, **options), output_dir)


def _summary(request: ImageRequest) -> str:
    """What is about to be sent, one option per line."""
    if request.upscale:
        lines = [f"Upscaling {len(request.parsed_inputs)} image(s)..."]
    else:
        prompt = request.prompt
        lines = [
            f"Generating {request.number} image(s)...",
            f"  Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}",
        ]
    lines.append(f"  Model: {request.model_id}")
    if request.effective_aspect_ratio is not None:
        lines.append(f"  Aspect ratio: {request.effective_aspect_ratio}")
    if request.temperature is not None:
        lines.append(f"  Temperature: {request.temperature}")
    if request.image_size is not None:
        lines.append(f"  Image size: {request.image_size}")
    if request.thinking_level is not None:
        lines.append(f"  Thinking level: {request.thinking_level}")
    if request.google_search:
        lines.append("  Google Search grounding: enabled")
    if request.transparent:
        lines.append("  Background: transparent")
    if request.svg:
        lines.append("  Output: layered SVG with raster preview")
    if request.mask is not None:
        lines.append(f"  Mask: {request.mask} (edits limited to its white area)")
    if request.parsed_inputs:
        lines.append(f"  Inputs: {len(request.parsed_inputs)}")
    return "\n".join(lines)


def _build_config(request: ImageRequest, *, vertexai: bool) -> types.GenerateContentConfig:
    """Translate a request into the SDK's generation config."""
    task = None
    if request.svg:
        task = types.ImageTask.SVG_LAYERING
    elif request.upscale:
        task = types.ImageTask.UPSCALE
    config = types.GenerateContentConfig(
        response_modalities=list(request.spec.response_modalities),
        image_config=types.ImageConfig(
            aspect_ratio=request.effective_aspect_ratio,
            image_size=request.image_size,
            background=types.Background.TRANSPARENT if request.transparent else None,
            task=task,
        ),
        temperature=request.temperature,
    )
    uses_preview_fields = (
        request.transparent or request.svg or request.upscale or request.mask is not None
    )
    if uses_preview_fields and not vertexai:
        config.http_options = types.HttpOptions(api_version=_PREVIEW_API_VERSION)
    if request.thinking_level is not None:
        config.thinking_config = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel[request.thinking_level.upper()]
        )
    if request.google_search:
        config.tools = [types.Tool(google_search=types.GoogleSearch())]
    return config


def _build_contents(request: ImageRequest) -> list[types.PartUnionDict]:
    """The prompt (none when upscaling) followed by the inputs."""
    contents: list[types.PartUnionDict] = [] if request.upscale else [request.prompt]
    inputs = request.parsed_inputs
    if request.mask_edit is not None:
        base, mask = request.mask_edit
        contents.append(_image_part(base, types.ImageReferenceType.BASE_IMAGE))
        contents.append(_image_part(mask, types.ImageReferenceType.MASK))
        inputs = inputs[1:]
    for item in inputs:
        if isinstance(item, YouTubeVideo):
            file_data = types.FileData(file_uri=item.url, mime_type=item.mime_type)
            contents.append(types.Part(file_data=file_data))
        elif item.kind == "image":
            contents.append(_image_part(item.path))
        else:
            blob = types.Blob(data=item.path.read_bytes(), mime_type=item.mime_type)
            contents.append(types.Part(inline_data=blob))
    return contents


def _image_part(path: Path, role: types.ImageReferenceType | None = None) -> types.Part:
    """An input image; role labels the base image and the mask of a mask edit."""
    metadata = None if role is None else types.ImageMetadata(reference_type=role)
    return types.Part(inline_data=_image_blob(path), image_metadata=metadata)


def _image_blob(path: Path) -> types.Blob:
    """The file's own bytes, or a PNG copy if the format is not one sent as it is."""
    with Image.open(path) as image:
        mime_type = _FORMATS_SENT_AS_THEY_ARE.get(image.format or "")
        if mime_type is None:
            buffer = io.BytesIO()
            # The copy has no EXIF data, so it is turned the way the original is displayed.
            ImageOps.exif_transpose(image).save(buffer, format="PNG")
            return types.Blob(data=buffer.getvalue(), mime_type="image/png")
    return types.Blob(data=path.read_bytes(), mime_type=mime_type)
