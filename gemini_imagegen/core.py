"""Image generation with Gemini image models (generate_content).

generate() sends an ImageRequest; generate_image() builds the request from
keyword arguments first. The rest lives in models.py (the MODEL_SPECS table),
request.py (ImageRequest and its checks), inputs.py (reading the input files),
client.py (authentication), output.py (saving results) and errors.py (what
all of them raise).

Progress and warnings go to the 'gemini_imagegen' logger; nothing is printed.
"""

import logging
from contextlib import closing
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image

from .client import CLIENT_ERRORS, create_client
from .errors import GenerationError
from .inputs import input_part, mask_edit_parts
from .output import OutputFiles
from .request import ImageRequest

__all__ = ["generate", "generate_image"]

log = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = "output"
# What can stop a run for reasons outside this program: the API, the network,
# and writing files (OSError also covers a returned image that cannot be
# decoded).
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


def generate(
    request: ImageRequest,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    client: genai.Client | None = None,
) -> list[Path]:
    """Send request and save the images it returns into output_dir.

    client is the genai client to send it with, for a caller that has one or
    sends many requests. Left out, one is created from the environment (see
    client.create_client) and closed afterwards.

    Returns:
        The paths saved (with svg, the .svg files and their previews); empty
        if the model returned no image.

    Raises:
        RequestError: an input file is missing or unusable; nothing was sent.
        CredentialsError: no credentials were found; nothing was sent.
        GenerationError: the run failed; its saved_files lists any images
            saved before that and __cause__ is the failure.
    """
    contents = _build_contents(request)
    if client is not None:
        return _send(request, contents, client, Path(output_dir))
    with closing(create_client()) as own_client:
        return _send(request, contents, own_client, Path(output_dir))


def generate_image(
    prompt: str = "",
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    client: genai.Client | None = None,
    **options: Any,
) -> list[Path]:
    """Generate images from a prompt: generate(ImageRequest(prompt, **options), output_dir).

    options are the fields of ImageRequest, which documents them. Raises
    RequestError if one is invalid for the model, and whatever generate() raises.
    """
    return generate(ImageRequest(prompt=prompt, **options), output_dir, client=client)


def _send(
    request: ImageRequest,
    contents: list[types.PartUnionDict],
    client: genai.Client,
    directory: Path,
) -> list[Path]:
    """Send contents request.number times, saving what each response holds."""
    if request.spec.deprecated:
        log.warning(
            "Model %s is deprecated by Google (%s).", request.label, request.spec.deprecated
        )
    log.info(_summary(request))

    files = OutputFiles(directory, request.output_format, request.metadata(), svg=request.svg)
    config = _build_config(request, vertexai=bool(client.vertexai))
    try:
        directory.mkdir(parents=True, exist_ok=True)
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
    """The prompt (none when upscaling) followed by the inputs, read from their files.

    Raises RequestError for an input file that is missing or cannot be used.
    """
    contents: list[types.PartUnionDict] = [] if request.upscale else [request.prompt]
    inputs = request.parsed_inputs
    if request.mask_edit is not None:
        contents.extend(mask_edit_parts(*request.mask_edit))
        inputs = inputs[1:]
    contents.extend(input_part(item) for item in inputs)
    return contents
