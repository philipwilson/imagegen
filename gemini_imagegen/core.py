"""Image generation with Gemini image models (generate_content).

generate() sends an ImageRequest; generate_image() builds the request from
keyword arguments first. The rest lives in models.py (the MODEL_SPECS table),
request.py (ImageRequest and its checks), inputs.py (reading the input files),
client.py (authentication), output.py (saving results) and errors.py (what
all of them raise).

Progress and warnings go to the 'gemini_imagegen' logger; nothing is printed.
"""

import dataclasses
import logging
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image

from .client import CLIENT_ERRORS, create_client
from .errors import GenerationError, RequestError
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
# transparent and SVG output were added; mask editing and upscaling have not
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
    create_client) and closed afterwards.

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
    with ExitStack() as stack:
        if client is None:
            client = stack.enter_context(closing(create_client()))
        return _send(request, contents, client, Path(output_dir))


def generate_image(
    prompt: str = "",
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    client: genai.Client | None = None,
    **options: Any,
) -> list[Path]:
    """Generate images from a prompt: generate(ImageRequest(prompt, **options), output_dir).

    options are the fields of ImageRequest, which documents them. Raises
    RequestError if one is not a field or is invalid for the model, and
    whatever generate() raises.
    """
    known = [field.name for field in dataclasses.fields(ImageRequest)]
    unknown = sorted(options.keys() - known)
    if unknown:
        raise RequestError(f"Unknown option '{unknown[0]}'. Choose from: {', '.join(known)}")
    return generate(ImageRequest(prompt=prompt, **options), output_dir, client=client)


def _send(
    request: ImageRequest,
    contents: list[types.PartUnionDict],
    client: genai.Client,
    directory: Path,
) -> list[Path]:
    """Send contents request.number times, saving what each response holds.

    What the model says is logged, and a response that yields no image is
    warned about, with the reason it gives.
    """
    log.info(_summary(request))

    files = OutputFiles(directory, request.output_format, request.metadata(), svg=request.svg)
    config = _build_config(request, vertexai=bool(client.vertexai))
    try:
        files.prepare()
        for i in range(request.number):
            which = f" {i + 1}/{request.number}" if request.number > 1 else ""
            if which:
                log.info("Generating image%s...", which)
            response = client.models.generate_content(
                model=request.model_id, contents=contents, config=config
            )
            said = _said(response)
            for text in said:
                log.info("Model response: %s", text)
            if files.save_parts(response.parts) == 0:
                log.warning("No image%s was saved: %s.", which, _no_image_reason(response, said))
    except _EXPECTED_FAILURES as e:
        # Some failures, a network timeout among them, carry no message.
        raise GenerationError(str(e) or type(e).__name__, files.saved) from e
    return list(files.saved)


def _said(response: types.GenerateContentResponse) -> list[str]:
    """What the model said in words, its thoughts aside."""
    return [part.text for part in response.parts or () if part.text and not part.thought]


def _no_image_reason(response: types.GenerateContentResponse, said: list[str]) -> str:
    """Why a response gave no image to save, as far as the response says.

    A blocked prompt names its reason in prompt_feedback, and a model that
    stopped early in the candidate's finish_reason. A model that answers in
    words alone finishes normally (seen December 2026).
    """
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        return _with_message(
            f"the prompt was blocked ({feedback.block_reason.name})", feedback.block_reason_message
        )
    for candidate in (response.candidates or ())[:1]:
        reason = candidate.finish_reason
        if reason is not None and reason is not types.FinishReason.STOP:
            return _with_message(f"the model stopped ({reason.name})", candidate.finish_message)
    if any(part.inline_data is not None for part in response.parts or ()):
        return "what the model returned could not be read as an image"
    if said:
        return "the model answered in words alone"
    return "the model gave no reason"


def _with_message(reason: str, message: str | None) -> str:
    return f"{reason}: {message.strip().rstrip('.')}" if message and message.strip() else reason


def _summary(request: ImageRequest) -> str:
    """What is about to be sent, one option per line."""
    if request.upscale:
        lines = [f"Upscaling {len(request.inputs)} image(s)..."]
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
    if request.inputs:
        lines.append(f"  Inputs: {len(request.inputs)}")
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
    inputs = request.inputs
    if request.mask_edit is not None:
        contents.extend(mask_edit_parts(*request.mask_edit))
        inputs = inputs[1:]
    contents.extend(input_part(item) for item in inputs)
    return contents
