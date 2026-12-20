"""Between an ImageRequest and the SDK: what is sent for one, and what a response says.

Nothing here sends anything or writes a file: core.py does both, with what
these functions build and read.
"""

from collections.abc import Callable
from pathlib import Path

from google.genai import types

from .inputs import Input
from .parts import input_part, mask_edit_parts
from .request import ImageRequest

__all__ = ["build_config", "build_contents", "no_image_reason", "response_text"]

# The Gemini Developer API (API key) only accepts ImageConfig.background,
# ImageConfig.task and Part.image_metadata (mask editing) on this API version;
# the default version answers HTTP 400 "Unknown name" (verified December
# 2026). Vertex AI accepted background and task without an override when
# transparent and SVG output were added; mask editing and upscaling have not
# been tried on Vertex AI.
_PREVIEW_API_VERSION = "v1alpha"


def build_config(request: ImageRequest, *, vertexai: bool) -> types.GenerateContentConfig:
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


def build_contents(
    request: ImageRequest,
    read_input: Callable[[Input], types.Part] = input_part,
    read_mask_edit: Callable[[Path, Path], tuple[types.Part, types.Part]] = mask_edit_parts,
) -> list[types.PartUnionDict]:
    """The prompt (none when upscaling) followed by the inputs, read from their files.

    read_input and read_mask_edit do the reading; a caller with several
    requests over the same files passes ones that remember what they read.
    Raises RequestError for an input file that is missing or cannot be used.
    """
    contents: list[types.PartUnionDict] = [] if request.upscale else [request.prompt]
    inputs = request.inputs
    if request.mask_edit is not None:
        contents.extend(read_mask_edit(*request.mask_edit))
        inputs = inputs[1:]
    contents.extend(read_input(item) for item in inputs)
    return contents


def response_text(response: types.GenerateContentResponse) -> tuple[str, ...]:
    """What the model said in words, its thoughts aside."""
    return tuple(part.text for part in response.parts or () if part.text and not part.thought)


def no_image_reason(response: types.GenerateContentResponse, said: tuple[str, ...]) -> str:
    """Why a response gave no image to save, as far as the response says.

    said is its response_text(), which the caller has already.

    A blocked prompt names its reason in prompt_feedback, and a model that
    stopped early in the candidate's finish_reason. A model that answers in
    words alone finishes normally (seen December 2026).
    """
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        return _with_message(
            f"the prompt was blocked ({feedback.block_reason.name})", feedback.block_reason_message
        )
    candidate = response.candidates[0] if response.candidates else None
    if candidate is not None and candidate.finish_reason not in (None, types.FinishReason.STOP):
        return _with_message(
            f"the model stopped ({candidate.finish_reason.name})", candidate.finish_message
        )
    if any(part.inline_data is not None and not part.thought for part in response.parts or ()):
        return "what the model returned could not be read as an image"
    if said:
        return "the model answered in words alone"
    return "the model gave no reason"


def _with_message(reason: str, message: str | None) -> str:
    return f"{reason}: {message.strip().rstrip('.')}" if message and message.strip() else reason
