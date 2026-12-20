"""Between an ImageRequest and the SDK: what is sent for one, and what a response says.

Nothing here sends anything or writes a file: execution.py sends what these
functions build, and nothing past them sees the SDK's response.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from google.genai import types

from .inputs import Input
from .output import ReturnedImage
from .parts import input_part, mask_edit_parts
from .request import ImageRequest
from .result import NoImageKind

__all__ = ["ModelResponse", "build_config", "build_contents", "read_response", "returned_images"]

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


@dataclass(frozen=True)
class ModelResponse:
    """What a response holds, in this package's own terms.

    Attributes:
        text: What the model said in words, its thoughts aside.
        images: The images it returned, in order, its thoughts aside. One
            that came empty is among them: it still has a place in their order.
        no_image: Why no image came of it, as far as the response says, as a
            kind and a sentence. It is what to report if none of images is
            saved, and says so whether or not there are any.
    """

    text: tuple[str, ...]
    images: tuple[ReturnedImage, ...]
    no_image: tuple[NoImageKind, str]


def read_response(response: types.GenerateContentResponse) -> ModelResponse:
    """response as a ModelResponse: the one place the SDK's response is taken apart."""
    parts = [part for part in response.parts or () if not part.thought]
    text = tuple(part.text for part in parts if part.text)
    # Before the payloads are looked at: an image that came without its data
    # was still an image the model returned, not an answer in words alone.
    has_inline_data = any(part.inline_data is not None for part in parts)
    return ModelResponse(
        text, returned_images(parts), _no_image(response, bool(text), has_inline_data)
    )


def returned_images(parts: Iterable[types.Part]) -> tuple[ReturnedImage, ...]:
    """The images among a response's parts, the model's thoughts aside."""
    return tuple(
        ReturnedImage(part.inline_data.data, part.inline_data.mime_type or "")
        for part in parts
        if not part.thought and part.inline_data is not None and part.inline_data.data is not None
    )


def _no_image(
    response: types.GenerateContentResponse, has_text: bool, has_inline_data: bool
) -> tuple[NoImageKind, str]:
    """Why a response gave no image to save, as far as the response says.

    A blocked prompt names its reason in prompt_feedback, and a model that
    stopped early in the candidate's finish_reason. A model that answers in
    words alone finishes normally (seen December 2026). An answer with no
    candidate in it at all is what the SDK makes of a body that is empty or
    holds something else (seen against a local transport, December 2026).
    """
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        reason = f"the prompt was blocked ({feedback.block_reason.name})"
        return NoImageKind.BLOCKED, _with_message(reason, feedback.block_reason_message)
    candidate = response.candidates[0] if response.candidates else None
    if candidate is None:
        return NoImageKind.EMPTY, "the API's answer held nothing"
    if candidate.finish_reason not in (None, types.FinishReason.STOP):
        reason = f"the model stopped ({candidate.finish_reason.name})"
        return NoImageKind.STOPPED, _with_message(reason, candidate.finish_message)
    if has_inline_data:
        return NoImageKind.UNREADABLE, "what the model returned could not be read as an image"
    if has_text:
        return NoImageKind.TEXT_ONLY, "the model answered in words alone"
    return NoImageKind.UNEXPLAINED, "the model gave no reason"


def _with_message(reason: str, message: str | None) -> str:
    return f"{reason}: {message.strip().rstrip('.')}" if message and message.strip() else reason
