"""Converts requests and responses to and from SDK types.

No other module reads the SDK's response.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from google.genai import types

from .errors import UnreadableResponseError
from .inputs import Input
from .output import ReturnedImage
from .parts import input_part, mask_edit_parts
from .request import ImageRequest
from .result import NoImageKind

__all__ = ["ModelResponse", "build_config", "build_contents", "read_response"]

# With an API key, ImageConfig.background, ImageConfig.task and Part.image_metadata
# (mask editing) need this API version. The default version answers HTTP 400
# "Unknown name" (verified December 2026). Vertex AI accepted background and task
# without it; mask editing and upscaling have not been tried there.
_PREVIEW_API_VERSION = "v1alpha"


def build_config(request: ImageRequest, *, vertexai: bool) -> types.GenerateContentConfig:
    """Return the SDK's generation config for request."""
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
    """Return the prompt, unless upscaling, followed by the inputs as parts.

    read_input and read_mask_edit read the files. A caller with several requests
    can pass cached versions. Raises RequestError for an unusable file.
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
    """The contents of a response, without the model's thoughts.

    Attributes:
        text: The text parts, in order.
        images: The image parts, in order. Parts without data are included, so
            that positions stay correct.
        no_image: Why there is no usable image, as a kind and a sentence. Always
            set, but only relevant if no image is saved.
    """

    text: tuple[str, ...]
    images: tuple[ReturnedImage, ...]
    no_image: tuple[NoImageKind, str]


def read_response(response: types.GenerateContentResponse) -> ModelResponse:
    """Convert the SDK's response into a ModelResponse.

    Only one candidate is ever requested, but any others are read too.

    Raises UnreadableResponseError if there is neither a candidate nor a blocked
    prompt. The SDK returns that for an empty body, and for an error sent with a
    success status, without saying which (seen against a local transport,
    December 2026).
    """
    candidates = response.candidates or []
    if not candidates and _blocked(response) is None:
        raise UnreadableResponseError(
            "The API's answer held nothing: no response from the model, and no reason for there "
            "being none"
        )
    parts = [
        (place, part)
        for place, candidate in enumerate(candidates)
        for part in (candidate.content and candidate.content.parts) or ()
        if not part.thought
    ]
    text = tuple(part.text for _, part in parts if part.text)
    images = tuple(
        # Keep a part without data, so that positions stay correct.
        ReturnedImage(part.inline_data.data or b"", part.inline_data.mime_type or "", place)
        for place, part in parts
        if part.inline_data is not None
    )
    return ModelResponse(text, images, _no_image(response, bool(text), bool(images)))


def _blocked(response: types.GenerateContentResponse) -> str | None:
    """Return why the prompt was blocked, or None if the response does not say it was."""
    feedback = response.prompt_feedback
    if feedback is None:
        return None
    message = (feedback.block_reason_message or "").strip()
    if feedback.block_reason is not None:
        return _with_message(f"the prompt was blocked ({feedback.block_reason.name})", message)
    return _with_message("the prompt was blocked", message) if message else None


def _no_image(
    response: types.GenerateContentResponse, has_text: bool, has_inline_data: bool
) -> tuple[NoImageKind, str]:
    """Return why a response has no usable image, as a kind and a sentence.

    prompt_feedback explains why a prompt was blocked, and a candidate's
    finish_reason why the model stopped early. An answer with only text has a
    normal finish_reason (seen December 2026).
    """
    blocked = _blocked(response)
    if blocked is not None:
        return NoImageKind.BLOCKED, blocked
    for candidate in response.candidates or ():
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
