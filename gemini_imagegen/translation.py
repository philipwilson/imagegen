"""Between an ImageRequest and the SDK: what is sent for one, and what a response says.

Nothing here sends anything or writes a file: execution.py sends what these
functions build, and nothing past them sees the SDK's response.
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
            that came empty, or without its data, is among them: it still
            has a place in their order.
        no_image: Why no image came of it, as far as the response says, as a
            kind and a sentence. It is what to report if none of images is
            saved, and says so whether or not there are any.
    """

    text: tuple[str, ...]
    images: tuple[ReturnedImage, ...]
    no_image: tuple[NoImageKind, str]


def read_response(response: types.GenerateContentResponse) -> ModelResponse:
    """response as a ModelResponse: the one place the SDK's response is taken apart.

    One candidate is all that is ever asked for. Should there be more, what
    each holds is kept, in their order: it was paid for.

    Raises UnreadableResponseError for an answer with neither a candidate
    nor a reason the prompt was blocked. That is not the model's word that
    there is no image but an answer that is no answer: the SDK makes the
    same of an empty body, and of one that holds an error with the status
    of a success, and keeps nothing to tell them apart by (seen against a
    local transport, December 2026).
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
        # One that came without its data is among them, empty: it was still an
        # image the model returned, and has its place in their order.
        ReturnedImage(part.inline_data.data or b"", part.inline_data.mime_type or "", place)
        for place, part in parts
        if part.inline_data is not None
    )
    return ModelResponse(text, images, _no_image(response, bool(text), bool(images)))


def _blocked(response: types.GenerateContentResponse) -> str | None:
    """That the prompt was blocked, and why, if the response says so by a reason or a message."""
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
    """Why a response gave no image to save, as far as the response says.

    A blocked prompt names its reason in prompt_feedback, and a model that
    stopped early in the finish_reason of the candidate it stopped in. A
    model that answers in words alone finishes normally (seen December 2026).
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
