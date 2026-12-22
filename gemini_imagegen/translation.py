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
    """Convert the SDK's response into a ModelResponse.

    Only one candidate is ever requested, but any others are read too.

    Raises UnreadableResponseError if the prompt was not blocked and every
    candidate is empty. The SDK returns that for an empty body, and for an error
    sent with a success status, without saying which (seen against a local
    transport, December 2026).
    """
    candidates = response.candidates or []
    if _blocked(response) is None and all(_is_empty(candidate) for candidate in candidates):
        raise UnreadableResponseError(
            "The API's answer held nothing: no response from the model, and no reason for there "
            "being none"
        )
    text: list[str] = []
    images: list[ReturnedImage] = []
    for place, candidate in enumerate(candidates):
        for part in _parts_of(candidate):
            if part.thought:
                continue
            if part.text:
                text.append(part.text)
            if part.inline_data is not None:
                # Keep a part without data, so that positions stay correct.
                data, mime_type = part.inline_data.data or b"", part.inline_data.mime_type or ""
                images.append(ReturnedImage(data, mime_type, place))
    return ModelResponse(tuple(text), tuple(images), _no_image(response, bool(text), bool(images)))


def _parts_of(candidate: types.Candidate) -> list[types.Part]:
    """Return candidate's parts, without any that have no field filled in."""
    parts = (candidate.content and candidate.content.parts) or []
    return [part for part in parts if any(value for _, value in part)]


def _is_empty(candidate: types.Candidate) -> bool:
    """Return whether candidate holds nothing and does not say how the model finished."""
    finished = candidate.finish_reason is types.FinishReason.STOP
    return not finished and not _parts_of(candidate) and _stopped(candidate) is None


def _blocked(response: types.GenerateContentResponse) -> str | None:
    """Return why the prompt was blocked, or None if the response does not say it was."""
    feedback = response.prompt_feedback
    if feedback is None:
        return None
    return _explained(
        "the prompt was blocked", feedback.block_reason, feedback.block_reason_message
    )


def _stopped(candidate: types.Candidate) -> str | None:
    """Return why the model stopped early, or None if candidate does not say it did."""
    if candidate.finish_reason is types.FinishReason.STOP:
        return None
    return _explained("the model stopped", candidate.finish_reason, candidate.finish_message)


def _explained(
    event: str, code: types.BlockedReason | types.FinishReason | None, message: str | None
) -> str | None:
    """Return event with its code and message, or None if both are blank.

    The SDK accepts any code, including a blank one. BLOCKED_REASON_UNSPECIFIED is
    not blank: it still says that the prompt was blocked.
    """
    name = "" if code is None else code.name.strip()
    details = (message or "").strip().rstrip(".")
    if not name and not details:
        return None
    if name:
        event += f" ({name})"
    if details:
        event += f": {details}"
    return event


def _no_image(
    response: types.GenerateContentResponse, has_text: bool, has_inline_data: bool
) -> tuple[NoImageKind, str]:
    """Return why a response has no usable image, as a kind and a sentence.

    An answer with only text has a normal finish_reason (seen December 2026).
    """
    blocked = _blocked(response)
    if blocked is not None:
        return NoImageKind.BLOCKED, blocked
    for candidate in response.candidates or ():
        stopped = _stopped(candidate)
        if stopped is not None:
            return NoImageKind.STOPPED, stopped
    if has_inline_data:
        return NoImageKind.UNREADABLE, "what the model returned could not be read as an image"
    if has_text:
        return NoImageKind.TEXT_ONLY, "the model answered in words alone"
    return NoImageKind.UNEXPLAINED, "the model gave no reason"
