"""Reads the API's answer to a request, which is JSON."""

import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .result import NoImage, NoImageKind

__all__ = ["Answer", "ReturnedImage", "UnreadableAnswerError", "read_answer"]

# The finishReason of a model that finished normally. An answer that holds only words
# has it too (seen December 2026).
_FINISHED = "STOP"


class UnreadableAnswerError(Exception):
    """The API's answer is not a response from the model. The message says why."""


@dataclass(frozen=True)
class ReturnedImage:
    """An image part of an answer.

    Attributes:
        data: The image. Empty if the part had none.
        mime_type: What the API calls it.
        candidate: The index of the candidate that it came from.
    """

    data: bytes
    mime_type: str
    candidate: int = 0


@dataclass(frozen=True)
class Answer:
    """What the model returned, without its thoughts.

    Attributes:
        text: The text parts, in order.
        images: The image parts, in order. Parts without data are included, so
            that positions stay correct.
        no_image: Why there is no usable image. Always set, but only relevant if
            no image can be saved.
    """

    text: tuple[str, ...]
    images: tuple[ReturnedImage, ...]
    no_image: NoImage


def read_answer(body: str) -> Answer:
    """Read the body of an answer that the API sent with a success status.

    Only one candidate is ever requested, but any others are read too.

    Raises UnreadableAnswerError if the body is not JSON, is not laid out as a
    response, or holds nothing: neither anything from the model nor a reason why
    there is nothing.
    """
    try:
        answer = _object(json.loads(body or "null"), "the answer")
    except json.JSONDecodeError as e:
        raise UnreadableAnswerError(f"The API's answer was not JSON: {e}") from e
    feedback = _object(answer.get("promptFeedback"), "promptFeedback")
    blocked = _explained(
        "the prompt was blocked",
        _text(feedback, "blockReason"),
        _text(feedback, "blockReasonMessage"),
    )
    text: list[str] = []
    images: list[ReturnedImage] = []
    stopped: list[str] = []
    is_empty = blocked is None
    for index, candidate in enumerate(_objects(answer.get("candidates"), "candidates")):
        content = _object(candidate.get("content"), "content")
        parts = [part for part in _objects(content.get("parts"), "parts") if _holds_anything(part)]
        finish_reason = _text(candidate, "finishReason")
        if finish_reason != _FINISHED:
            stop = _explained("the model stopped", finish_reason, _text(candidate, "finishMessage"))
            stopped += [] if stop is None else [stop]
        if parts or stopped or finish_reason == _FINISHED:
            is_empty = False
        for part in parts:
            if part.get("thought"):
                continue
            if words := _text(part, "text"):
                text.append(words)
            if part.get("inlineData") is not None:
                images.append(_image(_object(part["inlineData"], "inlineData"), index))
    if is_empty:
        raise UnreadableAnswerError(
            "The API's answer held nothing: no response from the model, and no reason for there "
            "being none"
        )
    return Answer(tuple(text), tuple(images), _no_image(blocked, stopped, images, text))


def _no_image(
    blocked: str | None,
    stopped: Sequence[str],
    images: Sequence[ReturnedImage],
    text: Sequence[str],
) -> NoImage:
    """Return why an answer has no usable image."""
    if blocked is not None:
        return NoImage(NoImageKind.BLOCKED, blocked)
    if stopped:
        return NoImage(NoImageKind.STOPPED, stopped[0])
    if images:
        return NoImage(
            NoImageKind.UNREADABLE, "what the model returned could not be read as an image"
        )
    if text:
        return NoImage(NoImageKind.TEXT_ONLY, "the model answered in words alone")
    return NoImage(NoImageKind.UNEXPLAINED, "the model gave no reason")


def _explained(event: str, code: str, message: str) -> str | None:
    """Return event with its code and message, or None if both are blank.

    BLOCKED_REASON_UNSPECIFIED is not blank: it still says that the prompt was blocked.
    """
    code, message = code.strip(), message.strip().rstrip(".")
    if not code and not message:
        return None
    return f"{event}{code and f' ({code})'}{message and f': {message}'}"


def _image(blob: Mapping[str, Any], candidate: int) -> ReturnedImage:
    try:
        data = base64.b64decode(_text(blob, "data"), validate=True)
    except ValueError as e:
        raise UnreadableAnswerError(f"The API's answer could not be read: {e} (in data)") from e
    return ReturnedImage(data, _text(blob, "mimeType"), candidate)


def _holds_anything(part: Mapping[str, Any]) -> bool:
    return any(value not in (None, "", False) for value in part.values())


# These read one value of the answer. Each takes null for a value that is missing, and
# raises UnreadableAnswerError for one of another type.


def _object(value: object, where: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise _wrong_type(value, where)
    return value


def _objects(value: object, where: str) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise _wrong_type(value, where)
    return [_object(item, where) for item in value]


def _text(holder: Mapping[str, Any], key: str) -> str:
    value = holder.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise _wrong_type(value, key)
    return value


def _wrong_type(value: object, where: str) -> UnreadableAnswerError:
    return UnreadableAnswerError(
        "The API's answer could not be read: it is not laid out as a response is "
        f"({type(value).__name__} in {where})"
    )
