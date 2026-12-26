"""Reads the API's answer to a request, which is JSON."""

import base64
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from .result import NoImage, NoImageKind

__all__ = ["Answer", "ReturnedImage", "UnreadableAnswerError", "one_line", "read_answer"]

# The finishReason of a model that finished normally. An answer that holds only words
# has it too (seen December 2026).
_FINISHED = "STOP"
# An answer with this finishReason, or with none, goes on in another response if it has a
# continuationToken. The SDK's rule is the same (google-genai 3.9, December 2026).
_CONTINUES = ("CONTINUATION", None)
# Fields that say something about a part, and are not its content.
_ABOUT_A_PART = ("thought", "thoughtSignature")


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
        cut_short: That the prompt was blocked or the model stopped, and why, if so.
        continuation: The token to ask for the rest of the answer with. Empty if this is
            all of it.
        unknown: The names of the fields in parts that are neither text nor an image.
    """

    text: tuple[str, ...] = ()
    images: tuple[ReturnedImage, ...] = ()
    cut_short: NoImage | None = None
    continuation: bytes = b""
    unknown: tuple[str, ...] = ()

    @property
    def no_image(self) -> NoImage:
        """Why there is no usable image. Only relevant if no image can be saved."""
        if self.cut_short is not None:
            return self.cut_short
        if self.images:
            return NoImage(
                NoImageKind.UNREADABLE, "what the model returned could not be read as an image"
            )
        if self.unknown:
            names = one_line(", ".join(dict.fromkeys(self.unknown)))
            return NoImage(
                NoImageKind.UNREADABLE, f"the model returned something of an unknown kind ({names})"
            )
        if self.text:
            return NoImage(NoImageKind.TEXT_ONLY, "the model answered in words alone")
        return NoImage(NoImageKind.UNEXPLAINED, "the model gave no reason")

    def followed_by(self, rest: "Answer") -> "Answer":
        """Return this answer and the rest of it as one."""
        return replace(
            rest,
            text=self.text + rest.text,
            images=self.images + rest.images,
            unknown=self.unknown + rest.unknown,
        )


def read_answer(body: str) -> Answer:
    """Read the body of an answer that the API sent with a success status.

    Only one candidate is ever requested, but any others are read too.

    Raises UnreadableAnswerError if the body is not JSON, is not laid out as a
    response, or holds nothing: neither anything from the model nor a reason why
    there is nothing.
    """
    try:
        decoded = json.loads(body or "null")
    except (ValueError, RecursionError) as e:  # also for a very long number, or deep nesting
        raise UnreadableAnswerError(f"The API's answer could not be read as JSON: {e}") from e
    answer = _object(decoded, "the answer")
    feedback = _object(answer.get("promptFeedback"), "promptFeedback")
    blocked = _explained(
        "the prompt was blocked",
        _text(feedback, "blockReason"),
        _text(feedback, "blockReasonMessage"),
    )
    text: list[str] = []
    images: list[ReturnedImage] = []
    unknown: list[str] = []
    stopped: list[str] = []
    continuation = b""
    is_empty = blocked is None
    for index, candidate in enumerate(_objects(answer.get("candidates"), "candidates")):
        content = _object(candidate.get("content"), "content")
        parts = [part for part in _objects(content.get("parts"), "parts") if _holds_anything(part)]
        finish_reason = _text(candidate, "finishReason")
        if candidate.get("finishReason") in _CONTINUES and index == 0:
            continuation = _bytes(candidate, "continuationToken")
        if finish_reason != _FINISHED and not continuation:
            stop = _explained("the model stopped", finish_reason, _text(candidate, "finishMessage"))
            stopped += [] if stop is None else [stop]
        if parts or stopped or continuation or finish_reason == _FINISHED:
            is_empty = False
        for part in parts:
            if _flag(part, "thought"):
                continue
            words, blob = _text(part, "text"), part.get("inlineData")
            if words:
                text.append(words)
            if blob is not None:
                images.append(_image(_object(blob, "inlineData"), index))
            if not words and blob is None:
                unknown += [name for name in _filled(part) if name not in _ABOUT_A_PART]
    if is_empty:
        raise UnreadableAnswerError(
            "The API's answer held nothing: no response from the model, and no reason for there "
            "being none"
        )
    cut_short = None
    if blocked is not None:
        cut_short = NoImage(NoImageKind.BLOCKED, blocked)
    elif stopped:
        cut_short = NoImage(NoImageKind.STOPPED, stopped[0])
    return Answer(tuple(text), tuple(images), cut_short, continuation, tuple(unknown))


def one_line(text: str) -> str:
    """Return text from an answer on one line, with its control characters escaped.

    They could change what a terminal shows.
    """
    return "".join(
        letter if letter.isprintable() else letter.encode("unicode_escape").decode()
        for letter in " ".join(text.split())
    )


def _explained(event: str, code: str, message: str) -> str | None:
    """Return event with its code and message, or None if both are blank.

    BLOCKED_REASON_UNSPECIFIED is not blank: it still says that the prompt was blocked.
    """
    code, message = one_line(code), one_line(message).rstrip(".")
    if not code and not message:
        return None
    return f"{event}{code and f' ({code})'}{message and f': {message}'}"


def _image(blob: Mapping[str, Any], candidate: int) -> ReturnedImage:
    return ReturnedImage(_bytes(blob, "data"), _text(blob, "mimeType"), candidate)


def _filled(part: Mapping[str, Any]) -> list[str]:
    """Return the names of the fields that have a value."""
    return [name for name, value in part.items() if value not in (None, "")]


def _holds_anything(part: Mapping[str, Any]) -> bool:
    return any(name != "thought" for name in _filled(part))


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


def _flag(holder: Mapping[str, Any], key: str) -> bool:
    value = holder.get(key)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise _wrong_type(value, key)
    return value


def _bytes(holder: Mapping[str, Any], key: str) -> bytes:
    # The SDK reads both alphabets of base64, and does not need the padding.
    text = _text(holder, key).translate(str.maketrans("-_", "+/"))
    try:
        return base64.b64decode(text + "=" * (-len(text) % 4), validate=True)
    except ValueError as e:
        raise UnreadableAnswerError(f"The API's answer could not be read: {e} (in {key})") from e


def _wrong_type(value: object, where: str) -> UnreadableAnswerError:
    return UnreadableAnswerError(
        "The API's answer could not be read: it is not laid out as a response is "
        f"({type(value).__name__} in {where})"
    )
