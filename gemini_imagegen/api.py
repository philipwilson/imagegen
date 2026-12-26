"""Sends requests to the Gemini API.

This module and client.py are the only ones that use the SDK. The rest of the package
hands over a request with its input parts, and gets Answers or an ApiError.
"""

import importlib
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from enum import Enum, auto
from time import sleep
from typing import TypeGuard

import google.auth.exceptions
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .answer import Answer, UnreadableAnswerError, one_line, read_answer
from .client import ApiKey, choose_client
from .parts import InputPart, Role
from .request import ImageRequest, Request, UpscaleRequest

__all__ = ["Api", "ApiError", "Reach", "connected"]

log = logging.getLogger(__name__)

# Statuses to retry: 429 (sending too fast) and 503 (model overloaded). The codes
# were checked against a local server (December 2026), because the live API cannot
# be made to return them on demand. Two waits make three attempts.
_RETRIED_STATUSES = (429, 503)
_RETRY_WAITS_SECONDS = (2, 8)
# Statuses that the next request to the same model would get too: the model is not open
# to this key (403), it does not exist (404), or its quota is used up (429). According to
# Google's docs, quotas are per model.
_MODEL_STATUSES = (403, 404, 429)
# With an API key, ImageConfig.background, ImageConfig.task and Part.image_metadata
# (mask editing) need this API version. The default version answers HTTP 400
# "Unknown name" (verified December 2026). Vertex AI accepted background and task
# without it; mask editing and upscaling have not been tried there.
_PREVIEW_API_VERSION = "v1alpha"
_LONGEST_API_MESSAGE = 1000
_REFERENCE_TYPES = {
    Role.BASE: types.ImageReferenceType.BASE_IMAGE,
    Role.MASK: types.ImageReferenceType.MASK,
}


def _transport_errors() -> tuple[type[Exception], ...]:
    """Return the base error of each installed HTTP library that the SDK can use.

    The SDK does not wrap connection failures and timeouts in its own errors.
    """
    found = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).HTTPError)
        except ImportError:
            continue
    return tuple(found)


# What a call through the client can raise for reasons outside this program, apart
# from an APIError. The first is an SDK error that does not derive from that.
_CALL_FAILURES: tuple[type[Exception], ...] = (
    genai_errors.UnknownApiResponseError,
    google.auth.exceptions.GoogleAuthError,
    *_transport_errors(),
    OSError,
)
_CLOSE_FAILURES: tuple[type[Exception], ...] = (genai_errors.APIError, *_CALL_FAILURES)


class Reach(Enum):
    """Which later requests would fail for the same reason as this one."""

    REQUEST = auto()  # none that is known of
    MODEL = auto()  # those to the same model
    ALL = auto()


class ApiError(Exception):
    """A request failed: the API refused it, gave no usable answer or was not reached.

    The message is for display. __cause__ is the underlying error.
    """

    def __init__(self, message: str, reach: Reach = Reach.REQUEST) -> None:
        super().__init__(message)
        self.reach = reach


class Api:
    """The Gemini API, reached through a client.

    calls counts the calls made so far, including those that failed.
    """

    def __init__(self, client: genai.Client) -> None:
        self._client = client
        self.calls = 0

    def ask(
        self, request: Request, parts: Sequence[InputPart], place: str = ""
    ) -> Iterator[Answer]:
        """Send a request, and yield the answer. Sends it again if the API is too busy.

        The API can split an answer over several responses. Each one is yielded when it
        arrives, so that those before a failure are not lost.

        parts are the request's inputs, from read_inputs(). place identifies the request
        in the warning before each retry. Raises ApiError.
        """
        config = _config(request, vertexai=bool(self._client.vertexai))
        contents: list[types.PartUnionDict] = []
        if isinstance(request, ImageRequest):
            contents.append(request.prompt)
        contents.extend(_part(part) for part in parts)
        # The SDK would follow the tokens itself if it read the answers (google-genai 3.9,
        # December 2026). The API has not been seen to split an answer that has an image.
        followed = set()
        while True:
            answer = self._answer_to(request, contents, config, place)
            yield answer
            if not answer.continuation:
                return
            if answer.continuation in followed:
                raise ApiError("The API's answer has no end: it goes on where it already went on")
            followed.add(answer.continuation)
            config.continuation_token = answer.continuation

    def _answer_to(
        self,
        request: Request,
        contents: list[types.PartUnionDict],
        config: types.GenerateContentConfig,
        place: str,
    ) -> Answer:
        """Send a request until the API is not too busy to answer it. Raises ApiError."""
        waits = iter(_RETRY_WAITS_SECONDS)
        while True:
            self.calls += 1
            try:
                response = self._client.models.generate_content(
                    model=request.model_id, contents=contents, config=config
                )
                break
            except genai_errors.APIError as e:
                wait = next(waits, None)
                if wait is None or e.code not in _RETRIED_STATUSES:
                    raise ApiError(_message_of(e), _reach_of(e)) from e
                log.warning(
                    "Request%s was refused (HTTP %d); sending it again in %d seconds.",
                    place,
                    e.code,
                    wait,
                )
                sleep(wait)
            except _CALL_FAILURES as e:
                raise ApiError(_message_of(e), _reach_of(e)) from e
        http = response.sdk_http_response
        try:
            return read_answer((http and http.body) or "")
        except UnreadableAnswerError as e:
            raise ApiError(str(e)) from e


@contextmanager
def connected(
    client: genai.Client | None = None, find_key: Callable[[], ApiKey | None] | None = None
) -> Iterator[Api]:
    """Yield an Api that uses client.

    If client is None, one is created by choose_client(find_key), which can raise
    CredentialsError, and closed afterwards. A failure to close it is only logged, so
    that it cannot hide the block's outcome.
    """
    if client is not None:
        yield Api(client)
        return
    created = choose_client(find_key)
    try:
        yield Api(created)
    finally:
        try:
            created.close()
        except _CLOSE_FAILURES as e:
            log.warning("Could not close the connection to the API: %s.", _message_of(e))


def _config(request: Request, *, vertexai: bool) -> types.GenerateContentConfig:
    """Return the SDK's generation config for request."""
    image = types.ImageConfig(image_size=request.image_size)
    config = types.GenerateContentConfig(
        response_modalities=list(request.spec.response_modalities),
        temperature=request.temperature,
        # Leaves reading the answer to answer.py. What the SDK raises for an answer that
        # it cannot read is no different from a bug (google-genai 3.9, December 2026).
        should_return_http_response=True,
    )
    if request.thinking_level is not None:
        config.thinking_config = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel[request.thinking_level.upper()]
        )
    if isinstance(request, UpscaleRequest):
        image.task = types.ImageTask.UPSCALE
        uses_preview_fields = True
    else:
        image.aspect_ratio = request.effective_aspect_ratio
        if request.transparent:
            image.background = types.Background.TRANSPARENT
        if request.svg:
            image.task = types.ImageTask.SVG_LAYERING
        if request.google_search:
            config.tools = [types.Tool(google_search=types.GoogleSearch())]
        uses_preview_fields = request.transparent or request.svg or request.mask is not None
    config.image_config = image
    if uses_preview_fields and not vertexai:
        config.http_options = types.HttpOptions(api_version=_PREVIEW_API_VERSION)
    return config


def _part(part: InputPart) -> types.Part:
    if part.uri is not None:
        return types.Part(file_data=types.FileData(file_uri=part.uri, mime_type=part.mime_type))
    metadata = None
    if part.role is not None:
        metadata = types.ImageMetadata(reference_type=_REFERENCE_TYPES[part.role])
    blob = types.Blob(data=part.data, mime_type=part.mime_type)
    return types.Part(inline_data=blob, image_metadata=metadata)


def _reach_of(error: Exception) -> Reach:
    if isinstance(error, google.auth.exceptions.GoogleAuthError):
        # Without a token, no request can be sent. Getting one can also fail for a moment.
        passing = isinstance(error, google.auth.exceptions.TransportError) or error.retryable
        return Reach.REQUEST if passing else Reach.ALL
    if not isinstance(error, genai_errors.APIError):
        return Reach.REQUEST
    # 401 is about the credentials. The API answers a key that is not valid with 400 and
    # this reason (seen December 2026).
    if error.code == 401 or "API_KEY_INVALID" in _reasons_in(error.details):
        return Reach.ALL
    return Reach.MODEL if error.code in _MODEL_STATUSES else Reach.REQUEST


def _message_of(error: Exception) -> str:
    """Return an error's message for display, or its type's name if it has none.

    The text of an API error holds the whole answer as a Python dict, and that of a
    google-auth error can be a tuple (google-genai 3.9 and google-auth 2.63, December
    2026). Only the message in them is returned, on one line.
    """
    if isinstance(error, genai_errors.APIError):
        answered = one_line(f"The API answered HTTP {error.code} {error.status or ''}")
        message = one_line(str(error.message or ""))
        if not message and not _is_googles(error.details):
            # Such as a proxy's answer, which has nothing else to show.
            message = one_line(str(error.details or ""))
        if len(message) > _LONGEST_API_MESSAGE:  # a proxy's whole error page, for one
            message = f"{message[:_LONGEST_API_MESSAGE]}..."
        return f"{answered}: {message}" if message else answered
    if isinstance(error, google.auth.exceptions.GoogleAuthError) and error.args:
        return one_line(str(error.args[0])) or type(error).__name__
    return str(error) or type(error).__name__


def _reasons_in(answer: object) -> list[object]:
    """Return the reasons that an error's answer gives for programs to test."""
    details = answer["error"].get("details") if _is_googles(answer) else None
    if not isinstance(details, list):
        return []
    return [detail.get("reason") for detail in details if isinstance(detail, dict)]


def _is_googles(answer: object) -> TypeGuard[dict[str, dict[str, object]]]:
    """Return whether an error's answer has the layout of Google's APIs."""
    return isinstance(answer, dict) and isinstance(answer.get("error"), dict)
