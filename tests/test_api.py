"""Tests of how a failed call to the API becomes an ApiError.

test_core.py tests which later requests a failure stops, and test_sdk.py what the SDK
sends and returns.
"""

import importlib
import importlib.util
from types import SimpleNamespace
from unittest.mock import Mock

import google.auth.exceptions
import pytest
from google.genai import errors

from gemini_imagegen import ImageRequest
from gemini_imagegen.api import Api, ApiError, _message_of, connected
from tests.helpers import fake_client


def failing(error: BaseException) -> Api:
    """Return an Api whose every call raises error."""
    client = Mock(vertexai=False)
    client.models = SimpleNamespace(generate_content=Mock(side_effect=error))
    return Api(client)


def _transport_failures() -> list[Exception]:
    names = [name for name in ("httpx2", "httpx") if importlib.util.find_spec(name)]
    return [importlib.import_module(name).ConnectError("no route") for name in names]


@pytest.mark.parametrize(
    "error",
    [
        errors.ServerError(500, {}),
        errors.UnknownApiResponseError("not JSON"),
        google.auth.exceptions.RefreshError("expired"),
        TimeoutError(),
        *_transport_failures(),
    ],
    ids=lambda error: f"{type(error).__module__}.{type(error).__name__}",
)
def test_what_fails_outside_the_program_is_an_api_error(error):
    api = failing(error)
    with pytest.raises(ApiError) as exc:
        list(api.ask(ImageRequest("a cat"), []))
    assert exc.value.__cause__ is error
    assert api.calls == 1


def test_a_bug_is_not_an_api_error():
    with pytest.raises(RuntimeError, match="a bug"):
        list(failing(RuntimeError("a bug")).ask(ImageRequest("a cat"), []))


def test_a_client_that_was_passed_in_is_left_open():
    client, _ = fake_client()
    with connected(client):
        pass
    assert client.closed == 0


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            errors.ClientError(
                400,
                {
                    "error": {
                        "code": 400,
                        "message": "API key not valid.\nPlease pass a valid API key.",
                        "status": "INVALID_ARGUMENT",
                        "details": [{"reason": "API_KEY_INVALID"}],
                    }
                },
            ),
            "The API answered HTTP 400 INVALID_ARGUMENT: "
            "API key not valid. Please pass a valid API key.",
        ),
        # The SDK stores an answer that is not JSON in this form.
        (
            errors.ServerError(502, {"message": "<html>\n" * 500, "status": "Bad Gateway"}),
            "The API answered HTTP 502 Bad Gateway: " + ("<html> " * 143)[:1000] + "...",
        ),
        (errors.ClientError(404, {"detail": "no such path"}), "{'detail': 'no such path'}"),
        (
            errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}}),
            "The API answered HTTP 400 INVALID_ARGUMENT",
        ),
        (
            errors.ClientError(
                400, {"error": {"message": "\x1b[2Jcaf\N{COMBINING ACUTE ACCENT}\0"}}
            ),
            "The API answered HTTP 400: \\x1b[2Jcaf\N{COMBINING ACUTE ACCENT}\\x00",
        ),
        (errors.ServerError(500, {}), "The API answered HTTP 500"),
        (
            google.auth.exceptions.RefreshError(
                "invalid_client: The client was not found.", {"error": "invalid_client"}
            ),
            "invalid_client: The client was not found.",
        ),
        (google.auth.exceptions.RefreshError("bad\n\x1b[2J", {}), "bad \\x1b[2J"),
        (google.auth.exceptions.TransportError(OSError("no route")), "no route"),
        (google.auth.exceptions.TransportError(""), "TransportError"),
        (TimeoutError(), "TimeoutError"),
        (OSError(28, "No space left on device"), "[Errno 28] No space left on device"),
    ],
)
def test_a_message_leaves_out_the_raw_answer(error, message):
    assert _message_of(error).removeprefix("The API answered HTTP 404: ") == message
