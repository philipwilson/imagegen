"""Chooses the credentials and creates the genai client.

This module reads the environment, but no .env file. The CLI reads that.
"""

import importlib
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager

import google.auth
import google.auth.exceptions
from google import genai
from google.auth.credentials import with_scopes_if_required
from google.genai import errors as genai_errors
from google.genai import types

from .errors import CredentialsError

__all__ = [
    "API_KEY_VARIABLES",
    "CLIENT_ERRORS",
    "REQUEST_TIMEOUT_SECONDS",
    "api_key_problem",
    "closed_afterwards",
    "create_client",
    "environment_decides",
]

log = logging.getLogger(__name__)

# Environment variables that can hold an API key, in order of precedence. The
# first is this package's own. The SDK reads the other two, in the same order.
API_KEY_VARIABLES = ("GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")
# The SDK's two names for the setting that selects Vertex AI. As in the SDK, the first
# one that is set decides, and only these values mean yes (google-genai 3.9, December
# 2026).
_VERTEX_VARIABLES = ("GOOGLE_GENAI_USE_ENTERPRISE", "GOOGLE_GENAI_USE_VERTEXAI")
_YES = ("true", "1")
# Names a file with Application Default Credentials.
_ADC_FILE_VARIABLE = "GOOGLE_APPLICATION_CREDENTIALS"
# The scope that the SDK asks for when it loads the credentials itself. Without it, a
# service account's token request names no scope (seen against a local server,
# December 2026).
_VERTEX_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
# The limit for one request. The SDK sets none by default, so a stalled connection
# would hang. The SDK also sends it to the server as a deadline, which the Gemini
# API accepted at this length (verified December 2026). A 4K image took under a
# minute.
REQUEST_TIMEOUT_SECONDS = 600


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


# What a call through the client can raise for reasons outside this program. The
# second and third are SDK errors that do not derive from APIError.
CLIENT_ERRORS: tuple[type[Exception], ...] = (
    genai_errors.APIError,
    genai_errors.UnknownApiResponseError,
    genai_errors.ContinuationInterruptedError,
    google.auth.exceptions.GoogleAuthError,
    *_transport_errors(),
)


# What loading Application Default Credentials can raise for a bad file. An OSError
# means that it cannot be read, and an AttributeError or a TypeError that its JSON has
# the wrong structure (seen with google-auth 2.63, December 2026).
_ADC_FAILURES = (
    google.auth.exceptions.GoogleAuthError,
    OSError,
    AttributeError,
    TypeError,
)


def create_client(api_key: str | None = None) -> genai.Client:
    """Create a client from the first credentials found.

    1. An API key (Gemini Developer API): api_key if given, or else the first
       variable in API_KEY_VARIABLES that is not blank. Neither is used if the
       environment selects Vertex AI.
    2. Application Default Credentials (Vertex AI), which
       `gcloud auth application-default login` sets up.

    Requests time out after REQUEST_TIMEOUT_SECONDS. Raises CredentialsError if
    there are no credentials, or if those found cannot be used. A bad api_key is
    never replaced by the environment's key, which could be billed to someone else.
    """
    if api_key is not None and not (isinstance(api_key, str) and api_key.strip()):
        raise CredentialsError("api_key must be a string that is not blank")
    http_options = types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000)
    vertex_variable = _vertex_variable()
    # Always pass vertexai. Otherwise the SDK would decide it from the environment.
    if vertex_variable is None:
        key = _key_in_environment() if api_key is None else _checked("api_key", api_key)
        if key is not None:
            return genai.Client(vertexai=False, api_key=key, http_options=http_options)

    try:
        credentials, adc_project = google.auth.default()
    except _ADC_FAILURES as e:
        raise CredentialsError(_adc_message(e, vertex_variable)) from e
    # Not passed to default(), which would then look some projects up online.
    credentials = with_scopes_if_required(  # type: ignore[no-untyped-call]
        credentials, [_VERTEX_SCOPE]
    )

    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or adc_project
    if not project:
        raise CredentialsError(
            "Application Default Credentials found, but no project is set. "
            "Set GOOGLE_CLOUD_PROJECT or run "
            "`gcloud auth application-default set-quota-project PROJECT_ID`."
        )

    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
    return genai.Client(
        vertexai=True,
        project=project,
        location=location,
        credentials=credentials,
        http_options=http_options,
    )


def environment_decides() -> bool:
    """Return whether the environment selects Vertex AI or holds an API key."""
    return _vertex_variable() is not None or _api_key_variable() is not None


def api_key_problem(key: str) -> str | None:
    """Return why key cannot be an API key, or None if it can. Never quotes the key.

    The HTTP library cannot send most other characters. Its error for a line break
    quotes the whole key (seen with httpx2 2.18, December 2026).
    """
    if key.isascii() and key.isprintable():
        return None
    return "it has a character that is not printable ASCII, so it is not an API key"


def _vertex_variable() -> str | None:
    """Return the variable that selects Vertex AI, or None if it is not selected."""
    for name in _VERTEX_VARIABLES:
        value = os.environ.get(name)
        if value is not None:
            return name if value.lower() in _YES else None
    return None


def _api_key_variable() -> str | None:
    """Return the first variable that holds an API key, or None if none does."""
    return next((name for name in API_KEY_VARIABLES if os.environ.get(name, "").strip()), None)


def _key_in_environment() -> str | None:
    name = _api_key_variable()
    return None if name is None else _checked(name, os.environ[name])


def _checked(source: str, key: str) -> str:
    """Return key without surrounding whitespace.

    Raises CredentialsError, which names source, if it cannot be an API key.
    """
    key = key.strip()
    problem = api_key_problem(key)
    if problem is not None:
        raise CredentialsError(f"Cannot use {source}: {problem}")
    return key


def _adc_message(error: Exception, vertex_variable: str | None) -> str:
    """Return the message for Application Default Credentials that cannot be loaded."""
    found = f"{vertex_variable} asks for Vertex AI" if vertex_variable else "No API key is set"
    path = os.environ.get(_ADC_FILE_VARIABLE)
    if path:
        return (
            f"{found}, and the file that {_ADC_FILE_VARIABLE} names cannot be used: "
            f"{_reason(path, error)}"
        )
    if isinstance(error, OSError):
        return (
            f"{found}, and the file with the Application Default Credentials cannot be "
            f"read ({error.strerror})"
        )
    if vertex_variable:
        return (
            f"{found}, but no Application Default Credentials were found. Run "
            "`gcloud auth application-default login`, or unset "
            f"{vertex_variable} to use an API key."
        )
    return (
        f"No credentials found. Either set {API_KEY_VARIABLES[0]} "
        "(get a key at https://aistudio.google.com/apikey) or run "
        "`gcloud auth application-default login` to use Application "
        "Default Credentials."
    )


def _reason(path: str, error: Exception) -> str:
    """Return why the credentials file at path cannot be used.

    Leaves out google-auth's own message, which can quote what is in the file (seen
    with google-auth 2.63, December 2026). Leaves out path too, because the variable
    could hold the credentials themselves by mistake.
    """
    if isinstance(error, OSError):
        return f"it cannot be read ({error.strerror})"
    if not os.path.exists(path):  # noqa: PTH110 - Path.exists() raises for a long name
        return "it does not exist"
    return "it does not hold valid credentials"


_CLOSE_FAILURES: tuple[type[Exception], ...] = (*CLIENT_ERRORS, OSError)


@contextmanager
def closed_afterwards(client: genai.Client) -> Iterator[genai.Client]:
    """Yield client and close it afterwards.

    A failure to close is only logged, so that it cannot hide the block's outcome.
    """
    try:
        yield client
    finally:
        try:
            client.close()
        except _CLOSE_FAILURES as e:
            log.warning(
                "Could not close the connection to the API: %s.", str(e) or type(e).__name__
            )
