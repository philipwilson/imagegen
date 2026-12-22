"""Creates the genai client from environment variables.

This module does not read .env files. The CLI does.
"""

import importlib
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager

import google.auth
import google.auth.exceptions
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .errors import CredentialsError

__all__ = [
    "API_KEY_VARIABLES",
    "CLIENT_ERRORS",
    "REQUEST_TIMEOUT_SECONDS",
    "closed_afterwards",
    "create_client",
]

log = logging.getLogger(__name__)

# Environment variables that can hold an API key, in order of precedence. The
# first is this package's own. The SDK reads the other two, in the same order.
API_KEY_VARIABLES = ("GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")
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


def create_client() -> genai.Client:
    """Create a client from the first credentials found.

    1. An API key from API_KEY_VARIABLES (Gemini Developer API), unless
       GOOGLE_GENAI_USE_VERTEXAI is 'true' or '1'.
    2. Application Default Credentials (Vertex AI), which
       `gcloud auth application-default login` sets up.

    Requests time out after REQUEST_TIMEOUT_SECONDS. Raises CredentialsError if
    there are no credentials.
    """
    # The values that the SDK treats as true.
    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("true", "1")
    api_key = next(filter(None, map(os.environ.get, API_KEY_VARIABLES)), None)
    http_options = types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000)

    if api_key and not use_vertex:
        return genai.Client(api_key=api_key, http_options=http_options)

    try:
        credentials, adc_project = google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError as e:
        if use_vertex:
            raise CredentialsError(
                "GOOGLE_GENAI_USE_VERTEXAI asks for Vertex AI, but no Application Default "
                "Credentials were found. Run `gcloud auth application-default login`, or "
                "unset it to use an API key."
            ) from e
        raise CredentialsError(
            f"No credentials found. Either set {API_KEY_VARIABLES[0]} "
            "(get a key at https://aistudio.google.com/apikey) or run "
            "`gcloud auth application-default login` to use Application "
            "Default Credentials."
        ) from e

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
