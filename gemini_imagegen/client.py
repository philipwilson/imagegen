"""Authentication: build the genai client from the environment.

Only the environment is read; the CLI is what loads a .env file into it.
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

# Where an API key is looked for; the first that is set wins. The first name
# is this package's own, the other two are the ones the SDK reads, in its order.
API_KEY_VARIABLES = ("GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")
# How long one request may take. The SDK sets no limit of its own, so a
# stalled connection would wait for ever. It also sends the limit to the
# server as the request's deadline, which the Gemini API accepted at this
# length (verified December 2026); a 4K image took under a minute.
REQUEST_TIMEOUT_SECONDS = 600


def _transport_errors() -> tuple[type[Exception], ...]:
    """Base error of each HTTP library the SDK can use (httpx2, or httpx as an extra).

    The SDK lets connection failures and timeouts from its transport through
    unwrapped, so they are not APIError. Which library is installed is the
    SDK's business, hence the lookup by name.
    """
    found = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).HTTPError)
        except ImportError:
            continue
    return tuple(found)


# What a call through the client can raise for reasons outside this program:
# the API refusing or failing a request (two of the SDK's errors do not derive
# from APIError), authentication, and the network.
CLIENT_ERRORS: tuple[type[Exception], ...] = (
    genai_errors.APIError,
    genai_errors.UnknownApiResponseError,
    genai_errors.ContinuationInterruptedError,
    google.auth.exceptions.GoogleAuthError,
    *_transport_errors(),
)


def create_client() -> genai.Client:
    """Create a Gemini client using the first available auth method.

    1. API key from the first of API_KEY_VARIABLES that is set (Gemini
       Developer API), unless GOOGLE_GENAI_USE_VERTEXAI is 'true' or '1',
       which forces Vertex AI.
    2. Application Default Credentials via the Vertex AI backend
       (set up with `gcloud auth application-default login`).

    A request through the client fails after REQUEST_TIMEOUT_SECONDS.

    Raises CredentialsError if neither is available.
    """
    # The values the SDK itself takes for yes.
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
    """client for the block, and closed after it.

    A close that fails is warned about and no more: by then the block has
    returned or raised what it came to, which the failure must not replace.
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
