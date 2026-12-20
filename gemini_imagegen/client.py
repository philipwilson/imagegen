"""Authentication: build the genai client from the environment.

Only the environment is read; the CLI is what loads a .env file into it.
"""

import importlib
import os

import google.auth
import google.auth.exceptions
from google import genai
from google.genai import errors as genai_errors

from .errors import CredentialsError

__all__ = ["API_KEY_VARIABLES", "CLIENT_ERRORS", "create_client"]

# Where an API key is looked for; the first that is set wins. The first name
# is this package's own, the other two are the ones the SDK reads, in its order.
API_KEY_VARIABLES = ("GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")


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
       Developer API), unless GOOGLE_GENAI_USE_VERTEXAI is set to force
       Vertex AI.
    2. Application Default Credentials via the Vertex AI backend
       (set up with `gcloud auth application-default login`).

    Raises CredentialsError if neither is available.
    """
    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("true", "1", "yes")
    api_key = next(filter(None, map(os.environ.get, API_KEY_VARIABLES)), None)

    if api_key and not use_vertex:
        return genai.Client(api_key=api_key)

    try:
        credentials, adc_project = google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError as e:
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
    return genai.Client(vertexai=True, project=project, location=location, credentials=credentials)
