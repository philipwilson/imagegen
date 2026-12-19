"""Authentication: build the genai client from the environment.

Only the environment is read; the CLI is what loads a .env file into it.
"""

import importlib
import os

import google.auth
import google.auth.exceptions
from google import genai
from google.genai import errors as genai_errors


def _transport_errors() -> tuple[type[Exception], ...]:
    """Base error of each HTTP library the SDK can use (httpx2, or httpx as an extra).

    The SDK lets connection failures and timeouts from its transport through
    unwrapped, so they are not APIError.
    """
    found = []
    for name in ('httpx2', 'httpx'):
        try:
            found.append(importlib.import_module(name).HTTPError)
        except ImportError:
            continue
    return tuple(found)


def _sdk_errors() -> tuple[type[Exception], ...]:
    """The SDK's errors about a request or its response.

    Two of them do not derive from APIError; they are looked up by name
    because older supported SDK versions may not define them.
    """
    names = ('APIError', 'UnknownApiResponseError', 'ContinuationInterruptedError')
    return tuple(
        getattr(genai_errors, name) for name in names if hasattr(genai_errors, name)
    )


# What a generation run can raise for reasons outside this program: the API
# refusing or failing a request, authentication, the network, and reading or
# writing files (OSError also covers an undecodable image). The CLI reports
# these as one line; anything else is a bug and keeps its traceback.
GENERATION_ERRORS: tuple[type[Exception], ...] = (
    *_sdk_errors(),
    google.auth.exceptions.GoogleAuthError,
    OSError,
    *_transport_errors(),
)


def create_client() -> genai.Client:
    """
    Create a Gemini client using the first available auth method:

    1. API key from GOOGLE_GENERATIVE_AI_API_KEY (Gemini Developer API),
       unless GOOGLE_GENAI_USE_VERTEXAI is set to force Vertex AI.
    2. Application Default Credentials via the Vertex AI backend
       (set up with `gcloud auth application-default login`).
    """
    use_vertex = os.environ.get('GOOGLE_GENAI_USE_VERTEXAI', '').lower() in ('true', '1', 'yes')
    api_key = os.environ.get('GOOGLE_GENERATIVE_AI_API_KEY')

    if api_key and not use_vertex:
        return genai.Client(api_key=api_key)

    project = os.environ.get('GOOGLE_CLOUD_PROJECT')
    location = os.environ.get('GOOGLE_CLOUD_LOCATION', 'global')

    try:
        credentials, adc_project = google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError as e:
        raise ValueError(
            "No credentials found. Either set GOOGLE_GENERATIVE_AI_API_KEY "
            "(get a key at https://aistudio.google.com/apikey) or run "
            "`gcloud auth application-default login` to use Application "
            "Default Credentials."
        ) from e

    project = project or adc_project
    if not project:
        raise ValueError(
            "Application Default Credentials found, but no project is set. "
            "Set GOOGLE_CLOUD_PROJECT or run "
            "`gcloud auth application-default set-quota-project PROJECT_ID`."
        )

    return genai.Client(
        vertexai=True, project=project, location=location, credentials=credentials
    )
