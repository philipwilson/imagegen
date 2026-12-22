"""Chooses the credentials and creates the genai client.

The order of precedence is decided here. The CLI only supplies a function that reads a
.env file, which this module does not know.
"""

import importlib
import logging
import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import google.auth
import google.auth.credentials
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
    "ApiKey",
    "choose_client",
    "closed_afterwards",
    "create_client",
    "message_of",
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
_QUOTA_PROJECT_VARIABLE = "GOOGLE_CLOUD_QUOTA_PROJECT"
_LOCATION = re.compile(r"[A-Za-z0-9-]+")
_LONGEST_API_MESSAGE = 1000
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
# How google-auth's message starts if there are no credentials at all (2.63, December
# 2026). Its error for a bad file has the same type.
_NO_ADC = "Your default credentials were not found"
_ADC_LOGIN = "gcloud auth application-default login"


@dataclass(frozen=True)
class ApiKey:
    """An API key that was found, not checked yet.

    Attributes:
        value: The key. It is left out of the repr.
        source: Where it was found, for messages.
    """

    value: str = field(repr=False)
    source: str


def create_client() -> genai.Client:
    """Create a client from the first credentials that the environment gives, in this order:

    1. Application Default Credentials (Vertex AI), if the environment selects
       Vertex AI.
    2. The API key (Gemini Developer API) in the first variable in API_KEY_VARIABLES
       that is not blank.
    3. Application Default Credentials, which
       `gcloud auth application-default login` sets up.

    Requests time out after REQUEST_TIMEOUT_SECONDS. Raises CredentialsError if
    there are no credentials, or if the first ones found cannot be used.
    """
    return choose_client(None)


def choose_client(find_key: Callable[[], ApiKey | None] | None) -> genai.Client:
    """Create a client as create_client() does, with one more place to look for a key.

    find_key is called after step 2, only if the environment has decided nothing. Its
    errors are passed on. The CLI uses it to read a .env file.
    """
    http_options = types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000)
    vertex_variables = _vertex_variables()
    if not vertex_variables:
        key = _key_in_environment()
        if key is None and find_key is not None:
            key = find_key()
        if key is not None:
            # Always pass vertexai, or the SDK decides it from the environment.
            return genai.Client(vertexai=False, api_key=_checked(key), http_options=http_options)

    credentials, adc_project = _default_credentials(vertex_variables)
    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or adc_project
    if not project:
        raise CredentialsError(
            "Application Default Credentials found, but no project is set. "
            "Set GOOGLE_CLOUD_PROJECT or run "
            "`gcloud auth application-default set-quota-project PROJECT_ID`."
        )

    # The project becomes part of the URL, where the HTTP library raises an error that is
    # not in CLIENT_ERRORS (seen with httpx2 2.18, December 2026).
    if not _is_printable_ascii(str(project)):
        raise CredentialsError(
            "Cannot use the Google Cloud project: it has a character that is not printable ASCII"
        )
    location = os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
    # The location becomes part of the host name, so a slash in it would change the host.
    if not _LOCATION.fullmatch(location):
        raise CredentialsError(
            "Cannot use GOOGLE_CLOUD_LOCATION: a location has only letters, digits and hyphens, "
            "such as us-central1"
        )
    return genai.Client(
        vertexai=True,
        project=project,
        location=location,
        credentials=credentials,
        http_options=http_options,
    )


def _vertex_variables() -> list[str]:
    """Return the variables that select Vertex AI, or an empty list if it is not selected."""
    present = [name for name in _VERTEX_VARIABLES if name in os.environ]
    # The first one that is set decides.
    if not present or not _means_yes(present[0]):
        return []
    return [name for name in present if _means_yes(name)]


def _means_yes(variable: str) -> bool:
    return os.environ[variable].lower() in _YES


def _key_in_environment() -> ApiKey | None:
    for name in API_KEY_VARIABLES:
        value = os.environ.get(name, "")
        if value.strip():
            return ApiKey(value, name)
    return None


def _checked(key: ApiKey) -> str:
    """Return the value of key without surrounding whitespace.

    Raises CredentialsError, which does not quote the key, if it cannot be an API key.
    The HTTP library cannot send most other characters. Its error for a line break
    quotes the whole key (seen with httpx2 2.18, December 2026).
    """
    value = key.value.strip()
    if not value:
        raise CredentialsError(f"Cannot use {key.source}: it is blank")
    if not _is_printable_ascii(value):
        raise CredentialsError(
            f"Cannot use {key.source}: it has a character that is not printable ASCII, so it "
            "is not an API key"
        )
    # The SDK refuses one only once a request is sent (google-genai 3.9, December 2026).
    if value.startswith("auth_tokens/"):
        raise CredentialsError(
            f"Cannot use {key.source}: it is a temporary token for the Live API, which cannot "
            "generate images. Use an API key."
        )
    return value


def _is_printable_ascii(value: str) -> bool:
    return value.isascii() and value.isprintable()


def _is_header_value(value: object) -> bool:
    """Return whether the HTTP library can send value in a header.

    Its error for a space at the end quotes the header (seen with httpx2 2.18, December
    2026).
    """
    return isinstance(value, str) and _is_printable_ascii(value) and value == value.strip()


def _default_credentials(
    vertex_variables: Sequence[str],
) -> tuple[google.auth.credentials.Credentials, str | None]:
    """Return Application Default Credentials, and their project if they name one.

    Raises CredentialsError if there are none, or if they cannot be used.
    """
    # default() uses this variable instead of the quota project in the file.
    if not _is_header_value(os.environ.get(_QUOTA_PROJECT_VARIABLE, "")):
        raise CredentialsError(
            f"Cannot use {_QUOTA_PROJECT_VARIABLE}: it has space around it, or a character "
            "that is not printable ASCII"
        )
    try:
        credentials, project = google.auth.default()
    except _ADC_FAILURES as e:
        # Hide e from tracebacks, because it can quote the file, or credentials that were
        # set in place of the file's name (seen with google-auth 2.63, December 2026). A
        # debugger still finds it in __context__.
        raise CredentialsError(_adc_message(e, vertex_variables)) from None
    if not _can_be_sent(credentials):
        raise CredentialsError(_adc_message(None, vertex_variables))
    # Not passed to default(), which would then look some projects up online.
    scoped = with_scopes_if_required(  # type: ignore[no-untyped-call]
        credentials, [_VERTEX_SCOPE]
    )
    return scoped, project


def _can_be_sent(credentials: google.auth.credentials.Credentials) -> bool:
    """Return whether the fields that google-auth does not check are usable in a request.

    A bad one fails only once a request is built: with a TypeError, a
    UnicodeEncodeError, or an error that quotes the token (seen with google-auth 2.63,
    December 2026).
    """
    headers = (getattr(credentials, name, None) for name in ("token", "quota_project_id"))
    scopes = getattr(credentials, "scopes", None)
    # Credentials that impersonate a service account hold the ones they do it with, which
    # have no public name.
    source = getattr(credentials, "_source_credentials", None)
    return (
        all(value is None or _is_header_value(value) for value in headers)
        and (
            scopes is None
            or (isinstance(scopes, Sequence) and all(isinstance(scope, str) for scope in scopes))
        )
        and (source is None or _can_be_sent(source))
    )


def _adc_message(error: Exception | None, vertex_variables: Sequence[str]) -> str:
    """Return why Application Default Credentials cannot be used, and what to do.

    error is what loading them raised, or None if they loaded but have a bad field.
    The message quotes neither error nor the value of a variable, which can hold a
    secret.
    """
    selectors = " and ".join(vertex_variables)
    start = f"Vertex AI is selected by {selectors}" if selectors else "No API key is set"
    path = os.environ.get(_ADC_FILE_VARIABLE)
    if not path and str(error).startswith(_NO_ADC):
        if selectors:
            return (
                f"{start}, but no Application Default Credentials were found. Run "
                f"`{_ADC_LOGIN}`, or unset {selectors} to use an API key."
            )
        return (
            f"No credentials found. Either set {API_KEY_VARIABLES[0]} "
            "(get a key at https://aistudio.google.com/apikey) or run "
            f"`{_ADC_LOGIN}` to use Application Default Credentials."
        )
    # Without a file's name, google-auth also asks the machine that it runs on, and an
    # error from that is not about a file.
    if (
        not path
        and isinstance(error, google.auth.exceptions.GoogleAuthError)
        and not isinstance(error, google.auth.exceptions.DefaultCredentialsError)
    ):
        return (
            f"{start}, and looking for Application Default Credentials failed "
            f"({type(error).__name__})"
        )
    if isinstance(error, OSError):
        state = f"cannot be read ({error.strerror})"
    elif path and not os.path.exists(path):  # noqa: PTH110 - Path.exists() raises for a long name
        state = "does not exist"
    else:
        state = "does not hold valid credentials"
    if path:
        return f"{start}, and the file that {_ADC_FILE_VARIABLE} names {state}"
    return f"{start}, and the file that `{_ADC_LOGIN}` wrote {state}. Run it again to replace it."


def message_of(error: BaseException) -> str:
    """Return an error's message for display, or its type's name if it has none.

    The text of an API error holds the whole answer as a Python dict, and that of a
    google-auth error can be a tuple (google-genai 3.9 and google-auth 2.63, December
    2026). Only the message in them is returned, on one line.
    """
    if isinstance(error, genai_errors.APIError):
        answered = _one_line(f"The API answered HTTP {error.code} {error.status or ''}")
        message = _one_line(str(error.message or ""))
        if not message and not _is_googles(error.details):
            # Such as a proxy's answer, which has nothing else to show.
            message = _one_line(str(error.details or ""))
        if len(message) > _LONGEST_API_MESSAGE:  # a proxy's whole error page, for one
            message = f"{message[:_LONGEST_API_MESSAGE]}..."
        return f"{answered}: {message}" if message else answered
    if isinstance(error, google.auth.exceptions.GoogleAuthError) and error.args:
        return _one_line(str(error.args[0])) or type(error).__name__
    return str(error) or type(error).__name__


def _is_googles(answer: object) -> bool:
    """Return whether an error's answer has the layout of Google's APIs."""
    return isinstance(answer, dict) and isinstance(answer.get("error"), dict)


def _one_line(text: str) -> str:
    """Return text from an answer on one line, with its control characters escaped.

    They could change what a terminal shows.
    """
    return "".join(
        letter if letter.isprintable() else letter.encode("unicode_escape").decode()
        for letter in " ".join(text.split())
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
            log.warning("Could not close the connection to the API: %s.", message_of(e))
