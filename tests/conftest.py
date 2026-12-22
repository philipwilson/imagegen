"""Shared fixtures."""

import logging
import socket

import google.auth
import pytest
from google import genai

# core uses genai.Client in annotations, so import it before a fixture replaces that.
import gemini_imagegen.core  # noqa: F401
from gemini_imagegen import API_KEY_VARIABLES, cli, execution, settings
from tests.helpers import fake_client

# Every variable that create_client() reads.
CREDENTIAL_VARIABLES = (
    *API_KEY_VARIABLES,
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_QUOTA_PROJECT",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_GENAI_USE_VERTEXAI",
)


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch):
    """Hide real credentials, and fail any test that would create a real client.

    The developer's .env and environment can hold a real key, so a test that wrongly
    reached the API would be billed. Tests that need a client use the fake_api
    fixture, or patch genai.Client.
    """

    def _blocked(*_args, **_kwargs):
        raise AssertionError("test tried to create a real genai.Client")

    monkeypatch.setattr(genai, "Client", _blocked)
    # Looking for Application Default Credentials can use the network.
    monkeypatch.setattr(google.auth, "default", _blocked)
    monkeypatch.setattr(cli, "find_dotenv", lambda *_args, **_kwargs: "")
    # The developer may have set these. A test that needs one sets it itself.
    for name in (*CREDENTIAL_VARIABLES, "PYTHON_DOTENV_DISABLED"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail any test that would open a connection, whatever library it uses."""

    def _blocked(*_args, **_kwargs):
        raise AssertionError("test tried to use the network")

    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)


@pytest.fixture(autouse=True)
def config_home(monkeypatch, tmp_path_factory):
    """Hide the developer's own config file. Returns the path for a test's own."""
    home = tmp_path_factory.mktemp("config")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.delenv(settings.CONFIG_VARIABLE, raising=False)
    return home / "gemini-imagegen" / "config.toml"


@pytest.fixture(autouse=True)
def _capture_progress(caplog):
    """Let caplog see progress messages, which are logged at INFO."""
    caplog.set_level(logging.INFO, logger="gemini_imagegen")


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Make the waits before a retry instant. Returns the list of seconds waited."""
    asked: list[float] = []
    monkeypatch.setattr(execution, "sleep", asked.append)
    return asked


@pytest.fixture
def fake_api(monkeypatch):
    """Return a function that installs a fake client for generate() to use.

    It takes the arguments of helpers.fake_client, and returns the list that
    records the arguments of each generate_content call.
    """

    def install(responses=None, vertexai=False):
        fake, calls = fake_client(responses, vertexai)
        monkeypatch.setattr(execution, "choose_client", lambda _find_key: fake)
        return calls

    return install


class _InterruptedAt(logging.Filter):
    """Raises stop when a log message starts with the given words."""

    def __init__(self, words: str, stop: BaseException) -> None:
        super().__init__()
        self._words = words
        self._stop = stop

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage().startswith(self._words):
            raise self._stop
        return True


@pytest.fixture
def interrupted_at():
    """Return a function that interrupts the run at a log message of execution.py."""
    logger = logging.getLogger("gemini_imagegen.execution")
    added = []

    def interrupt_at(words, stop=None):
        added.append(_InterruptedAt(words, stop or KeyboardInterrupt()))
        logger.addFilter(added[-1])

    yield interrupt_at
    for log_filter in added:
        logger.removeFilter(log_filter)
