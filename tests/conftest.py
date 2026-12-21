"""Shared fixtures."""

import logging

import google.auth
import pytest
from google import genai

from gemini_imagegen import cli, execution, settings
from tests.helpers import fake_client


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch):
    """Fail loudly if a test would build a real genai client or look for real credentials.

    The developer's .env holds a real key, and the CLI loads it. Without this
    a test that stops raising falls through to a real, billed API call. Tests
    that need a client take the fake_api fixture, or patch genai.Client.
    """

    def _blocked(*_args, **_kwargs):
        raise AssertionError("test tried to create a real genai.Client")

    monkeypatch.setattr(genai, "Client", _blocked)
    # Looking for Application Default Credentials can ask the network who it is.
    monkeypatch.setattr(google.auth, "default", _blocked)
    monkeypatch.setattr(cli, "find_dotenv", lambda *_args, **_kwargs: "")
    # Whoever runs the tests may have it set; a test that wants it sets it.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)


@pytest.fixture(autouse=True)
def config_home(monkeypatch, tmp_path_factory):
    """Keep the developer's own config file out of the tests; returns where one would go."""
    home = tmp_path_factory.mktemp("config")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.delenv(settings.CONFIG_VARIABLE, raising=False)
    return home / "gemini-imagegen" / "config.toml"


@pytest.fixture(autouse=True)
def _capture_progress(caplog):
    """Let caplog see the library's progress messages, which are logged at INFO."""
    caplog.set_level(logging.INFO, logger="gemini_imagegen")


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Make the waits before a request is sent again instant; returns the seconds asked for."""
    asked: list[float] = []
    monkeypatch.setattr(execution, "sleep", asked.append)
    return asked


@pytest.fixture
def fake_api(monkeypatch):
    """Install a fake client for generate() to use; returns the installer.

    fake_api(responses, vertexai=...) takes what helpers.fake_client takes and
    returns the list that records each generate_content call's arguments.
    """

    def install(responses=None, vertexai=False):
        fake, calls = fake_client(responses, vertexai)
        monkeypatch.setattr(execution, "create_client", lambda: fake)
        return calls

    return install


class _InterruptedAt(logging.Filter):
    """Raise stop when a log message starts with the words given."""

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
    """Stop the run where execution.py logs a message that starts with the words given."""
    logger = logging.getLogger("gemini_imagegen.execution")
    added = []

    def interrupt_at(words, stop=None):
        added.append(_InterruptedAt(words, stop or KeyboardInterrupt()))
        logger.addFilter(added[-1])

    yield interrupt_at
    for log_filter in added:
        logger.removeFilter(log_filter)
