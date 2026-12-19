"""Shared fixtures."""

import logging

import pytest

from gemini_imagegen import cli, client


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch):
    """Fail loudly if a test would build a real genai client.

    The developer's .env holds a real key, and the CLI loads it. Without this
    a test that stops raising falls through to a real, billed API call. Tests
    that need a client patch core.create_client (see helpers.fake_client) or
    client.genai.Client.
    """

    def _blocked(*_args, **_kwargs):
        raise AssertionError("test tried to create a real genai.Client")

    monkeypatch.setattr(client.genai, "Client", _blocked)
    monkeypatch.setattr(cli, "load_dotenv", lambda *_args, **_kwargs: False)


@pytest.fixture(autouse=True)
def _capture_progress(caplog):
    """Let caplog see the library's progress messages, which are logged at INFO."""
    caplog.set_level(logging.INFO, logger="gemini_imagegen")
