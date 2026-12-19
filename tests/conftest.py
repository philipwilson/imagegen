"""Shared fixtures."""

import pytest

from gemini_imagegen import client


@pytest.fixture(autouse=True)
def _no_real_client(monkeypatch):
    """Fail loudly if a test would build a real genai client.

    client.py loads .env on import, so without this a test that stops raising
    falls through to a real, billed API call. Tests that need a client patch
    core.create_client (see helpers.fake_client) or client.genai.Client.
    """

    def _blocked(*args, **kwargs):
        raise AssertionError("test tried to create a real genai.Client")

    monkeypatch.setattr(client.genai, "Client", _blocked)
