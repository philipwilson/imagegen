"""Shared fixtures."""

import pytest

from gemini_imagegen import core


@pytest.fixture(autouse=True)
def _no_real_client(monkeypatch):
    """Fail loudly if a test would build a real genai client.

    core loads .env on import, so without this a validation test that stops
    raising falls through to a real, billed API call. Tests that need a client
    patch core._create_client or core.genai.Client themselves.
    """

    def _blocked(*args, **kwargs):
        raise AssertionError("test tried to create a real genai.Client")

    monkeypatch.setattr(core.genai, "Client", _blocked)
