"""Authentication precedence, and the failures a client call is expected to raise."""

from unittest.mock import patch

import google.auth.exceptions
import pytest
from google import genai
from google.genai import errors

from gemini_imagegen import CredentialsError, client
from gemini_imagegen.client import CLIENT_ERRORS


def test_client_errors_cover_the_sdk_auth_and_transport():
    for expected in (
        errors.ServerError,
        errors.UnknownApiResponseError,
        errors.ContinuationInterruptedError,
        google.auth.exceptions.RefreshError,
        *client._transport_errors(),
    ):
        assert issubclass(expected, CLIENT_ERRORS)
    assert client._transport_errors()
    assert not issubclass(RuntimeError, CLIENT_ERRORS)


def test_create_client_prefers_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)

    with patch.object(genai, "Client") as mock_client:
        client.create_client()

    mock_client.assert_called_once_with(api_key="test-key")


def test_create_client_forces_vertex_when_env_set(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    fake_creds = object()

    with (
        patch("google.auth.default", return_value=(fake_creds, "adc-proj")),
        patch.object(genai, "Client") as mock_client,
    ):
        client.create_client()

    mock_client.assert_called_once_with(
        vertexai=True,
        project="my-proj",
        location="us-central1",
        credentials=fake_creds,
    )


def test_create_client_falls_back_to_adc_project_and_global_location(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    fake_creds = object()

    with (
        patch("google.auth.default", return_value=(fake_creds, "adc-proj")),
        patch.object(genai, "Client") as mock_client,
    ):
        client.create_client()

    mock_client.assert_called_once_with(
        vertexai=True,
        project="adc-proj",
        location="global",
        credentials=fake_creds,
    )


def test_create_client_raises_when_no_credentials(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)

    with (
        patch(
            "google.auth.default",
            side_effect=google.auth.exceptions.DefaultCredentialsError("missing"),
        ),
        pytest.raises(CredentialsError, match="No credentials found"),
    ):
        client.create_client()


def test_create_client_raises_when_adc_missing_project(monkeypatch):
    monkeypatch.delenv("GOOGLE_GENERATIVE_AI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    with (
        patch("google.auth.default", return_value=(object(), None)),
        pytest.raises(CredentialsError, match="no project is set"),
    ):
        client.create_client()
