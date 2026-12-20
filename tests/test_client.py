"""Authentication precedence, and the failures a client call is expected to raise."""

import importlib
import importlib.util
from unittest.mock import ANY, patch

import google.auth.exceptions
import pytest
from google import genai
from google.genai import errors, types

from gemini_imagegen import CredentialsError, client
from gemini_imagegen.client import API_KEY_VARIABLES, CLIENT_ERRORS


@pytest.fixture(autouse=True)
def _no_credentials_in_the_environment(monkeypatch):
    """Each test starts with none of the variables create_client() reads."""
    for name in (
        *API_KEY_VARIABLES,
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_client_errors_cover_the_sdk_auth_and_transport():
    for expected in (
        errors.ServerError,
        errors.UnknownApiResponseError,
        errors.ContinuationInterruptedError,
        google.auth.exceptions.RefreshError,
    ):
        assert issubclass(expected, CLIENT_ERRORS)
    assert not issubclass(RuntimeError, CLIENT_ERRORS)


def test_client_errors_cover_whichever_transport_the_sdk_has():
    names = [name for name in ("httpx2", "httpx") if importlib.util.find_spec(name)]
    assert names
    for name in names:
        assert issubclass(importlib.import_module(name).ConnectError, CLIENT_ERRORS)


def test_create_client_prefers_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")

    with patch.object(genai, "Client") as mock_client:
        client.create_client()

    mock_client.assert_called_once_with(
        api_key="test-key", http_options=types.HttpOptions(timeout=600_000)
    )


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        (("GEMINI_API_KEY",), "GEMINI_API_KEY"),
        (("GEMINI_API_KEY", "GOOGLE_API_KEY"), "GOOGLE_API_KEY"),
        (API_KEY_VARIABLES, "GOOGLE_GENERATIVE_AI_API_KEY"),
    ],
)
def test_the_first_api_key_variable_that_is_set_wins(monkeypatch, variables, expected):
    for name in variables:
        monkeypatch.setenv(name, f"key-from-{name}")

    with patch.object(genai, "Client") as mock_client:
        client.create_client()

    mock_client.assert_called_once_with(api_key=f"key-from-{expected}", http_options=ANY)


@pytest.mark.parametrize("yes", ["true", "TRUE", "1"])
def test_create_client_forces_vertex_when_env_set(monkeypatch, yes):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", yes)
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
        http_options=types.HttpOptions(timeout=600_000),
    )


def test_only_the_values_the_sdk_takes_for_yes_force_vertex(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "yes")

    with patch.object(genai, "Client") as mock_client:
        client.create_client()

    mock_client.assert_called_once_with(api_key="test-key", http_options=ANY)


def test_create_client_falls_back_to_adc_project_and_global_location():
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
        http_options=types.HttpOptions(timeout=600_000),
    )


def test_create_client_raises_when_no_credentials():
    with (
        patch(
            "google.auth.default",
            side_effect=google.auth.exceptions.DefaultCredentialsError("missing"),
        ),
        pytest.raises(CredentialsError, match="No credentials found"),
    ):
        client.create_client()


def test_forcing_vertex_ai_without_adc_does_not_suggest_an_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "a-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    with (
        patch(
            "google.auth.default",
            side_effect=google.auth.exceptions.DefaultCredentialsError("missing"),
        ),
        pytest.raises(CredentialsError, match="GOOGLE_GENAI_USE_VERTEXAI asks for Vertex AI"),
    ):
        client.create_client()


def test_create_client_raises_when_adc_missing_project():
    with (
        patch("google.auth.default", return_value=(object(), None)),
        pytest.raises(CredentialsError, match="no project is set"),
    ):
        client.create_client()
