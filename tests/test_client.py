"""Tests of create_client() and CLIENT_ERRORS."""

import importlib
import importlib.util
import json
from unittest.mock import ANY, patch

import google.auth.exceptions
import pytest
from google import genai
from google.genai import errors, types
from google.oauth2 import service_account

from gemini_imagegen import CredentialsError, client
from gemini_imagegen.client import API_KEY_VARIABLES, CLIENT_ERRORS

# The function itself: conftest.py blocks the name that create_client() uses.
load_default_credentials = google.auth.default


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
        vertexai=False, api_key="test-key", http_options=types.HttpOptions(timeout=600_000)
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

    mock_client.assert_called_once_with(
        vertexai=False, api_key=f"key-from-{expected}", http_options=ANY
    )


def test_a_key_that_is_given_is_used_instead_of_the_environments(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-the-environment")
    with patch.object(genai, "Client") as mock_client:
        client.create_client("given")
    assert mock_client.call_args.kwargs["api_key"] == "given"


def test_a_blank_key_is_skipped_and_the_space_around_a_key_removed(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", " ")
    monkeypatch.setenv("GEMINI_API_KEY", " a-key\n")
    with patch.object(genai, "Client") as mock_client:
        client.create_client()
    assert mock_client.call_args.kwargs["api_key"] == "a-key"


@pytest.mark.parametrize("key", ["", " ", 0, False, b"secret"])
def test_a_bad_key_that_is_given_is_not_replaced_by_the_environments(monkeypatch, key):
    monkeypatch.setenv("GEMINI_API_KEY", "from-the-environment")
    with pytest.raises(CredentialsError, match=r"^api_key must be a string that is not blank$"):
        client.create_client(key)


@pytest.mark.parametrize(
    "key", ["secret\nkey", "secret\tkey", "s\N{LATIN SMALL LETTER E WITH ACUTE}cret"]
)
def test_a_key_that_cannot_be_sent_is_refused_without_quoting_it(monkeypatch, key):
    monkeypatch.setenv("GEMINI_API_KEY", key)
    with pytest.raises(CredentialsError, match="Cannot use GEMINI_API_KEY: it has a") as exc:
        client.create_client()
    assert "cret" not in str(exc.value)
    with pytest.raises(CredentialsError, match="Cannot use api_key"):
        client.create_client(key)


@pytest.mark.parametrize("variable", ["GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"])
@pytest.mark.parametrize("yes", ["true", "TRUE", "1"])
def test_create_client_forces_vertex_when_env_set(monkeypatch, yes, variable):
    monkeypatch.setenv("GOOGLE_GENERATIVE_AI_API_KEY", "test-key")
    monkeypatch.setenv(variable, yes)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    fake_creds = object()

    with (
        patch("google.auth.default", return_value=(fake_creds, "adc-proj")),
        patch.object(genai, "Client") as mock_client,
    ):
        client.create_client("given-key")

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

    mock_client.assert_called_once_with(vertexai=False, api_key="test-key", http_options=ANY)


@pytest.mark.parametrize(
    ("enterprise", "vertexai", "expected"), [("true", "false", True), ("false", "true", False)]
)
def test_the_newer_name_for_vertex_ai_decides_as_it_does_in_the_sdk(
    monkeypatch, enterprise, vertexai, expected
):
    monkeypatch.setenv("GEMINI_API_KEY", "a-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", enterprise)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", vertexai)
    with (
        patch("google.auth.default", return_value=(object(), "adc-proj")),
        patch.object(genai, "Client") as mock_client,
    ):
        client.create_client()
    assert mock_client.call_args.kwargs["vertexai"] is expected


def test_a_service_account_is_given_the_scope_it_needs_for_a_token():
    account = service_account.Credentials(
        signer=None, service_account_email="a@example.com", token_uri="https://example.com"
    )
    with (
        patch("google.auth.default", return_value=(account, "adc-proj")),
        patch.object(genai, "Client") as mock_client,
    ):
        client.create_client()
    credentials = mock_client.call_args.kwargs["credentials"]
    assert credentials.scopes == ["https://www.googleapis.com/auth/cloud-platform"]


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


@pytest.mark.parametrize("variable", [None, "GOOGLE_GENAI_USE_VERTEXAI"])
@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "it does not exist"),
        ("not json", "it does not hold valid credentials"),
        ("[]", "it does not hold valid credentials"),
        ('{"type": {"private_key": "secret"}}', "it does not hold valid credentials"),
        (
            json.dumps(
                {
                    "type": "external_account",
                    "audience": 5,
                    "subject_token_type": "x",
                    "token_url": "https://example.com",
                    "credential_source": {"file": "secret"},
                }
            ),
            "it does not hold valid credentials",
        ),
        (
            json.dumps(
                {
                    "type": "service_account",
                    "client_email": "a@example.com",
                    "token_uri": "https://example.com",
                    "private_key": ["secret"],
                }
            ),
            "it does not hold valid credentials",
        ),
    ],
)
def test_a_credentials_file_that_cannot_be_used_is_named_with_the_reason(
    tmp_path, monkeypatch, content, reason, variable
):
    monkeypatch.setattr(google.auth, "default", load_default_credentials)
    path = tmp_path / "credentials.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    if variable:
        monkeypatch.setenv(variable, "true")
    with pytest.raises(CredentialsError) as exc:
        client.create_client()
    start = f"{variable} asks for Vertex AI" if variable else "No API key is set"
    # Exactly this, so that nothing from the file is quoted.
    assert str(exc.value) == (
        f"{start}, and the file that GOOGLE_APPLICATION_CREDENTIALS names cannot be used: {reason}"
    )


def test_a_credentials_file_that_cannot_be_read_is_a_credentials_error(tmp_path, monkeypatch):
    monkeypatch.setattr(google.auth, "default", load_default_credentials)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path))  # a directory
    with pytest.raises(CredentialsError, match="names cannot be used: it cannot be read") as exc:
        client.create_client()
    assert isinstance(exc.value.__cause__, OSError)


@pytest.mark.parametrize("variable", [None, "GOOGLE_GENAI_USE_VERTEXAI"])
def test_default_credentials_that_cannot_be_read_are_not_said_to_be_missing(monkeypatch, variable):
    if variable:
        monkeypatch.setenv(variable, "true")
    with (
        patch("google.auth.default", side_effect=PermissionError(13, "Permission denied")),
        pytest.raises(CredentialsError, match=r"Default Credentials cannot be read \(Permission"),
    ):
        client.create_client()


@pytest.mark.parametrize("length", [1, 5000])  # 5000 is too long for a file name
def test_credentials_set_in_place_of_their_files_name_are_not_shown(monkeypatch, length):
    monkeypatch.setattr(google.auth, "default", load_default_credentials)
    content = json.dumps({"type": "authorized_user", "refresh_token": "secret" * length})
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", content)
    with pytest.raises(CredentialsError, match="names cannot be used: it does not exist") as exc:
        client.create_client()
    assert "secret" not in str(exc.value)
