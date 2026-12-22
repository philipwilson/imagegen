"""Tests of create_client(), choose_client() and CLIENT_ERRORS."""

import importlib
import importlib.util
import json
import traceback
from unittest.mock import ANY, Mock, patch

import google.auth.exceptions
import pytest
from google import genai
from google.genai import errors, types
from google.oauth2 import service_account

from gemini_imagegen import CredentialsError, client
from gemini_imagegen.client import API_KEY_VARIABLES, CLIENT_ERRORS, ApiKey, message_of
from tests.helpers import load_default_credentials

# What google.auth.default() raises if there are no credentials at all.
NO_CREDENTIALS = google.auth.exceptions.DefaultCredentialsError(
    google.auth._default._CLOUD_SDK_MISSING_CREDENTIALS
)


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


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            errors.ClientError(
                400,
                {
                    "error": {
                        "code": 400,
                        "message": "API key not valid.\nPlease pass a valid API key.",
                        "status": "INVALID_ARGUMENT",
                        "details": [{"reason": "API_KEY_INVALID"}],
                    }
                },
            ),
            "The API answered HTTP 400 INVALID_ARGUMENT: "
            "API key not valid. Please pass a valid API key.",
        ),
        # The SDK stores an answer that is not JSON in this form.
        (
            errors.ServerError(502, {"message": "<html>\n" * 500, "status": "Bad Gateway"}),
            "The API answered HTTP 502 Bad Gateway: " + ("<html> " * 143)[:1000] + "...",
        ),
        (errors.ClientError(404, {"detail": "no such path"}), "{'detail': 'no such path'}"),
        (
            errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}}),
            "The API answered HTTP 400 INVALID_ARGUMENT",
        ),
        (
            errors.ClientError(
                400, {"error": {"message": "\x1b[2Jcaf\N{COMBINING ACUTE ACCENT}\0"}}
            ),
            "The API answered HTTP 400: \\x1b[2Jcaf\N{COMBINING ACUTE ACCENT}\\x00",
        ),
        (errors.ServerError(500, {}), "The API answered HTTP 500"),
        (
            google.auth.exceptions.RefreshError(
                "invalid_client: The client was not found.", {"error": "invalid_client"}
            ),
            "invalid_client: The client was not found.",
        ),
        (google.auth.exceptions.RefreshError("bad\n\x1b[2J", {}), "bad \\x1b[2J"),
        (google.auth.exceptions.TransportError(OSError("no route")), "no route"),
        (google.auth.exceptions.TransportError(""), "TransportError"),
        (TimeoutError(), "TimeoutError"),
        (OSError(28, "No space left on device"), "[Errno 28] No space left on device"),
    ],
)
def test_a_message_leaves_out_the_raw_answer(error, message):
    assert message_of(error).removeprefix("The API answered HTTP 404: ") == message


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


def test_a_key_is_looked_for_elsewhere_only_if_the_environment_has_none(monkeypatch):
    find_key = Mock(return_value=ApiKey(" found ", "a file"))
    with patch.object(genai, "Client") as mock_client:
        client.choose_client(find_key)
        assert mock_client.call_args.kwargs["api_key"] == "found"
        find_key.reset_mock()
        monkeypatch.setenv("GEMINI_API_KEY", "from-the-environment")
        client.choose_client(find_key)
        assert mock_client.call_args.kwargs["api_key"] == "from-the-environment"
    find_key.assert_not_called()


def test_a_blank_key_is_skipped_and_the_space_around_a_key_removed(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", " ")
    monkeypatch.setenv("GEMINI_API_KEY", " a-key\n")
    with patch.object(genai, "Client") as mock_client:
        client.create_client()
    assert mock_client.call_args.kwargs["api_key"] == "a-key"


@pytest.mark.parametrize(
    "key", ["secret\nkey", "secret\tkey", "s\N{LATIN SMALL LETTER E WITH ACUTE}cret"]
)
def test_a_key_that_cannot_be_sent_is_refused_without_quoting_it(monkeypatch, key):
    monkeypatch.setenv("GEMINI_API_KEY", key)
    with pytest.raises(CredentialsError, match="Cannot use GEMINI_API_KEY: it has a") as exc:
        client.create_client()
    assert "cret" not in str(exc.value)


def test_a_blank_key_that_was_found_elsewhere_is_refused():
    with pytest.raises(CredentialsError, match="Cannot use a file: it is blank"):
        client.choose_client(Mock(return_value=ApiKey(" ", "a file")))


def test_the_repr_of_a_key_does_not_show_it():
    assert "secret" not in repr(ApiKey("secret", "a file"))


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
        client.choose_client(Mock(return_value=ApiKey("found", "a file")))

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
        patch("google.auth.default", side_effect=NO_CREDENTIALS),
        pytest.raises(CredentialsError, match="No credentials found"),
    ):
        client.create_client()


@pytest.mark.parametrize(
    ("variables", "named"),
    [
        (("GOOGLE_GENAI_USE_VERTEXAI",), "GOOGLE_GENAI_USE_VERTEXAI"),
        (
            ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"),
            "GOOGLE_GENAI_USE_ENTERPRISE and GOOGLE_GENAI_USE_VERTEXAI",
        ),
    ],
)
def test_forcing_vertex_ai_without_adc_says_all_that_must_be_unset(monkeypatch, variables, named):
    monkeypatch.setenv("GOOGLE_API_KEY", "a-key")
    for name in variables:
        monkeypatch.setenv(name, "true")
    with (
        patch("google.auth.default", side_effect=NO_CREDENTIALS),
        pytest.raises(CredentialsError, match=f"^Vertex AI is selected by {named}, but no") as exc,
    ):
        client.create_client()
    assert f"or unset {named} to use an API key" in str(exc.value)


def test_create_client_raises_when_adc_missing_project():
    with (
        patch("google.auth.default", return_value=(object(), None)),
        pytest.raises(CredentialsError, match="no project is set"),
    ):
        client.create_client()


@pytest.mark.parametrize("from_the_environment", [True, False])
def test_a_project_that_cannot_be_in_a_url_is_refused(monkeypatch, from_the_environment):
    if from_the_environment:
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "a\nb")
    adc_project = None if from_the_environment else "a\nb"
    with (
        patch("google.auth.default", return_value=(object(), adc_project)),
        pytest.raises(CredentialsError, match="Cannot use the Google Cloud project: it has a"),
    ):
        client.create_client()


# The SDK puts the location at the start of a host name.
@pytest.mark.parametrize("location", ["us-central1/", "us-central1:443", "evil.example/", "a\nb"])
def test_a_location_that_would_change_the_host_is_refused(monkeypatch, location):
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", location)
    with (
        patch("google.auth.default", return_value=(object(), "adc-proj")),
        pytest.raises(CredentialsError, match="Cannot use GOOGLE_CLOUD_LOCATION"),
    ):
        client.create_client()


def test_a_blank_location_is_the_global_one(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "")
    with (
        patch("google.auth.default", return_value=(object(), "adc-proj")),
        patch.object(genai, "Client") as mock_client,
    ):
        client.create_client()
    assert mock_client.call_args.kwargs["location"] == "global"


def test_the_credentials_that_impersonate_a_service_account_are_checked_too(tmp_path, monkeypatch):
    monkeypatch.setattr(google.auth, "default", load_default_credentials)
    account = "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/a@example.com"
    source = {
        "type": "authorized_user",
        "client_id": "a",
        "client_secret": "b",
        "refresh_token": "c",
        "token": "secret\nmore",
        "expiry": "2999-01-01T00:00:00Z",
    }
    path = tmp_path / "credentials.json"
    path.write_text(
        json.dumps(
            {
                "type": "impersonated_service_account",
                "service_account_impersonation_url": f"{account}:generateAccessToken",
                "source_credentials": source,
            }
        )
    )
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "a-project")
    with pytest.raises(CredentialsError, match="does not hold valid credentials") as exc:
        client.create_client()
    assert "secret" not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize("value", ["a\nb", "a "])
def test_a_quota_project_variable_that_cannot_be_sent_is_named(monkeypatch, value):
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", value)
    with pytest.raises(CredentialsError, match="Cannot use GOOGLE_CLOUD_QUOTA_PROJECT: it has"):
        client.create_client()


@pytest.mark.parametrize("variable", [None, "GOOGLE_GENAI_USE_VERTEXAI"])
@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "does not exist"),
        ("not json", "does not hold valid credentials"),
        ("[]", "does not hold valid credentials"),
        ('{"type": {"private_key": "secret"}}', "does not hold valid credentials"),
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
            "does not hold valid credentials",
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
            "does not hold valid credentials",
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
    start = f"Vertex AI is selected by {variable}" if variable else "No API key is set"
    # Exactly this, so that nothing from the file is quoted.
    assert str(exc.value) == (
        f"{start}, and the file that GOOGLE_APPLICATION_CREDENTIALS names {reason}"
    )


def test_a_credentials_file_that_cannot_be_read_is_a_credentials_error(tmp_path, monkeypatch):
    monkeypatch.setattr(google.auth, "default", load_default_credentials)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path))  # a directory
    with pytest.raises(CredentialsError, match="_CREDENTIALS names cannot be read"):
        client.create_client()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (PermissionError(13, "Permission denied"), "cannot be read (Permission denied)"),
        (
            google.auth.exceptions.DefaultCredentialsError("File x is not a valid json file."),
            "does not hold valid credentials",
        ),
    ],
)
def test_a_bad_file_from_gcloud_is_not_said_to_be_missing(error, reason):
    with (
        patch("google.auth.default", side_effect=error),
        pytest.raises(CredentialsError) as exc,
    ):
        client.create_client()
    assert str(exc.value) == (
        "No API key is set, and the file that `gcloud auth application-default login` wrote "
        f"{reason}. Run it again to replace it."
    )


def test_a_failure_that_is_not_about_a_file_is_not_blamed_on_one():
    error = google.auth.exceptions.MutualTLSChannelError("secret")
    with (
        patch("google.auth.default", side_effect=error),
        pytest.raises(CredentialsError) as exc,
    ):
        client.create_client()
    assert str(exc.value) == (
        "No API key is set, and looking for Application Default Credentials failed "
        "(MutualTLSChannelError)"
    )


@pytest.mark.parametrize("length", [1, 5000])  # 5000 is too long for a file name
def test_credentials_set_in_place_of_their_files_name_are_not_shown(monkeypatch, length):
    monkeypatch.setattr(google.auth, "default", load_default_credentials)
    content = json.dumps({"type": "authorized_user", "refresh_token": "secret" * length})
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", content)
    with pytest.raises(CredentialsError, match="_CREDENTIALS names does not exist") as exc:
        client.create_client()
    assert "secret" not in "".join(traceback.format_exception(exc.value))
