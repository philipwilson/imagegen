"""Tests of generate() with a fake client: requests, results and failures."""

import gc
import json
import signal
import weakref
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import google.auth.exceptions
import pytest
from google.genai import errors, types
from PIL import Image

from gemini_imagegen import (
    CredentialsError,
    GenerationError,
    GenerationInterrupted,
    ImageRequest,
    NoImage,
    NoImageKind,
    RequestError,
    RequestOutcome,
    UpscaleRequest,
    api,
    execution,
    generate,
    generate_image,
    models,
    reservation,
)
from gemini_imagegen.answer import read_answer
from gemini_imagegen.jobs import Job, Observer
from gemini_imagegen.records import (
    RECORD_FORMAT,
    RecordedFile,
    RecordedImage,
    record_of,
    shareable,
    with_image,
)
from tests.helpers import (
    blob_part,
    fake_client,
    image_part,
    kind_of,
    mask_files,
    numbered,
    png_bytes,
    refuse_to_create,
    response,
    response_of,
    svg_part,
)


def test_request_is_translated_into_model_contents_and_config(tmp_path, fake_api):
    calls = fake_api()
    request = ImageRequest(
        "a golden mountain",
        model="nb21",
        aspect_ratio="16:9",
        temperature=0.7,
        image_size="4K",
        thinking_level="HIGH",
        google_search=True,
    )
    saved = generate(request, tmp_path).files

    assert numbered(saved) == ["1.jpg"]
    assert calls[0]["model"] == "gemini-nano-banana-2.1"
    assert calls[0]["contents"] == ["a golden mountain"]
    config = calls[0]["config"]
    assert config.image_config.aspect_ratio == "16:9"
    assert config.image_config.image_size == "4K"
    assert config.image_config.background is None
    assert config.image_config.task is None
    assert config.temperature == 0.7
    assert config.thinking_config.thinking_level == types.ThinkingLevel.HIGH
    assert config.tools[0].google_search is not None
    assert config.http_options is None


def test_the_requests_record_is_embedded_in_the_png(tmp_path, fake_api):
    fake_api()
    request = ImageRequest("a golden mountain", model="nb21", temperature=0.7, output_format="png")
    saved = generate(request, tmp_path).files
    with Image.open(saved[0]) as img:
        assert json.loads(img.info[RECORD_FORMAT]) == shareable(record_of(request))


def test_generate_image_builds_the_request_from_keywords(tmp_path, fake_api):
    calls = fake_api()
    saved = generate_image("a cat", model="pro", aspect_ratio="4:3", output_dir=tmp_path).files
    assert numbered(saved) == ["1.jpg"]
    assert calls[0]["model"] == "gemini-3-pro-image"
    assert calls[0]["config"].image_config.aspect_ratio == "4:3"


def test_generating_prints_nothing(tmp_path, fake_api, capsys):
    fake_api()
    generate(ImageRequest("a cat", model="flash-lite"), tmp_path)
    assert capsys.readouterr() == ("", "")


def test_a_client_that_is_passed_in_is_used_and_left_open(tmp_path):
    client, calls = fake_client()
    saved = generate(ImageRequest("a cat"), tmp_path, client=client).files
    generate_image("a dog", output_dir=tmp_path, client=client)
    assert numbered(saved) == ["1.jpg"]
    assert len(calls) == 2
    assert client.closed == 0


def test_a_client_generate_creates_is_closed_even_if_the_run_fails(tmp_path, monkeypatch):
    client, _ = fake_client([response(image_part()), errors.ServerError(500, {})])
    monkeypatch.setattr(api, "choose_client", lambda _find_key: client)
    generate(ImageRequest("a cat"), tmp_path)
    assert client.closed == 1
    with pytest.raises(GenerationError):
        generate(ImageRequest("a cat"), tmp_path)
    assert client.closed == 2


def test_input_files_are_read_before_a_client_is_created(tmp_path, monkeypatch):
    def no_client(_find_key):
        raise AssertionError("a client was created")

    monkeypatch.setattr(api, "choose_client", no_client)
    request = ImageRequest("a cat", inputs=[tmp_path / "does_not_exist.png"])
    out_dir = tmp_path / "should_not_be_created"
    with pytest.raises(RequestError, match="Image not found"):
        generate(request, out_dir)
    assert not out_dir.exists()


@pytest.mark.parametrize("model", models.MODEL_SPECS)
def test_each_model_requests_its_specs_response_modalities(tmp_path, fake_api, model):
    calls = fake_api()
    generate(ImageRequest("a cat", model=model), tmp_path)
    expected = list(models.MODEL_SPECS[model].response_modalities)
    assert calls[0]["config"].response_modalities == expected


def test_nb21_requests_image_only():
    # With TEXT requested, nb21 returns every image twice (October 2026).
    assert models.MODEL_SPECS["nb21"].response_modalities == ("IMAGE",)


@pytest.mark.parametrize("level", ["minimal", "medium"])
def test_thinking_level_emits_no_sdk_warning(tmp_path, fake_api, recwarn, level):
    calls = fake_api()
    generate(ImageRequest("a lighthouse", model="nb21", thinking_level=level), tmp_path)
    assert not recwarn
    assert calls[0]["config"].thinking_config.thinking_level.value == level.upper()


def test_aspect_ratio_defaults_to_square(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a cat"), tmp_path)
    assert calls[0]["config"].image_config.aspect_ratio == "1:1"


def test_custom_dimensions_are_sent_without_an_aspect_ratio(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a thumbnail", image_size="1280x720"), tmp_path)
    image_config = calls[0]["config"].image_config
    assert image_config.image_size == "1280x720"
    assert image_config.aspect_ratio is None


# --- options that need the preview API version with an API key ---


def test_transparent_sets_the_background_and_the_preview_api_version(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a sticker", transparent=True), tmp_path)
    config = calls[0]["config"]
    assert config.image_config.background == types.Background.TRANSPARENT
    assert config.http_options.api_version == "v1alpha"


def test_vertex_keeps_its_default_api_version(tmp_path, fake_api):
    calls = fake_api(vertexai=True)
    generate(ImageRequest("a sticker", transparent=True), tmp_path)
    assert calls[0]["config"].http_options is None


def test_svg_sets_the_layering_task(tmp_path, fake_api):
    calls = fake_api()
    generate(ImageRequest("a logo", svg=True), tmp_path)
    config = calls[0]["config"]
    assert config.image_config.task == types.ImageTask.SVG_LAYERING
    assert config.http_options.api_version == "v1alpha"


def test_mask_edit_labels_the_base_image_and_the_mask(tmp_path, fake_api):
    base, mask = mask_files(tmp_path)
    extra = tmp_path / "extra.png"
    Image.new("RGB", (4, 4), "green").save(extra)
    calls = fake_api()
    request = ImageRequest("add a balloon", inputs=[base, extra], mask=mask)
    generate(request, tmp_path / "out")

    prompt, base_part, mask_part, reference = calls[0]["contents"]
    assert prompt == "add a balloon"
    assert base_part.image_metadata.reference_type == types.ImageReferenceType.BASE_IMAGE
    assert base_part.inline_data.data == base.read_bytes()
    assert base_part.inline_data.mime_type == "image/jpeg"
    assert mask_part.image_metadata.reference_type == types.ImageReferenceType.MASK
    assert mask_part.inline_data.data == mask.read_bytes()
    assert mask_part.inline_data.mime_type == "image/png"
    assert reference.inline_data.data == extra.read_bytes()
    assert reference.image_metadata is None
    config = calls[0]["config"]
    assert config.http_options.api_version == "v1alpha"
    assert config.image_config.aspect_ratio is None


def test_upscale_sends_the_images_without_a_prompt(tmp_path, fake_api):
    refs = [tmp_path / "a.png", tmp_path / "b.png"]
    for ref in refs:
        Image.new("RGB", (4, 4), "green").save(ref)
    calls = fake_api([response(image_part("red"), image_part("blue"))])
    request = UpscaleRequest(refs, "4K")
    saved = generate(request, tmp_path / "out").files

    contents = calls[0]["contents"]
    assert [part.inline_data.data for part in contents] == [ref.read_bytes() for ref in refs]
    config = calls[0]["config"]
    assert config.image_config.task == types.ImageTask.UPSCALE
    assert config.image_config.image_size == "4K"
    assert config.image_config.aspect_ratio is None
    assert config.http_options.api_version == "v1alpha"
    assert numbered(saved) == ["1.png", "2.png"]


# --- runs of several requests, and failures ---


def _server_error():
    return errors.ServerError(500, {"error": {"message": "overloaded"}})


def _busy(code=503):
    return errors.APIError(code, {"error": {"message": "try again later"}})


def test_a_request_the_api_is_too_busy_for_is_sent_again(tmp_path, fake_api, caplog, waits):
    calls = fake_api([_busy(503), _busy(429), response(image_part())])
    result = generate(ImageRequest("a cat"), tmp_path)
    assert len(calls) == 3
    assert numbered(result.files) == ["1.png"]
    assert waits == [2, 8]
    assert "Request was refused (HTTP 503); sending it again in 2 seconds." in caplog.text
    assert caplog.text.count("Sending request...") == 1


def test_a_request_is_sent_three_times_at_most(tmp_path, fake_api, waits):
    calls = fake_api([response(image_part()), _busy(), _busy(), _busy(), response(image_part())])
    with pytest.raises(GenerationError, match="try again later") as exc:
        generate(ImageRequest("two cats"), tmp_path, number=2)
    assert len(calls) == 4
    assert waits == [2, 8]
    assert numbered(exc.value.result.files) == ["1.png"]


def test_each_request_of_a_run_has_its_own_three_attempts(tmp_path, fake_api, waits):
    fake_api([_busy(), response(image_part()), _busy(), _busy(), response(image_part())])
    assert len(generate(ImageRequest("two cats"), tmp_path, number=2).files) == 2
    assert waits == [2, 2, 8]


def test_any_other_refusal_is_not_sent_again(tmp_path, fake_api, waits):
    calls = fake_api([errors.ClientError(400, {"error": {"message": "bad request"}})])
    with pytest.raises(GenerationError) as exc:
        generate(ImageRequest("a cat"), tmp_path)
    assert str(exc.value) == "The API answered HTTP 400: bad request"
    assert len(calls) == 1
    assert waits == []


def test_number_sends_the_request_that_many_times(tmp_path, fake_api, caplog):
    calls = fake_api()
    saved = generate(ImageRequest("two suns"), tmp_path, number=2).files
    assert len(calls) == 2
    assert numbered(saved) == ["1.jpg", "2.jpg"]
    assert "Sending request 2/2..." in caplog.text


def test_a_response_without_an_image_saves_nothing_and_warns(tmp_path, fake_api, caplog):
    fake_api([response()])
    result = generate(ImageRequest("a cat"), tmp_path)
    assert result.files == ()
    reason = NoImage(NoImageKind.UNEXPLAINED, "the model gave no reason")
    assert result.outcomes == (RequestOutcome(1, no_image=reason),)
    assert "Response held no image: the model gave no reason." in caplog.text


def test_a_blocked_prompt_is_reported_with_the_reason_the_api_gives(tmp_path, fake_api, caplog):
    feedback = types.GenerateContentResponsePromptFeedback(
        block_reason=types.BlockedReason.PROHIBITED_CONTENT, block_reason_message="Not allowed."
    )
    fake_api([types.GenerateContentResponse(prompt_feedback=feedback)])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    reason = "the prompt was blocked (PROHIBITED_CONTENT): Not allowed"
    assert outcome.no_image == NoImage(NoImageKind.BLOCKED, reason)
    assert f"Response held no image: {reason}." in caplog.text


def test_a_model_that_stops_early_is_reported_with_its_finish_reason(tmp_path, fake_api, caplog):
    stopped = types.Candidate(finish_reason=types.FinishReason.IMAGE_SAFETY)
    fake_api([types.GenerateContentResponse(candidates=[stopped])])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    assert outcome.no_image == NoImage(NoImageKind.STOPPED, "the model stopped (IMAGE_SAFETY)")
    assert "Response held no image: the model stopped (IMAGE_SAFETY)." in caplog.text


def test_a_model_that_answers_in_words_alone_is_reported_as_that(tmp_path, fake_api, caplog):
    words = types.Candidate(
        content=types.Content(parts=[types.Part(text="I cannot draw that.")]),
        finish_reason=types.FinishReason.STOP,
    )
    fake_api([types.GenerateContentResponse(candidates=[words])])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    reason = NoImage(NoImageKind.TEXT_ONLY, "the model answered in words alone")
    assert outcome == RequestOutcome(1, text=("I cannot draw that.",), no_image=reason)
    assert "Model response: I cannot draw that." in caplog.text
    assert "Response held no image: the model answered in words alone." in caplog.text


def test_a_returned_part_that_is_no_image_is_reported_as_that(tmp_path, fake_api, caplog):
    fake_api([response(blob_part(b"junk", "application/octet-stream"))])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    reason = "what the model returned could not be read as an image"
    assert outcome.no_image == NoImage(NoImageKind.UNREADABLE, reason)
    assert f"Response held no image: {reason}." in caplog.text


def test_what_the_model_says_is_logged_but_not_what_it_thinks(tmp_path, fake_api, caplog):
    parts = [
        types.Part(thought=True, text="planning layout..."),
        types.Part(text="Here is your square."),
        types.Part(text=""),
        image_part("blue"),
    ]
    fake_api([response(*parts)])
    (outcome,) = generate(ImageRequest("a square"), tmp_path).outcomes
    assert numbered(outcome.files) == ["1.png"]
    assert outcome.text == ("Here is your square.",)
    assert outcome.no_image is None
    assert "planning layout" not in caplog.text
    assert caplog.text.count("Model response:") == 1
    assert "Model response: Here is your square." in caplog.text


def test_nothing_is_sent_if_the_output_directory_cannot_be_written_to(tmp_path, fake_api):
    calls = fake_api()
    read_only = tmp_path / "read_only"
    read_only.mkdir(mode=0o555)
    with pytest.raises(RequestError, match=r"Cannot write to the output directory .*read_only"):
        generate(ImageRequest("a cat"), read_only)
    assert calls == []


def test_each_response_without_an_image_is_warned_about(tmp_path, fake_api, caplog):
    fake_api([response(image_part()), response(), response(image_part())])
    result = generate(ImageRequest("three suns"), tmp_path, number=3)
    assert numbered(result.files) == ["1.png", "2.png"]
    assert [numbered(outcome.files) for outcome in result.outcomes] == [["1.png"], [], ["2.png"]]
    assert caplog.text.count("held no image") == 1
    assert "Response 2/3 held no image" in caplog.text


def test_generate_image_rejects_an_option_that_is_not_a_field():
    # At run time, untyped callers get the error that mypy reports to typed ones.
    with pytest.raises(TypeError, match="unexpected keyword argument 'aspect'"):
        generate_image("a cat", aspect="16:9")  # type: ignore[call-arg]


def test_an_svg_run_warns_when_only_a_raster_comes_back(tmp_path, fake_api, caplog):
    fake_api([response(svg_part(), image_part()), response(image_part())])
    generate(ImageRequest("a logo", svg=True), tmp_path, number=2)
    assert caplog.text.count("held no SVG") == 1
    assert "Response 2/2 held no SVG, only a raster image." in caplog.text


def test_missing_credentials_leave_no_output_directory_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "choose_client", Mock(side_effect=CredentialsError("none")))
    with pytest.raises(CredentialsError):
        generate(ImageRequest("a cat"), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_request_that_fails_does_not_stop_the_others(tmp_path, fake_api):
    calls = fake_api([response(image_part()), _server_error(), response(image_part("blue"))])
    with pytest.raises(GenerationError) as exc:
        generate(ImageRequest("three suns"), tmp_path, number=3)
    message = "The API answered HTTP 500: overloaded"
    assert str(exc.value) == f"1 of 3 requests failed or were not sent: {message}"
    assert len(calls) == 3
    outcomes = exc.value.result.outcomes
    assert [numbered(outcome.files) for outcome in outcomes] == [["1.png"], [], ["2.png"]]
    assert [(outcome.attempts, outcome.error) for outcome in outcomes] == [
        (1, None),
        (1, message),
        (1, None),
    ]
    assert exc.value.__cause__ is not None
    assert isinstance(exc.value.__cause__.__cause__, errors.ServerError)


def test_a_request_that_was_not_sent_has_the_first_reason_for_that(tmp_path, fake_api):
    fake_api([_refusal(403), _refusal(401)])
    models = ("nb3", "pro", "nb21")
    jobs = [Job(ImageRequest("a cat", model=model), 2, model) for model in models]
    report = execution.execute(jobs, tmp_path)
    errors = [result.outcomes[-1].error or "" for result in report.results]
    assert ["HTTP 403" in error for error in errors] == [True, False, False]
    assert ["HTTP 401" in error for error in errors] == [False, True, True]


def _refusal(code: int, reason: str = "", message: str = "no") -> errors.APIError:
    # The API puts the reason first, and a message for display after it (December 2026).
    details = [{"reason": reason}, {"locale": "en-US", "message": message}]
    return errors.APIError(code, {"error": {"message": message, "details": details}})


@pytest.mark.parametrize(
    ("refusal", "attempts", "sent"),
    [
        # Any request with this key would be refused.
        (_refusal(400, "API_KEY_INVALID"), 1, []),
        (_refusal(401), 1, []),
        (google.auth.exceptions.RefreshError("expired"), 1, []),
        # So would any request to this model.
        (_refusal(403), 1, ["dog"]),
        (_refusal(404), 1, ["dog"]),
        (_refusal(429), 3, ["dog"]),
        # Nothing is known of the others.
        (_refusal(400), 1, ["cat", "cat", "dog"]),
        (_refusal(400, message="API_KEY_INVALID?"), 1, ["cat", "cat", "dog"]),
        (errors.APIError(400, {"error": {"details": "none"}}), 1, ["cat", "cat", "dog"]),
        (_refusal(503), 3, ["cat", "cat", "dog"]),
        (OSError("connection reset"), 1, ["cat", "cat", "dog"]),
        # The next request may well get a token.
        (google.auth.exceptions.TransportError("no route"), 1, ["cat", "cat", "dog"]),
        (
            google.auth.exceptions.RefreshError("busy", retryable=True),
            1,
            ["cat", "cat", "dog"],
        ),
    ],
)
def test_a_failure_stops_the_requests_that_would_fail_for_the_same_reason(
    tmp_path, fake_api, refusal, attempts, sent
):
    calls = fake_api([*[refusal] * attempts, *[response(image_part()) for _ in range(3)]])
    jobs = [Job(ImageRequest("a cat"), 3, "cat"), Job(ImageRequest("a dog", model="pro"), 1, "dog")]
    report = execution.execute(jobs, tmp_path)
    assert [call["contents"][0] for call in calls[attempts:]] == [f"a {name}" for name in sent]
    cats, dogs = report.results
    assert (len(cats.outcomes), len(dogs.outcomes)) == (3, 1)
    first, *others = (*cats.outcomes, *dogs.outcomes)
    assert (first.attempts, first.error) == (attempts, str(report.failure))
    for outcome in others:
        if outcome.attempts == 0:
            assert outcome.error == f"Not sent, because an earlier request failed: {first.error}"
        else:
            assert (len(outcome.files), outcome.error) == (1, None)
    assert sum(outcome.attempts > 0 for outcome in others) == len(sent)


def test_a_failure_without_a_message_is_named_by_its_type(tmp_path, fake_api):
    fake_api([TimeoutError()])
    with pytest.raises(GenerationError, match=r"^TimeoutError$"):
        generate(ImageRequest("a cat"), tmp_path)


def test_network_failure_is_a_generation_error(tmp_path, fake_api):
    httpx2 = pytest.importorskip("httpx2")  # the SDK's transport
    fake_api([httpx2.ConnectError("connection refused")])
    with pytest.raises(GenerationError, match="connection refused"):
        generate(ImageRequest("a cat"), tmp_path)


def test_the_files_take_the_name_given(tmp_path, fake_api):
    fake_api()
    saved = generate_image("a cat", output_dir=tmp_path, name="tabby", number=2).files
    assert [path.name for path in saved] == ["tabby_1.jpg", "tabby_2.jpg"]
    again = generate(ImageRequest("a cat"), tmp_path, name="tabby").files
    assert [path.name for path in again] == ["tabby-2_1.jpg"]


def test_a_sidecar_records_the_request_beside_each_image(tmp_path, fake_api):
    fake_api()
    request = ImageRequest("a cat", model="pro")
    saved = generate(request, tmp_path, number=2, name="tabby", sidecar=True).files
    assert [path.name for path in saved] == ["tabby_1.jpg", "tabby_2.jpg"]
    for path in saved:
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        # Each sidecar identifies its own file.
        image = RecordedImage(RecordedFile.of(path.name, path.read_bytes()))
        assert record == with_image(record_of(request), image)
    assert generate_image("a cat", output_dir=tmp_path / "b", sidecar=True).files
    assert len(list((tmp_path / "b").glob("*.json"))) == 1


@pytest.mark.parametrize("name", ["", "cats/tabby", "/tmp/tabby", "..", "tabby/", 7])
def test_a_name_that_is_not_a_plain_file_name_is_a_request_error(name, tmp_path, fake_api):
    calls = fake_api()
    with pytest.raises(RequestError, match="The files' name must be"):
        generate(ImageRequest("a cat"), tmp_path / "out", name=name)
    assert calls == []
    assert not (tmp_path / "out").exists()


def test_an_output_directory_that_cannot_be_made_is_a_request_error(tmp_path, fake_api):
    calls = fake_api()
    blocker = tmp_path / "a_file"
    blocker.write_text("in the way")
    with pytest.raises(RequestError, match="Cannot write to the output directory") as exc:
        generate(ImageRequest("a cat"), blocker / "out")
    assert isinstance(exc.value.__cause__, OSError)
    assert calls == []


def test_a_returned_image_that_cannot_be_converted_does_not_stop_the_run(
    tmp_path, fake_api, caplog
):
    truncated = png_bytes(size=(64, 64))[:60]
    calls = fake_api([response(blob_part(truncated)), response(image_part())])
    saved = generate(ImageRequest("a cat", output_format="webp"), tmp_path, number=2).files
    assert numbered(saved) == ["1.png", "2.webp"]
    assert saved[0].read_bytes() == truncated
    assert len(calls) == 2
    assert "could not be converted" in caplog.text


def test_a_bug_is_not_dressed_up_as_a_generation_error(tmp_path, fake_api):
    fake_api([RuntimeError("a bug")])
    with pytest.raises(RuntimeError, match="a bug"):
        generate(ImageRequest("a cat"), tmp_path)


def test_an_input_whose_path_no_file_can_have_is_a_request_error(tmp_path, fake_api):
    calls = fake_api()
    with pytest.raises(RequestError, match="Cannot read"):
        generate(ImageRequest("a cat", inputs=["a\0b.png"]), tmp_path)
    assert calls == []


def test_an_interrupt_keeps_what_every_request_came_to(tmp_path, fake_api):
    fake_api([response(image_part()), KeyboardInterrupt()])
    with pytest.raises(GenerationInterrupted) as stopped:
        generate(ImageRequest("cats"), tmp_path, number=3)
    first, second, third = stopped.value.result.outcomes
    assert numbered(first.files) == ["1.png"]
    assert second == RequestOutcome(1, error="Interrupted")
    assert third == RequestOutcome(error="Not sent, because the run was interrupted")


def test_an_interrupt_while_the_api_is_busy_counts_the_attempts(tmp_path, fake_api, monkeypatch):
    fake_api([_busy()])
    monkeypatch.setattr(api, "sleep", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(GenerationInterrupted) as stopped:
        generate(ImageRequest("a cat"), tmp_path)
    assert stopped.value.result.outcomes == (RequestOutcome(1, error="Interrupted"),)


def test_an_interrupt_while_files_are_written_waits_for_them(tmp_path, fake_api, monkeypatch):
    fake_api([response(image_part(), image_part())])
    real_open = Path.open

    def interrupted_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self.name == "cat_1.png":
            signal.raise_signal(signal.SIGINT)
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", interrupted_open)
    with pytest.raises(GenerationInterrupted) as stopped:
        generate(ImageRequest("two cats"), tmp_path, name="cat", sidecar=True)
    result = stopped.value.result
    assert [path.name for path in result.files] == ["cat_1.png", "cat_2.png"]
    assert [path.name for path in result.sidecars] == ["cat_1.json", "cat_2.json"]


def test_an_interrupt_before_anything_is_sent_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "choose_client", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(GenerationInterrupted) as stopped:
        generate(ImageRequest("a cat"), tmp_path / "out")
    (outcome,) = stopped.value.result.outcomes
    assert outcome == RequestOutcome(error="Not sent, because the run was interrupted")
    assert not (tmp_path / "out").exists()


def _claims_cannot_be_removed(monkeypatch):
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name.endswith(".claimed"):
            raise PermissionError(13, "Permission denied")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)


def test_a_claim_that_cannot_be_removed_does_not_cost_the_result(
    tmp_path, fake_api, monkeypatch, caplog
):
    fake_api()
    _claims_cannot_be_removed(monkeypatch)
    assert len(generate(ImageRequest("a cat"), tmp_path, name="cat").files) == 1
    assert f"Could not remove {tmp_path / '.cat.claimed'}: Permission denied." in caplog.text


@pytest.mark.parametrize(
    ("stop", "raised"),
    [(OSError("connection reset"), GenerationError), (KeyboardInterrupt(), GenerationInterrupted)],
)
def test_a_claim_that_cannot_be_removed_does_not_hide_why_the_run_stopped(
    tmp_path, fake_api, monkeypatch, stop, raised
):
    fake_api([response(image_part()), stop])
    _claims_cannot_be_removed(monkeypatch)
    with pytest.raises(raised) as exc:
        generate(ImageRequest("two cats"), tmp_path, number=2)
    assert len(exc.value.result.files) == 1


def test_several_jobs_share_one_client_which_is_closed_once(tmp_path, monkeypatch):
    client, calls = fake_client()
    choose_client = Mock(return_value=client)
    monkeypatch.setattr(api, "choose_client", choose_client)
    jobs = [Job(ImageRequest("a cat", temperature=t), 1, f"cat_{t}") for t in (0.5, 1.5)]
    report = execution.execute(jobs, tmp_path)
    choose_client.assert_called_once_with(None)
    assert client.closed == 1
    assert [call["config"].temperature for call in calls] == [0.5, 1.5]
    assert [result.files for result in report.results] == [
        (tmp_path / "cat_0.5_1.jpg",),
        (tmp_path / "cat_1.5_1.jpg",),
    ]


def test_every_job_sends_the_same_bytes_of_a_file(tmp_path, fake_api):
    calls = fake_api()
    source = tmp_path / "in.png"
    source.write_bytes(png_bytes("red"))

    class ChangesTheFile(Observer):
        def finished(self, job: int, number: int, outcome: RequestOutcome) -> None:  # noqa: ARG002
            source.write_bytes(png_bytes("blue"))

    jobs = [Job(ImageRequest("a cat", inputs=[source], temperature=t)) for t in (0.2, 0.8)]
    execution.execute(jobs, tmp_path / "out", observer=ChangesTheFile())
    sent = [call["contents"][1].inline_data.data for call in calls]
    assert sent == [png_bytes("red"), png_bytes("red")]


def test_a_file_several_jobs_name_is_read_once(tmp_path, fake_api, monkeypatch):
    fake_api()
    source = tmp_path / "in.png"
    source.write_bytes(png_bytes())
    reads = []
    read_bytes = Path.read_bytes

    def format_count(self: Path) -> bytes:
        reads.append(self)
        return read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", format_count)
    jobs = [Job(ImageRequest("a cat", inputs=[source], temperature=t)) for t in (0.2, 0.8)]
    execution.execute(jobs, tmp_path / "out")
    assert reads == [source]


def test_a_name_that_cannot_be_claimed_stops_every_job_before_any_is_sent(tmp_path, fake_api):
    calls = fake_api()
    # Only the second name is too long for a claim file.
    names = ["a" * 238 + "_pro", "a" * 238 + "_flash-lite"]
    jobs = [Job(ImageRequest("a cat"), 1, name) for name in names]
    with pytest.raises(RequestError, match="Cannot write to the output directory"):
        execution.execute(jobs, tmp_path)
    assert calls == []
    # The first job's claim was released when the second one failed.
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", [OSError("socket gone"), errors.ServerError(500, {})])
def test_a_client_that_fails_to_close_does_not_replace_what_the_run_came_to(
    tmp_path, monkeypatch, caplog, failure
):
    client, _ = fake_client([response(image_part()), OSError("request failed")])
    client.close = Mock(side_effect=failure)
    monkeypatch.setattr(api, "choose_client", lambda _find_key: client)
    result = generate(ImageRequest("a cat"), tmp_path, name="cat")
    assert result.files == (tmp_path / "cat_1.png",)
    assert "Could not close the connection to the API" in caplog.text
    with pytest.raises(GenerationError, match="request failed"):
        generate(ImageRequest("a cat"), tmp_path)


def test_an_interrupt_survives_a_client_that_fails_to_close(tmp_path, monkeypatch):
    client, _ = fake_client([response(image_part()), KeyboardInterrupt()])
    client.close = Mock(side_effect=OSError("socket gone"))
    monkeypatch.setattr(api, "choose_client", lambda _find_key: client)
    with pytest.raises(GenerationInterrupted) as stopped:
        generate(ImageRequest("a cat"), tmp_path, number=2, name="cat")
    assert stopped.value.result.files == (tmp_path / "cat_1.png",)


def test_a_bug_in_closing_the_client_is_not_hidden(tmp_path, monkeypatch):
    client, _ = fake_client()
    client.close = Mock(side_effect=TypeError("a bug"))
    monkeypatch.setattr(api, "choose_client", lambda _find_key: client)
    with pytest.raises(TypeError, match="a bug"):
        generate(ImageRequest("a cat"), tmp_path)


def test_an_output_directory_with_a_null_in_its_name_is_a_request_error(fake_api):
    calls = fake_api()
    with pytest.raises(RequestError, match="null character"):
        generate(ImageRequest("a cat"), "here\0dir")
    assert calls == []


def test_text_that_is_not_unicode_is_a_request_error():
    half_a_pair = chr(0xD800)
    with pytest.raises(RequestError, match="prompt holds text that is not valid Unicode") as e:
        ImageRequest(f"a cat{half_a_pair}")
    assert e.value.options == ("prompt",)


def test_a_record_that_cannot_be_written_as_text_is_a_request_error(
    tmp_path, fake_api, monkeypatch
):
    calls = fake_api()
    # Python represents a file name that is not valid Unicode like this.
    unwritable = {**record_of(ImageRequest("a cat")), "mask": f"/tmp/{chr(0xDC80)}.png"}
    monkeypatch.setattr(execution, "record_of", lambda _request: unwritable)
    with pytest.raises(RequestError, match="cannot be recorded in a sidecar"):
        generate(ImageRequest("a cat"), tmp_path, sidecar=True)
    assert calls == []


def test_a_file_used_twice_in_one_request_is_read_once(tmp_path, fake_api, monkeypatch):
    calls = fake_api()
    base, mask = mask_files(tmp_path)
    reads = []
    read_bytes = Path.read_bytes

    def format_count(self: Path) -> bytes:
        reads.append(self)
        return read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", format_count)
    # The same file is both the base image and a reference.
    request = ImageRequest("Add a balloon", inputs=[base, base], mask=mask)
    generate(request, tmp_path / "out")
    assert reads == [base, mask]
    _, edited, _, reference = calls[0]["contents"]
    assert edited.inline_data.data == reference.inline_data.data


def test_an_upscale_needs_room_for_an_image_of_each_input(tmp_path, fake_api):
    calls = fake_api()
    photo = tmp_path / "photo.png"
    photo.write_bytes(png_bytes())
    # An upscale saves an image for each input, and NAME_1000.json is too long.
    request = UpscaleRequest([photo] * 1000, "4K")
    with pytest.raises(RequestError, match="Cannot write to the output directory"):
        generate(request, tmp_path / "out", name="a" * 246, sidecar=True)
    assert calls == []
    assert list((tmp_path / "out").iterdir()) == []
    generate(
        UpscaleRequest([photo] * 999, "4K"),
        tmp_path / "out",
        name="a" * 246,
    )
    assert len(calls) == 1


def test_a_model_that_finishes_with_nothing_is_reported_as_unexplained(tmp_path, fake_api):
    finished = types.Candidate(
        content=types.Content(parts=[]), finish_reason=types.FinishReason.STOP
    )
    fake_api([types.GenerateContentResponse(candidates=[finished])])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    assert outcome.no_image == NoImage(NoImageKind.UNEXPLAINED, "the model gave no reason")


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ({"prompt_feedback": {"block_reason": "SAFETY"}}, NoImageKind.BLOCKED),
        ({"candidates": [{"finish_reason": "IMAGE_SAFETY"}]}, NoImageKind.STOPPED),
        (
            {"candidates": [{"content": {"parts": [{"inline_data": {"data": b"x"}}]}}]},
            NoImageKind.UNREADABLE,
        ),
    ],
)
def test_each_reason_for_no_image_has_its_kind(tmp_path, fake_api, answer, kind):
    fake_api([types.GenerateContentResponse.model_validate(answer)])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    assert kind_of(outcome) is kind


def _upscale_of(tmp_path: Path, *colours: str) -> tuple[UpscaleRequest, list[Path]]:
    inputs = [tmp_path / f"{colour}.png" for colour in colours]
    for path, colour in zip(inputs, colours, strict=True):
        Image.new("RGB", (4, 4), colour).save(path)
    return UpscaleRequest(inputs, "4K"), inputs


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_an_upscale_says_which_input_each_image_is_of_and_which_has_none(
    tmp_path, fake_api, missing
):
    request, inputs = _upscale_of(tmp_path, "blue", "green", "red")
    parts = [image_part("blue"), image_part("green"), image_part("red")]
    parts[missing] = blob_part(b"")
    fake_api([response(*parts)])
    (outcome,) = generate(request, tmp_path / "out", name="larger").outcomes
    kept = [path for place, path in enumerate(inputs) if place != missing]
    assert [image.source for image in outcome.images] == kept
    assert [image.path.name for image in outcome.images] == ["larger_1.png", "larger_2.png"]
    assert [image.position for image in outcome.images] == [
        place + 1 for place in range(3) if place != missing
    ]
    (unsaved,) = outcome.unsaved
    assert (unsaved.position, unsaved.reason, unsaved.source) == (
        missing + 1,
        "it came empty",
        inputs[missing],
    )


@pytest.mark.parametrize("returned", [2, 4])
def test_an_upscale_that_returns_another_number_of_images_names_no_inputs(
    tmp_path, fake_api, caplog, returned
):
    request, _ = _upscale_of(tmp_path, "blue", "green", "red")
    fake_api([response(*[image_part()] * returned)])
    (outcome,) = generate(request, tmp_path / "out").outcomes
    assert [image.source for image in outcome.images] == [None] * returned
    assert [image.position for image in outcome.images] == list(range(1, returned + 1))
    assert f"held {returned} images for 3 inputs; which is of which is not known" in caplog.text


def test_only_an_upscale_has_sources(tmp_path, fake_api):
    ref = tmp_path / "ref.png"
    Image.new("RGB", (4, 4), "green").save(ref)
    fake_api([response(image_part())])
    (image,) = generate(ImageRequest("a cat", inputs=[ref]), tmp_path / "out").images
    assert image.source is None


def test_the_files_go_where_the_directory_was_when_the_run_was_made_ready(
    tmp_path, fake_api, monkeypatch
):
    here, elsewhere = tmp_path / "here", tmp_path / "elsewhere"
    theirs = elsewhere / "output" / ".demo.claimed"
    theirs.parent.mkdir(parents=True)
    theirs.touch()
    here.mkdir()
    monkeypatch.chdir(here)
    fake_api()
    result = generate(
        ImageRequest("a cat"),
        "output",
        number=2,
        name="demo",
        on_saved=lambda _: monkeypatch.chdir(elsewhere),
    )
    assert sorted(path.name for path in (here / "output").iterdir()) == ["demo_1.jpg", "demo_2.jpg"]
    # Another run's claim, in a directory that this run must not touch.
    assert [path.name for path in theirs.parent.iterdir()] == [".demo.claimed"]
    # Relative to the directory where the run started.
    assert result.files == (Path("output/demo_1.jpg"), Path("output/demo_2.jpg"))


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("sidecar", "false", "sidecar must be True or False, not str"),
        ("sidecar", 0, "sidecar must be True or False, not int"),
        ("on_saved", "print", "on_saved must be a function, not str"),
        ("output_dir", 3, "output_dir must be a path, not int"),
    ],
)
def test_an_argument_of_the_wrong_type_is_refused_before_anything_is_sent(
    tmp_path, fake_api, monkeypatch, argument, value, message
):
    calls = fake_api()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RequestError, match=message):
        generate_image("A private prompt", **{argument: value})
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_an_on_saved_that_fails_is_warned_about_and_the_run_goes_on(tmp_path, fake_api, caplog):
    calls = fake_api()
    told = Mock(side_effect=ValueError("no such listener"))
    result = generate(ImageRequest("a cat"), tmp_path, number=2, name="cat", on_saved=told)
    assert result.files == (tmp_path / "cat_1.jpg", tmp_path / "cat_2.jpg")
    assert len(calls) == 2
    assert f"on_saved failed for {tmp_path / 'cat_1.jpg'}: ValueError('no such listener')" in (
        caplog.text
    )


def test_an_on_saved_that_fails_as_a_disk_does_is_not_taken_for_one(tmp_path, fake_api):
    fake_api()
    told = Mock(side_effect=OSError(28, "No space left on device"))
    assert len(generate(ImageRequest("a cat"), tmp_path, on_saved=told).files) == 1


def test_a_bug_says_what_the_run_had_saved(tmp_path, fake_api):
    fake_api([response(image_part()), TypeError("'int' object is not iterable")])
    with pytest.raises(TypeError, match="not iterable") as exc:
        generate(ImageRequest("a cat"), tmp_path, number=2, name="cat")
    assert exc.value.__notes__ == [f"Saved before this error: {tmp_path / 'cat_1.png'}"]


def test_a_bug_before_anything_was_saved_has_nothing_added(tmp_path, fake_api):
    fake_api([TypeError("a bug")])
    with pytest.raises(TypeError) as exc:
        generate(ImageRequest("a cat"), tmp_path)
    assert not hasattr(exc.value, "__notes__")


def test_an_interrupt_while_cleaning_up_keeps_what_the_run_came_to(tmp_path, monkeypatch):
    client, _ = fake_client()
    client.close = Mock(side_effect=KeyboardInterrupt())
    monkeypatch.setattr(api, "choose_client", lambda _find_key: client)
    with pytest.raises(GenerationInterrupted) as stopped:
        generate(ImageRequest("a cat"), tmp_path, name="cat")
    assert stopped.value.result.files == (tmp_path / "cat_1.jpg",)


def test_what_is_called_a_jpeg_and_is_not_an_image_is_not_saved(tmp_path, fake_api):
    fake_api([response(blob_part(b"<html>Bad gateway</html>", "image/jpeg"))])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    assert outcome.images == ()
    assert kind_of(outcome) is NoImageKind.UNREADABLE
    assert [image.reason for image in outcome.unsaved] == ["it is not an image that can be read"]
    assert list(tmp_path.iterdir()) == []


def test_a_run_keeps_its_directory_when_the_working_directory_changes(
    tmp_path, fake_api, monkeypatch
):
    here, elsewhere = tmp_path / "here", tmp_path / "elsewhere"
    another = elsewhere / "output" / "demo_2.jpg"
    another.parent.mkdir(parents=True)
    another.write_bytes(b"another run's")
    here.mkdir()
    monkeypatch.chdir(here)
    fake_api()
    told: list[Path] = []

    def on_saved(path: Path) -> None:
        told.append(path)
        monkeypatch.chdir(elsewhere)

    generate(ImageRequest("a cat"), "output", number=2, name="demo", on_saved=on_saved)
    # The paths are under the directory as given. The files are where it was at the start.
    assert told == [Path("output/demo_1.jpg"), Path("output/demo_2.jpg")]
    assert sorted(path.name for path in (here / "output").iterdir()) == ["demo_1.jpg", "demo_2.jpg"]
    assert another.read_bytes() == b"another run's"


def test_a_file_that_cannot_be_written_costs_no_other_image_of_its_response(
    tmp_path, fake_api, monkeypatch
):
    request, inputs = _upscale_of(tmp_path, "blue", "green", "red")
    calls = fake_api([response(image_part("blue"), image_part("green"), image_part("red"))])
    refuse_to_create(monkeypatch, "_2.png", OSError(28, "No space left on device"))
    with pytest.raises(GenerationError, match="No space left on device") as exc:
        generate(request, tmp_path / "out", name="big", number=2)
    failed, not_sent = exc.value.result.outcomes
    assert [(image.position, image.source) for image in failed.images] == [
        (1, inputs[0]),
        (3, inputs[2]),
    ]
    assert [(image.position, image.reason, image.source) for image in failed.unsaved] == [
        (2, "it could not be written (No space left on device)", inputs[1])
    ]
    assert failed.no_image is None
    # The next images would go to the same disk.
    message = f"Cannot write {tmp_path / 'out' / 'big_2.png'}: No space left on device"
    assert failed.error == message
    assert not_sent.error == f"Not sent, because an earlier request failed: {message}"
    assert len(calls) == 1


def test_a_response_of_which_nothing_could_be_written_did_hold_images(
    tmp_path, fake_api, monkeypatch
):
    fake_api([response(types.Part(text="Here."), image_part())])
    refuse_to_create(monkeypatch, ".png", OSError(28, "No space left on device"))
    with pytest.raises(GenerationError) as exc:
        generate(ImageRequest("a cat"), tmp_path)
    (outcome,) = exc.value.result.outcomes
    assert (outcome.images, outcome.text, outcome.no_image) == ((), ("Here.",), None)


def test_an_image_whose_sidecar_fails_is_still_a_saved_image(tmp_path, fake_api, monkeypatch):
    fake_api([response(image_part(), image_part())])
    refuse_to_create(monkeypatch, "_1.json", OSError(28, "No space left on device"))
    with pytest.raises(GenerationError, match=r"cat_1\.json: No space left") as exc:
        generate(ImageRequest("a cat"), tmp_path, name="cat", sidecar=True)
    assert [
        (image.path.name, image.sidecar and image.sidecar.name) for image in exc.value.result.images
    ] == [("cat_1.png", None), ("cat_2.png", "cat_2.json")]


def test_an_svg_and_its_preview_are_one_image_when_inputs_are_matched(tmp_path, fake_api, caplog):
    request, _ = _upscale_of(tmp_path, "blue", "green", "red")
    fake_api([response(svg_part(), image_part(), image_part())])
    (outcome,) = generate(request, tmp_path / "out").outcomes
    # Three parts but only two images, so they do not match the three inputs.
    assert [(image.position, image.source) for image in outcome.images] == [(1, None), (2, None)]
    assert "held 2 images for 3 inputs" in caplog.text


def test_an_outcome_says_how_many_times_the_request_was_sent(tmp_path, fake_api):
    fake_api([_busy(), response(image_part()), response(image_part())])
    result = generate(ImageRequest("a cat"), tmp_path, number=2)
    assert [outcome.attempts for outcome in result.outcomes] == [2, 1]


def test_an_interrupt_while_cleaning_up_after_a_failure_keeps_what_was_saved(tmp_path, monkeypatch):
    client, _ = fake_client([response(image_part()), OSError("request failed")])
    client.close = Mock(side_effect=KeyboardInterrupt())
    monkeypatch.setattr(api, "choose_client", lambda _find_key: client)
    with pytest.raises(GenerationInterrupted) as stopped:
        generate(ImageRequest("a cat"), tmp_path, number=2, name="cat")
    assert stopped.value.result.files == (tmp_path / "cat_1.png",)
    assert stopped.value.result.outcomes[1].error == "request failed"


def test_a_response_gives_up_its_images_once_they_are_saved(tmp_path, fake_api, monkeypatch):
    fake_api([response(image_part(), image_part()), response(image_part())])
    held: list[weakref.ref[object]] = []

    def watched(body: str) -> object:
        # Saved images are freed before the next request is sent.
        gc.collect()
        assert all(image() is None for image in held)
        answer = read_answer(body)
        held.extend(weakref.ref(image) for image in answer.images)
        return answer

    monkeypatch.setattr(api, "read_answer", watched)
    generate(ImageRequest("a cat"), tmp_path, number=2)
    assert len(held) == 3


def test_a_last_name_that_does_not_fit_gives_up_the_names_before_it(tmp_path, fake_api):
    calls = fake_api()
    jobs = [Job(ImageRequest("a cat"), 1, name) for name in ("tabby", "a" * 300)]
    with pytest.raises(RequestError, match="Cannot write to the output directory"):
        execution.execute(jobs, tmp_path)
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_a_stop_as_a_name_is_reserved_leaves_no_claim_behind(tmp_path, fake_api, monkeypatch):
    calls = fake_api()
    made: Iterator[Callable[..., object]] = iter(
        [reservation.Reservation, Mock(side_effect=KeyboardInterrupt())]
    )
    monkeypatch.setattr(reservation, "Reservation", lambda *args: next(made)(*args))
    jobs = [Job(ImageRequest("a cat"), 1, name) for name in ("one", "two")]
    assert execution.execute(jobs, tmp_path).interrupted
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_a_bug_after_a_response_is_saved_says_which_files_it_wrote(tmp_path, fake_api, monkeypatch):
    fake_api([response(image_part()), response(image_part())])
    outcomes = Mock(side_effect=[RequestOutcome(1), RuntimeError("a bug")])
    monkeypatch.setattr(execution, "RequestOutcome", outcomes)
    with pytest.raises(RuntimeError, match="a bug") as exc:
        generate(ImageRequest("a cat"), tmp_path, name="cat", number=2)
    (note,) = exc.value.__notes__
    assert note == f"Saved before this error: {tmp_path / 'cat_1.png'}, {tmp_path / 'cat_2.png'}"


def test_a_name_a_sidecar_cannot_hold_is_refused_before_anything_is_sent(
    tmp_path, fake_api, monkeypatch
):
    calls = fake_api()

    def reserve_a_name_that_is_not_text(
        _stack: ExitStack, directory: Path, _wanted: object
    ) -> list[reservation.Reservation]:
        # The form in which Python returns a file name that is not valid Unicode.
        return [reservation.Reservation(directory, directory, "caf\udce9")]

    monkeypatch.setattr(execution, "reserve", reserve_a_name_that_is_not_text)
    with pytest.raises(RequestError, match="cannot be recorded in a sidecar"):
        generate(ImageRequest("a cat"), tmp_path, sidecar=True)
    assert calls == []


def test_a_raster_in_another_candidate_is_not_an_svgs_preview(tmp_path, fake_api):
    fake_api([response_of([svg_part()], [image_part()], [svg_part(), image_part()])])
    (outcome,) = generate(ImageRequest("a logo", svg=True), tmp_path, name="logo").outcomes
    assert [
        (image.path.name, image.preview and image.preview.name) for image in outcome.images
    ] == [("logo_1.svg", None), ("logo_2.png", None), ("logo_3.svg", "logo_3.png")]


def test_an_upscale_answered_in_several_candidates_names_no_inputs(tmp_path, fake_api, caplog):
    request, _ = _upscale_of(tmp_path, "blue", "green")
    fake_api([response_of([image_part("blue")], [image_part("green")])])
    result = generate(request, tmp_path / "out", sidecar=True)
    assert [image.source for image in result.images] == [None, None]
    for sidecar in result.sidecars:
        assert json.loads(sidecar.read_text(encoding="utf-8"))["image"]["source"] is None
    assert "held 2 images for 2 inputs, in more than one candidate; which is" in caplog.text


def test_an_upscale_answered_in_one_candidate_of_several_names_its_inputs(tmp_path, fake_api):
    request, inputs = _upscale_of(tmp_path, "blue", "green")
    fake_api([response_of([types.Part(text="Here.")], [image_part("blue"), image_part("green")])])
    result = generate(request, tmp_path / "out")
    assert [image.source for image in result.images] == inputs


def test_a_candidate_that_stopped_is_why_there_was_no_image(tmp_path, fake_api):
    words = types.Candidate(content=types.Content(parts=[types.Part(text="No.")]))
    stopped = types.Candidate(finish_reason=types.FinishReason.IMAGE_SAFETY)
    fake_api([types.GenerateContentResponse(candidates=[words, stopped])])
    (outcome,) = generate(ImageRequest("a cat"), tmp_path).outcomes
    assert kind_of(outcome) is NoImageKind.STOPPED
