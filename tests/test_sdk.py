"""Tests of generate() with the real SDK, over a transport that answers locally.

They cover what the SDK does with a config and with an answer. The other tests use a
fake client instead.
"""

import base64
import importlib
import json
import sys
from typing import Any

import pytest
from google.genai import types

# Imported from its own module, because conftest.py blocks genai.Client.
from google.genai.client import Client

from gemini_imagegen import (
    GenerationError,
    GenerationInterrupted,
    ImageRequest,
    NoImage,
    NoImageKind,
    UpscaleRequest,
    cli,
    generate,
)
from gemini_imagegen import api as api_module
from gemini_imagegen.answer import read_answer
from tests.helpers import kind_of, mask_files, png_bytes, refuse_to_create


def _http_library() -> Any:
    """Return the HTTP library that the SDK uses: httpx2, or httpx in older releases."""
    for name in ("httpx2", "httpx"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise AssertionError("the SDK has no HTTP library installed")


httpx = _http_library()
IMAGE = {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png_bytes()).decode()}}


def _spelt_one_way(sent: Any) -> Any:
    """Return sent with camelCase keys. The SDK also sends snake_case, which the API takes."""
    if isinstance(sent, list):
        return [_spelt_one_way(item) for item in sent]
    if not isinstance(sent, dict):
        return sent
    return {
        "".join((word.capitalize() if i else word) for i, word in enumerate(key.split("_"))): (
            _spelt_one_way(value)
        )
        for key, value in sent.items()
    }


def answer(*parts: dict[str, Any], **rest: Any) -> dict[str, Any]:
    """Return the JSON of a response with these parts."""
    candidate = {"content": {"role": "model", "parts": list(parts)}, "finishReason": "STOP"}
    return {"candidates": [candidate], **rest}


@pytest.fixture
def api(monkeypatch):
    """Return (connect, requests seen). connect(*answers) returns a client.

    Each answer is a status and a JSON body (or bytes, for a body that is not JSON), or
    an exception or an interrupt to raise.
    """
    seen: list[tuple[str, dict[str, Any]]] = []
    clients: list[Client] = []
    # This variable would make the SDK send requests elsewhere.
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)

    def connect(*answers: Any) -> Client:
        waiting = iter(answers)

        def handler(request: Any) -> Any:
            seen.append((str(request.url), _spelt_one_way(json.loads(request.content))))
            reply = next(waiting)
            if isinstance(reply, BaseException):
                raise reply
            if isinstance(reply, bytes):
                return httpx.Response(200, content=reply, headers={"content-type": "text/html"})
            status, body = reply
            return httpx.Response(status, json=body)

        options = types.HttpOptions(client_args={"transport": httpx.MockTransport(handler)})
        # Set vertexai explicitly, or the SDK reads it from the environment.
        clients.append(Client(api_key="not-a-key", vertexai=False, http_options=options))
        return clients[-1]

    yield connect, seen
    for client in clients:
        client.close()


def refusal(status: int, message: str) -> tuple[int, dict[str, Any]]:
    return status, {"error": {"code": status, "message": message, "status": "REFUSED"}}


def test_a_request_is_sent_as_the_api_takes_it_and_its_image_is_saved(api, tmp_path):
    connect, seen = api
    request = ImageRequest("A cat", aspect_ratio="16:9", temperature=0.5, thinking_level="high")
    result = generate(request, tmp_path, client=connect((200, answer({"text": "Here."}, IMAGE))))
    (url, body), (outcome,) = seen[0], result.outcomes
    assert url.endswith(f"/models/{request.model_id}:generateContent")
    assert "/v1alpha/" not in url
    assert body["contents"] == [{"parts": [{"text": "A cat"}], "role": "user"}]
    assert body["generationConfig"]["imageConfig"] == {"aspectRatio": "16:9"}
    assert body["generationConfig"]["temperature"] == 0.5
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}
    assert outcome.text == ("Here.",)
    assert outcome.images[0].path.read_bytes() == png_bytes()


def test_a_mask_edit_goes_to_the_preview_version_with_its_files_inline(api, tmp_path):
    connect, seen = api
    base, mask = mask_files(tmp_path)
    request = ImageRequest("Add a balloon", inputs=[base], mask=mask, transparent=True)
    generate(request, tmp_path / "out", client=connect((200, answer(IMAGE))))
    url, body = seen[0]
    assert "/v1alpha/" in url
    assert body["generationConfig"]["imageConfig"]["background"] == "TRANSPARENT"
    text, *files = body["contents"][0]["parts"]
    assert text == {"text": "Add a balloon"}
    assert [part["inlineData"]["mimeType"] for part in files] == ["image/jpeg", "image/png"]
    # The SDK encodes bytes in the URL-safe alphabet, without padding.
    sent = files[0]["inlineData"]["data"]
    assert base64.urlsafe_b64decode(sent + "=" * (-len(sent) % 4)) == base.read_bytes()


def test_an_answer_in_several_responses_is_asked_for_until_it_is_complete(api, tmp_path):
    connect, seen = api
    # The SDK follows these by itself, but not when it is asked for the answer as it came.
    first, second = answer({"text": "One."}, IMAGE), answer({"text": "Two."})
    first["candidates"][0] |= {"finishReason": "CONTINUATION", "continuationToken": "b25l"}
    second["candidates"][0] |= {"finishReason": "CONTINUATION", "continuationToken": "dHdv"}
    client = connect((200, first), (200, second), (200, answer(IMAGE)))
    (outcome,) = generate(ImageRequest("A cat"), tmp_path, client=client).outcomes
    assert (outcome.text, len(outcome.images), outcome.attempts) == (("One.", "Two."), 2, 3)
    bodies = [body for _, body in seen]
    assert [body.pop("continuationToken", None) for body in bodies] == [None, "b25l", "dHdv"]
    assert bodies[0] == bodies[1] == bodies[2]


def to_be_continued(*parts: dict[str, Any], token: str = "b25l", **rest: Any) -> dict[str, Any]:
    """Return the JSON of a response that ends with a token to ask for the next one with."""
    content = {"content": {"role": "model", "parts": list(parts)}} if parts else {}
    return {"candidates": [{**content, "continuationToken": token, **rest}]}


@pytest.mark.parametrize("parts", [[{"text": "One."}], []])
@pytest.mark.parametrize("reason", [{}, {"finishReason": None}, {"finishReason": "CONTINUATION"}])
def test_a_token_is_followed_whenever_the_sdk_would_follow_it(api, tmp_path, parts, reason):
    connect, seen = api
    answers = [(200, to_be_continued(*parts, **reason)), (200, answer(IMAGE))]
    connect(*answers).models.generate_content(model="m", contents="A cat")
    (outcome,) = generate(ImageRequest("A cat"), tmp_path, client=connect(*answers)).outcomes
    assert [body.get("continuationToken") for _, body in seen] == [None, "b25l"] * 2
    assert (len(outcome.images), len(outcome.text)) == (1, len(parts))


@pytest.mark.filterwarnings("ignore:.*is not a valid FinishReason")
@pytest.mark.parametrize("reason", ["STOP", ""])
def test_a_token_is_not_followed_when_the_sdk_would_not_follow_it(api, tmp_path, reason):
    connect, seen = api
    finished = (200, to_be_continued(IMAGE, finishReason=reason))
    connect(finished).models.generate_content(model="m", contents="A cat")
    result = generate(ImageRequest("A cat"), tmp_path, client=connect(finished))
    assert (len(seen), len(result.images)) == (2, 1)


def test_an_answer_that_goes_round_in_a_circle_is_a_failure(api, tmp_path):
    connect, seen = api
    circle = [to_be_continued(IMAGE, token=token) for token in ("b25l", "dHdv", "b25l")]
    client = connect(*[(200, body) for body in circle], (200, answer(IMAGE)))
    with pytest.raises(GenerationError, match="has no end") as exc:
        generate(ImageRequest("A cat"), tmp_path, client=client)
    (outcome,) = exc.value.result.outcomes
    assert (len(seen), outcome.attempts, len(outcome.images)) == (3, 3, 3)


@pytest.mark.parametrize("ending", [refusal(500, "failure"), KeyboardInterrupt()])
def test_what_came_before_the_rest_of_an_answer_failed_is_kept(api, tmp_path, ending):
    connect, _ = api
    client = connect((200, to_be_continued({"text": "One."}, IMAGE)), ending)
    with pytest.raises((GenerationError, GenerationInterrupted)) as exc:
        generate(ImageRequest("A cat"), tmp_path, name="cat", client=client)
    assert isinstance(exc.value, (GenerationError, GenerationInterrupted))
    (outcome,) = exc.value.result.outcomes
    assert (outcome.attempts, outcome.text) == (2, ("One.",))
    assert outcome.files == (tmp_path / "cat_1.png",)
    assert outcome.files[0].read_bytes() == png_bytes()
    interrupted = isinstance(ending, KeyboardInterrupt)
    assert outcome.error == (
        "Interrupted" if interrupted else "The API answered HTTP 500 REFUSED: failure"
    )


@pytest.mark.parametrize(
    ("ending", "error"),
    [
        (refusal(500, "failure"), "The API answered HTTP 500 REFUSED: failure"),
        (KeyboardInterrupt(), "Interrupted"),
    ],
)
def test_a_failed_rest_does_not_hide_a_file_that_cannot_be_written(
    api, tmp_path, monkeypatch, ending, error
):
    connect, seen = api
    refuse_to_create(monkeypatch, "_1.png", OSError(28, "No space left on device"))
    client = connect((200, to_be_continued(IMAGE)), ending)
    with pytest.raises((GenerationError, GenerationInterrupted)) as exc:
        generate(ImageRequest("A cat"), tmp_path, number=2, name="cat", client=client)
    assert isinstance(exc.value, (GenerationError, GenerationInterrupted))
    first, second = exc.value.result.outcomes
    unwritten = f"Cannot write {tmp_path / 'cat_1.png'}: No space left on device"
    assert first.error == f"{error}; {unwritten}"
    assert second.error == f"Not sent, because an earlier request failed: {unwritten}"
    assert len(seen) == 2


def test_an_upscale_whose_rest_failed_says_that_its_images_are_not_matched(api, tmp_path, caplog):
    connect, _ = api
    inputs = [tmp_path / "a.png", tmp_path / "b.png"]
    for path in inputs:
        path.write_bytes(png_bytes())
    client = connect((200, to_be_continued(IMAGE)), refusal(500, "failure"))
    with pytest.raises(GenerationError) as exc:
        generate(UpscaleRequest(inputs, "2K"), tmp_path / "out", client=client)
    assert [image.source for image in exc.value.result.images] == [None]
    assert "held 1 images for 2 inputs; which is of which is not known" in caplog.text


def test_a_failed_rest_without_an_image_has_an_error_and_no_other_reason(api, tmp_path, caplog):
    connect, _ = api
    client = connect((200, to_be_continued({"text": "One."})), refusal(500, "failure"))
    with pytest.raises(GenerationError) as exc:
        generate(ImageRequest("A cat"), tmp_path, client=client)
    (outcome,) = exc.value.result.outcomes
    assert (outcome.text, outcome.no_image) == (("One.",), None)
    assert "held no image" not in caplog.text


def test_why_a_continued_answer_has_no_image_is_judged_from_all_of_it(api, tmp_path):
    connect, _ = api
    first = answer({"text": "No picture today."})
    first["candidates"][0] |= {"finishReason": "CONTINUATION", "continuationToken": "b25l"}
    result = generate(
        ImageRequest("A cat"), tmp_path, client=connect((200, first), (200, answer()))
    )
    assert kind_of(result.outcomes[0]) is NoImageKind.TEXT_ONLY


def test_an_answer_that_breaks_off_without_a_token_has_stopped(api, tmp_path):
    connect, _ = api
    broken_off = {"candidates": [{"finishReason": "CONTINUATION"}]}
    result = generate(ImageRequest("A cat"), tmp_path, client=connect((200, broken_off)))
    reason = "the model stopped (CONTINUATION)"
    assert result.outcomes[0].no_image == NoImage(NoImageKind.STOPPED, reason)


def test_a_busy_api_is_asked_again(api, tmp_path, waits):
    connect, seen = api
    busy = refusal(503, "The model is overloaded")
    result = generate(
        ImageRequest("A cat"), tmp_path, client=connect(busy, busy, (200, answer(IMAGE)))
    )
    assert (len(seen), waits, len(result.files)) == (3, [2, 8], 1)


def test_a_refusal_is_a_generation_error_with_the_apis_words(api, tmp_path):
    connect, _ = api
    with pytest.raises(GenerationError, match="Unknown name"):
        generate(ImageRequest("A cat"), tmp_path, client=connect(refusal(400, "Unknown name")))


def test_an_answer_that_is_not_json_is_a_generation_error(api, tmp_path):
    connect, _ = api
    with pytest.raises(GenerationError, match="could not be read as JSON") as exc:
        generate(ImageRequest("A cat"), tmp_path, client=connect(b"<html>Bad gateway</html>"))
    cause = exc.value.__cause__
    assert cause is not None
    assert str(cause).startswith("The API's answer could not be read as JSON")


@pytest.fixture
def digit_limit():
    """Set Python's limit for the digits of a number, which the environment can change."""
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(1000)
    yield 1000
    sys.set_int_max_str_digits(before)


@pytest.mark.parametrize("is_long_number", [True, False])
def test_json_that_python_refuses_fails_its_own_request_alone(
    api, tmp_path, digit_limit, is_long_number
):
    connect, seen = api
    body = b'{"n": ' + b"9" * (digit_limit + 1) + b"}" if is_long_number else b"[" * 200_000
    client = connect((200, answer(IMAGE)), body, (200, answer(IMAGE)))
    with pytest.raises(GenerationError, match="could not be read as JSON") as exc:
        generate(ImageRequest("A cat"), tmp_path, number=3, client=client)
    outcomes = exc.value.result.outcomes
    assert (len(seen), [len(outcome.images) for outcome in outcomes]) == (3, [1, 0, 1])
    assert [outcome.error is None for outcome in outcomes] == [True, False, True]


@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("encode", [base64.b64encode, base64.urlsafe_b64encode])
def test_an_image_is_read_in_every_form_of_base64_that_the_sdk_reads(encode, padded):
    data = bytes.fromhex("fbefbeff")
    written = encode(data).decode()  # "++++/w==" or "----_w=="
    body = answer({"inlineData": {"data": written if padded else written.rstrip("=")}})
    parts = types.GenerateContentResponse.model_validate(body).parts
    assert parts is not None
    assert parts[0].inline_data == types.Blob(data=data)
    assert read_answer(json.dumps(body)).images[0].data == data


def test_an_image_that_is_not_base64_is_a_generation_error_that_keeps_what_was_saved(api, tmp_path):
    connect, _ = api
    broken = {"inlineData": {"mimeType": "image/png", "data": "a"}}
    client = connect((200, answer(IMAGE)), (200, answer(broken)))
    with pytest.raises(GenerationError, match="The API's answer could not be read") as exc:
        generate(ImageRequest("A cat"), tmp_path, number=2, name="cat", client=client)
    assert exc.value.result.files == (tmp_path / "cat_1.png",)
    cause = exc.value.__cause__
    assert cause is not None
    assert "in data" in str(cause)


def test_the_environment_does_not_choose_vertex_ai_for_these_tests(api, tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    connect, seen = api
    generate(ImageRequest("A cat"), tmp_path, client=connect((200, answer(IMAGE))))
    assert "generativelanguage.googleapis.com" in seen[0][0]


def test_a_connection_that_fails_is_a_generation_error(api, tmp_path):
    connect, _ = api
    with pytest.raises(GenerationError, match="no route"):
        generate(ImageRequest("A cat"), tmp_path, client=connect(httpx.ConnectError("no route")))


def test_a_blocked_prompt_is_read_from_the_answer(api, tmp_path):
    connect, _ = api
    blocked = {"promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "Not that."}}
    result = generate(ImageRequest("A cat"), tmp_path, client=connect((200, blocked)))
    reason = "the prompt was blocked (SAFETY): Not that"
    assert result.outcomes[0].no_image == NoImage(NoImageKind.BLOCKED, reason)


@pytest.mark.parametrize(
    "body",
    [
        None,
        {},
        {"error": {"code": 500, "message": "failure"}},
        {"candidates": []},
        {"promptFeedback": {"safetyRatings": []}, "modelVersion": "nb3"},
        {"promptFeedback": {"blockReasonMessage": " "}},
        {"promptFeedback": {"blockReason": ""}},
        {"promptFeedback": {"blockReason": " "}, "candidates": [{}]},
        {"candidates": [None]},
        {"candidates": [{}, {}]},
        {"error": {"code": 500, "message": "failure"}, "candidates": [{}]},
        {"candidates": [{"index": 0, "content": {"role": "model", "parts": []}}]},
        {"candidates": [{"content": {"parts": [{}, {"text": ""}]}}]},
        {"candidates": [{"finishReason": "", "finishMessage": " "}]},
    ],
)
def test_an_answer_with_nothing_in_it_is_a_failure_that_keeps_what_was_saved(api, tmp_path, body):
    connect, seen = api
    client = connect((200, answer(IMAGE)), (200, body))
    with pytest.raises(GenerationError, match="The API's answer held nothing") as exc:
        generate(ImageRequest("A cat"), tmp_path, number=2, name="cat", client=client)
    assert exc.value.result.files == (tmp_path / "cat_1.png",)
    # The request is not repeated, because it may have been charged for.
    assert (len(seen), [one.attempts for one in exc.value.result.outcomes]) == (2, [1, 1])


def test_a_model_that_stopped_or_was_kept_from_answering_did_answer(api, tmp_path):
    connect, _ = api
    blocked = {"promptFeedback": {"blockReason": "SAFETY"}}
    stopped = {"candidates": [{"finishReason": "IMAGE_SAFETY"}]}
    client = connect((200, blocked), (200, stopped), (200, answer(IMAGE)))
    result = generate(ImageRequest("A cat"), tmp_path, number=3, client=client)
    assert [kind_of(outcome) for outcome in result.outcomes] == [
        NoImageKind.BLOCKED,
        NoImageKind.STOPPED,
        None,
    ]


def test_a_block_explained_by_a_message_alone_is_a_block(api, tmp_path):
    connect, _ = api
    blocked = {"promptFeedback": {"blockReasonMessage": "Not allowed."}}
    result = generate(ImageRequest("A cat"), tmp_path, client=connect((200, blocked)))
    (outcome,) = result.outcomes
    assert outcome.no_image == NoImage(NoImageKind.BLOCKED, "the prompt was blocked: Not allowed")


def test_an_empty_candidate_fails_its_own_request_alone(api, tmp_path, monkeypatch, capsys):
    connect, seen = api
    client = connect((200, answer(IMAGE)), (200, {"candidates": [{}]}), (200, answer(IMAGE)))
    monkeypatch.setattr(api_module, "choose_client", lambda _find_key: client)
    argv = ["A cat", "-n", "3", "--name", "cat", "--json", "-o", str(tmp_path)]
    assert cli.main(argv) == cli.EXIT_FAILED
    document = json.loads(capsys.readouterr().out)
    assert document["error"].startswith("The API's answer held nothing")
    assert document["files"] == [str(tmp_path / "cat_1.png"), str(tmp_path / "cat_2.png")]
    errors = [answered["error"] for answered in document["runs"][0]["requests"]]
    assert (len(seen), errors) == (3, [None, document["error"], None])


@pytest.mark.parametrize(
    ("body", "kind", "reason"),
    [
        (
            {"promptFeedback": {"blockReason": "BLOCKED_REASON_UNSPECIFIED"}},
            NoImageKind.BLOCKED,
            "the prompt was blocked (BLOCKED_REASON_UNSPECIFIED)",
        ),
        (
            {"candidates": [{"finishMessage": "Not that."}]},
            NoImageKind.STOPPED,
            "the model stopped: Not that",
        ),
        (
            {"candidates": [{}, {"finishReason": "STOP"}]},
            NoImageKind.UNEXPLAINED,
            "the model gave no reason",
        ),
        (
            {"candidates": [{"content": {"parts": [{"text": "Hm.", "thought": True}]}}]},
            NoImageKind.UNEXPLAINED,
            "the model gave no reason",
        ),
        (
            {"candidates": [{"content": {"parts": [{"a\n\x1b[2J": 1}]}}]},
            NoImageKind.UNREADABLE,
            "the model returned something of an unknown kind (a \\x1b[2J)",
        ),
        (
            {"candidates": [{"finishReason": "OTHER", "finishMessage": "Not\n\x1b[2Jthat."}]},
            NoImageKind.STOPPED,
            "the model stopped (OTHER): Not \\x1b[2Jthat",
        ),
        (
            {"candidates": [{"content": {"parts": [{"inlineData": {}}]}}]},
            NoImageKind.UNREADABLE,
            "what the model returned could not be read as an image",
        ),
        (
            {"candidates": [{"finishReason": "", "content": {"parts": [{"text": "No."}]}}]},
            NoImageKind.TEXT_ONLY,
            "the model answered in words alone",
        ),
        (
            {"candidates": [{"content": {"parts": [{"text": "No."}, {"thoughtSignature": "YQ"}]}}]},
            NoImageKind.TEXT_ONLY,
            "the model answered in words alone",
        ),
        (
            {
                "candidates": [
                    {"content": {"parts": [{"text": "Here."}, *[{"inline_data": {}}] * 2]}}
                ]
            },
            NoImageKind.UNREADABLE,
            "the model returned something of an unknown kind (inline_data)",
        ),
    ],
)
def test_an_answer_that_says_anything_is_reported_with_what_it_says(
    api, tmp_path, body, kind, reason
):
    connect, _ = api
    (outcome,) = generate(ImageRequest("A cat"), tmp_path, client=connect((200, body))).outcomes
    assert outcome.no_image == NoImage(kind, reason)


def test_an_empty_candidate_does_not_hide_a_good_one(api, tmp_path):
    connect, _ = api
    body = {"candidates": [{}, answer(IMAGE)["candidates"][0]]}
    result = generate(ImageRequest("A cat"), tmp_path, name="cat", client=connect((200, body)))
    assert result.files == (tmp_path / "cat_1.png",)


def test_what_every_candidate_holds_is_kept(api, tmp_path):
    connect, _ = api
    words, first, second = (answer(part) for part in ({"text": "Here."}, IMAGE, IMAGE))
    body = {"candidates": [one["candidates"][0] for one in (words, first, second)]}
    result = generate(ImageRequest("A cat"), tmp_path, name="cat", client=connect((200, body)))
    (outcome,) = result.outcomes
    assert outcome.text == ("Here.",)
    assert [(image.path.name, image.position) for image in outcome.images] == [
        ("cat_1.png", 1),
        ("cat_2.png", 2),
    ]


@pytest.mark.parametrize(
    "image",
    [
        {"mimeType": "image/png"},
        {"mimeType": "image/png", "data": None},
        {"mimeType": "image/png", "data": ""},
    ],
)
@pytest.mark.parametrize("words", [[], [{"text": "Here you go."}]])
def test_an_image_that_came_without_its_data_is_unreadable_whatever_was_said(
    api, tmp_path, image, words
):
    connect, _ = api
    client = connect((200, answer({"inlineData": image}, *words)))
    (outcome,) = generate(ImageRequest("A cat"), tmp_path, client=client).outcomes
    assert kind_of(outcome) is NoImageKind.UNREADABLE
    assert outcome.text == tuple(part["text"] for part in words)


@pytest.mark.parametrize(
    "preview",
    [
        {"mimeType": "image/png"},
        {"mimeType": "image/png", "data": None},
        {"mimeType": "image/png", "data": ""},
    ],
)
def test_an_svg_preview_that_came_without_its_data_keeps_its_place(api, tmp_path, preview):
    connect, _ = api
    svg = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg"/>').decode()
    parts = [
        {"inlineData": {"mimeType": "image/svg+xml", "data": svg}},
        {"inlineData": preview},
        IMAGE,
    ]
    request = ImageRequest("A logo", svg=True)
    result = generate(
        request, tmp_path, name="logo", sidecar=True, client=connect((200, answer(*parts)))
    )
    # The empty preview still counts, so the next image is not taken for it.
    assert [(image.path.name, image.preview) for image in result.images] == [
        ("logo_1.svg", None),
        ("logo_2.png", None),
    ]
    assert [path.name for path in result.sidecars] == ["logo_1.json", "logo_2.json"]


@pytest.mark.parametrize(
    "body",
    [
        {"candidates": 42},
        {"candidates": [42]},
        {"candidates": [{"content": 5}]},
        {"candidates": [{"content": {"parts": 7}}]},
        {"promptFeedback": 3},
        {"candidates": [{"content": {"parts": [{"text": 0}]}, "finishReason": "STOP"}]},
        {"candidates": [{"content": {"parts": [{"inlineData": False}]}, "finishReason": "STOP"}]},
        {"candidates": [{"content": {"parts": [{**IMAGE, "thought": "false"}]}}]},
    ],
)
def test_an_answer_of_the_wrong_shape_is_a_generation_error_that_keeps_what_was_saved(
    api, tmp_path, body
):
    connect, _ = api
    client = connect((200, answer(IMAGE)), (200, body))
    with pytest.raises(GenerationError, match="The API's answer could not be read") as exc:
        generate(ImageRequest("A cat"), tmp_path, number=2, name="cat", client=client)
    assert exc.value.result.files == (tmp_path / "cat_1.png",)
