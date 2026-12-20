"""Image generation with Gemini image models (generate_content).

generate() sends an ImageRequest; generate_image() builds the request from
keyword arguments first. The rest lives in models.py (the MODEL_SPECS table),
request.py (ImageRequest and its checks), inputs.py (the inputs, classified
by name), formats.py (the output formats and their encoders), parts.py
(reading the input files), client.py (authentication), output.py (saving the
images), records.py (the record of a request kept with its images), result.py
(what a run returns) and errors.py (what all of them raise). cli.py is the
command line, and settings.py where its options get their values.

The first four know the rules and touch neither a file nor the network; the
package's __init__ is its public interface.

Progress and warnings go to the 'gemini_imagegen' logger; nothing is printed.
What a run did is in what generate() returns or raises, never only in the log.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, closing
from pathlib import Path
from time import sleep
from typing import Unpack

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .client import CLIENT_ERRORS, create_client
from .errors import GenerationError, GenerationInterrupted, RequestError
from .output import SVG_SUFFIX, OutputFiles
from .parts import input_part, mask_edit_parts
from .records import record_of
from .request import ImageOptions, ImageRequest
from .result import GenerationResult, ResponseOutcome, SavedImage

__all__ = ["DEFAULT_OUTPUT_DIR", "check_name", "generate", "generate_image"]

log = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = "output"
# What can stop a run for reasons outside this program: the API, the network,
# and writing a file.
_EXPECTED_FAILURES: tuple[type[Exception], ...] = (*CLIENT_ERRORS, OSError)
# What ends a run early and leaves a result to report: those, and the user.
_STOPS: tuple[type[BaseException], ...] = (*_EXPECTED_FAILURES, KeyboardInterrupt)

# The Gemini Developer API (API key) only accepts ImageConfig.background,
# ImageConfig.task and Part.image_metadata (mask editing) on this API version;
# the default version answers HTTP 400 "Unknown name" (verified December
# 2026). Vertex AI accepted background and task without an override when
# transparent and SVG output were added; mask editing and upscaling have not
# been tried on Vertex AI.
_PREVIEW_API_VERSION = "v1alpha"
# A request the API refuses with one of these is sent again: 429 says the
# caller is sending too fast, 503 that the model is overloaded. Each wait is
# announced; two of them make three attempts. The codes are the ones the SDK's
# errors carry (checked against a local server, December 2026): the live API
# cannot be made to give either on demand.
_RETRIED_STATUSES = (429, 503)
_RETRY_WAITS_SECONDS = (2, 8)


def generate(
    request: ImageRequest,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    name: str | None = None,
    sidecar: bool = False,
    client: genai.Client | None = None,
    on_saved: Callable[[Path], None] | None = None,
) -> GenerationResult:
    """Send request and save the images it returns into output_dir.

    name is what the files are called, before their numbers and extensions:
    'sunset' gives sunset_1.jpg, sunset_2.jpg. Left out, they are named for
    the time the run started. No file is overwritten either way: a name that
    is taken, by files already there or by a run in progress, gains a suffix
    (sunset-2_1.jpg).

    With sidecar, a record of the request is written beside each image as a
    JSON file of the same name (sunset_1.json): the prompt, the options and
    the paths of the inputs (see records.py). It is how an image saved as the
    model returned it keeps a record of what made it. Each image in the
    result names its sidecar.

    on_saved is called with the path of each image file, previews included,
    as soon as it is written: a way to follow a long run.

    client is the genai client to send it with, for a caller that has one or
    sends many requests. Left out, one is created from the environment (see
    create_client) and closed afterwards.

    Returns:
        What the run came to: its responses say what each response held, the
        images saved with their previews and sidecars, or why it held none.
        Its files are every image file saved, empty if there was no image.

    Raises:
        RequestError: an input file is missing or unusable, name is not a
            plain file name, or output_dir cannot be written to; nothing
            was sent.
        CredentialsError: no credentials were found; nothing was sent, and
            output_dir was not created.
        GenerationError: the run failed; its result is what the run came to
            before that, any images saved among it, and __cause__ is the failure.
        GenerationInterrupted: the run was interrupted (it is a
            KeyboardInterrupt); its result is what the run came to before that.
    """
    check_name(name)
    contents = _build_contents(request)
    with ExitStack() as stack:
        if client is None:
            client = stack.enter_context(closing(create_client()))
        record = record_of(request) if sidecar else None
        files = stack.enter_context(
            _output_files(request, Path(output_dir), name, record, on_saved)
        )
        return _send(request, contents, client, files)


def generate_image(
    prompt: str = "",
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    name: str | None = None,
    sidecar: bool = False,
    client: genai.Client | None = None,
    on_saved: Callable[[Path], None] | None = None,
    **options: Unpack[ImageOptions],
) -> GenerationResult:
    """Generate images from a prompt: generate(ImageRequest(prompt, **options), output_dir).

    name, sidecar, client and on_saved are passed on to generate() too. options are the fields
    of ImageRequest, which documents them. Raises RequestError if one is not
    a field or is invalid for the model, and whatever generate() raises.
    """
    request = ImageRequest(prompt, **options)
    return generate(
        request, output_dir, name=name, sidecar=sidecar, client=client, on_saved=on_saved
    )


def check_name(name: object) -> None:
    """Raise RequestError unless name can start a file name inside the output directory."""
    if name is None:
        return
    if not isinstance(name, str):
        raise RequestError(f"The files' name must be a string, not {type(name).__name__}")
    # One part of a path, and not a name that means a directory.
    if not name or "\0" in name or Path(name).name != name or name == "..":
        raise RequestError(
            f"The files' name must be a plain file name, without a directory: '{name}'"
        )


def _output_files(
    request: ImageRequest,
    directory: Path,
    name: str | None,
    record: Mapping[str, object] | None,
    on_saved: Callable[[Path], None] | None,
) -> OutputFiles:
    """Where the run's images go, once the directory is known to take them.

    Raises RequestError if it does not, so that an image is not generated
    only to have nowhere to go.
    """
    try:
        return OutputFiles(
            directory,
            request.output_format,
            request.metadata(),
            name=name,
            record=record,
            on_saved=on_saved,
        )
    except OSError as e:
        raise RequestError(
            f"Cannot write to the output directory {directory}: {e.strerror or e}"
        ) from e


def _send(
    request: ImageRequest,
    contents: list[types.PartUnionDict],
    client: genai.Client,
    files: OutputFiles,
) -> GenerationResult:
    """Send contents request.number times, saving what each response holds into files.

    Each request is logged as it is sent, and so is what the model says; a
    response that yields no image is warned about, with the reason it gives.
    A request refused because the API is busy is sent again (see _response).
    """
    config = _build_config(request, vertexai=bool(client.vertexai))
    outcomes: list[ResponseOutcome] = []
    # What the model said in response i; None until that response is in hand.
    i = 0
    said: tuple[str, ...] | None = None
    try:
        for i in range(request.number):
            said = None
            which = f" {i + 1}/{request.number}" if request.number > 1 else ""
            log.info("Sending request%s...", which)
            response = _response(client, request.model_id, contents, config, which)
            said = _said(response)
            for text in said:
                log.info("Model response: %s", text)
            files.save_parts(response.parts)
            images = _not_yet_reported(files, outcomes)
            if request.svg and images and all(image.path.suffix != SVG_SUFFIX for image in images):
                log.warning("Response%s held no SVG, only a raster image.", which)
            reason = None if images else _no_image_reason(response, said)
            if reason is not None:
                log.warning("Response%s held no image: %s.", which, reason)
            outcomes.append(ResponseOutcome(images, said, reason))
    except _STOPS as e:
        # A response that was received and is not among the outcomes yet is
        # reported with whatever of it was saved. Both are read off what is
        # there, not kept count of, so a stop at any point reports it once.
        if said is not None and len(outcomes) == i:
            outcomes.append(ResponseOutcome(_not_yet_reported(files, outcomes), said))
        result = GenerationResult(tuple(outcomes))
        if isinstance(e, KeyboardInterrupt):
            raise GenerationInterrupted(result) from e
        # Some failures, a network timeout among them, carry no message.
        raise GenerationError(str(e) or type(e).__name__, result) from e
    return GenerationResult(tuple(outcomes))


def _not_yet_reported(
    files: OutputFiles, outcomes: Sequence[ResponseOutcome]
) -> tuple[SavedImage, ...]:
    """The images saved that no outcome has: those of the response in hand."""
    return files.images[sum(len(outcome.images) for outcome in outcomes) :]


def _response(
    client: genai.Client,
    model_id: str,
    contents: list[types.PartUnionDict],
    config: types.GenerateContentConfig,
    which: str,
) -> types.GenerateContentResponse:
    """The model's response to one request, which is sent again if the API is too busy for it.

    which names the request in the warning that announces each wait. Raises
    what the client does, the last refusal included.
    """
    waits = iter(_RETRY_WAITS_SECONDS)
    while True:
        try:
            return client.models.generate_content(model=model_id, contents=contents, config=config)
        except genai_errors.APIError as e:
            wait = next(waits, None)
            if wait is None or e.code not in _RETRIED_STATUSES:
                raise
            log.warning(
                "Request%s was refused (HTTP %d); sending it again in %d seconds.",
                which,
                e.code,
                wait,
            )
            sleep(wait)


def _said(response: types.GenerateContentResponse) -> tuple[str, ...]:
    """What the model said in words, its thoughts aside."""
    return tuple(part.text for part in response.parts or () if part.text and not part.thought)


def _no_image_reason(response: types.GenerateContentResponse, said: tuple[str, ...]) -> str:
    """Why a response gave no image to save, as far as the response says.

    A blocked prompt names its reason in prompt_feedback, and a model that
    stopped early in the candidate's finish_reason. A model that answers in
    words alone finishes normally (seen December 2026).
    """
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        return _with_message(
            f"the prompt was blocked ({feedback.block_reason.name})", feedback.block_reason_message
        )
    candidate = response.candidates[0] if response.candidates else None
    if candidate is not None and candidate.finish_reason not in (None, types.FinishReason.STOP):
        return _with_message(
            f"the model stopped ({candidate.finish_reason.name})", candidate.finish_message
        )
    if any(part.inline_data is not None and not part.thought for part in response.parts or ()):
        return "what the model returned could not be read as an image"
    if said:
        return "the model answered in words alone"
    return "the model gave no reason"


def _with_message(reason: str, message: str | None) -> str:
    return f"{reason}: {message.strip().rstrip('.')}" if message and message.strip() else reason


def _build_config(request: ImageRequest, *, vertexai: bool) -> types.GenerateContentConfig:
    """Translate a request into the SDK's generation config."""
    task = None
    if request.svg:
        task = types.ImageTask.SVG_LAYERING
    elif request.upscale:
        task = types.ImageTask.UPSCALE
    config = types.GenerateContentConfig(
        response_modalities=list(request.spec.response_modalities),
        image_config=types.ImageConfig(
            aspect_ratio=request.effective_aspect_ratio,
            image_size=request.image_size,
            background=types.Background.TRANSPARENT if request.transparent else None,
            task=task,
        ),
        temperature=request.temperature,
    )
    uses_preview_fields = (
        request.transparent or request.svg or request.upscale or request.mask is not None
    )
    if uses_preview_fields and not vertexai:
        config.http_options = types.HttpOptions(api_version=_PREVIEW_API_VERSION)
    if request.thinking_level is not None:
        config.thinking_config = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel[request.thinking_level.upper()]
        )
    if request.google_search:
        config.tools = [types.Tool(google_search=types.GoogleSearch())]
    return config


def _build_contents(request: ImageRequest) -> list[types.PartUnionDict]:
    """The prompt (none when upscaling) followed by the inputs, read from their files.

    Raises RequestError for an input file that is missing or cannot be used.
    """
    contents: list[types.PartUnionDict] = [] if request.upscale else [request.prompt]
    inputs = request.inputs
    if request.mask_edit is not None:
        contents.extend(mask_edit_parts(*request.mask_edit))
        inputs = inputs[1:]
    contents.extend(input_part(item) for item in inputs)
    return contents
