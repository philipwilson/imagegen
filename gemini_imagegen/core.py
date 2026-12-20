"""Image generation with Gemini image models (generate_content).

generate() sends an ImageRequest; generate_image() builds the request from
keyword arguments first. The rest lives in models.py (the MODEL_SPECS table),
request.py (ImageRequest and its checks), inputs.py (the inputs, classified
by name), formats.py (the output formats and their encoders), parts.py
(reading the input files), translation.py (what the SDK is given for a
request, and what its response says), client.py (authentication), output.py
(saving the images), records.py (the record of a request kept with its images), result.py
(what a run returns) and errors.py (what all of them raise). cli.py is the
command line, and settings.py where its options get their values.

The first four know the rules and touch neither a file nor the network; the
package's __init__ is its public interface.

Progress and warnings go to the 'gemini_imagegen' logger; nothing is printed.
What a run did is in what generate() returns or raises, never only in the log.
"""

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from functools import cache, partial
from pathlib import Path
from time import sleep
from typing import Unpack

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from .client import CLIENT_ERRORS, closed_afterwards, create_client
from .errors import (
    GenerationError,
    GenerationInterrupted,
    RequestError,
    UnreadableResponseError,
)
from .output import SVG_SUFFIX, OutputFiles
from .parts import input_part, mask_edit_parts, reading_once
from .records import record_of
from .request import ImageOptions, ImageRequest
from .result import GenerationResult, ResponseOutcome
from .translation import build_config, build_contents, no_image_reason, response_text

__all__ = ["DEFAULT_OUTPUT_DIR", "check_name", "generate", "generate_image", "prepared"]

log = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = "output"
# What can stop a run for reasons outside this program: the API, the network,
# and writing a file.
_EXPECTED_FAILURES: tuple[type[Exception], ...] = (
    *CLIENT_ERRORS,
    UnreadableResponseError,
    OSError,
)
# What ends a run early and leaves a result to report: those, and the user.
_STOPS: tuple[type[BaseException], ...] = (*_EXPECTED_FAILURES, KeyboardInterrupt)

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
    once it and its sidecar are written: a way to follow a long run.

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
    with prepared(
        [(request, name)], output_dir, sidecar=sidecar, client=client, on_saved=on_saved
    ) as (send,):
        return send()


@contextmanager
def prepared(
    requests: Sequence[tuple[ImageRequest, str | None]],
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    sidecar: bool = False,
    client: genai.Client | None = None,
    on_saved: Callable[[Path], None] | None = None,
) -> Iterator[tuple[Callable[[], GenerationResult], ...]]:
    """Several requests made ready, each with its files' name: a function to send each.

    Each function sends its request as generate() does, and returns or
    raises what generate() does once something is sent. The other arguments
    are generate()'s.

    What can be known to fail is known before the block starts, and so
    before anything is sent. In order: every input file is read, once
    however many requests name it and whatever they use it as, so that all
    of them send the same bytes; the client is made, if none is given; and
    each request's name is claimed in output_dir, with room for the names of
    as many images as it asks for (see OutputFiles). After the block the
    claims are given up and a client made here is closed.

    Raises RequestError and CredentialsError as generate() does.
    """
    directory = Path(output_dir)
    if "\0" in str(directory):
        raise RequestError("The output directory's name cannot hold a null character")
    for _, name in requests:
        check_name(name)
    # A file is read once whatever is made of it, and each thing made of it is made once.
    read = reading_once()
    read_input = cache(partial(input_part, read=read))
    read_mask_edit = cache(partial(mask_edit_parts, read=read))
    contents = [build_contents(request, read_input, read_mask_edit) for request, _ in requests]
    with ExitStack() as stack:
        if client is None:
            client = stack.enter_context(closed_afterwards(create_client()))
        sends = []
        for (request, name), content in zip(requests, contents, strict=True):
            files = stack.enter_context(_output_files(request, directory, name, sidecar, on_saved))
            sends.append(partial(_send, request, content, client, files))
        yield tuple(sends)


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

    name, sidecar, client and on_saved are passed on to generate() too.
    options are the keywords of ImageRequest, which documents them. Raises
    RequestError if one is invalid for the model, and whatever generate()
    raises.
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
    sidecar: bool,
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
            # An upscale is one request that returns an image for each input.
            expected=len(request.inputs) if request.upscale else request.number,
            record=record_of(request) if sidecar else None,
            on_saved=on_saved,
        )
    except OSError as e:
        raise RequestError(
            f"Cannot write to the output directory {directory}: {e.strerror or e}"
        ) from e
    except UnicodeEncodeError as e:
        # A path the disk holds as bytes that are not text, which JSON cannot hold.
        raise RequestError(f"The request cannot be recorded in a sidecar: {e}") from e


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
    config = build_config(request, vertexai=bool(client.vertexai))
    outcomes: list[ResponseOutcome] = []
    # Response i: how many images were saved before it, and what the model
    # said in it, which is None until the response is in hand.
    i = saved_before = 0
    said: tuple[str, ...] | None = None
    try:
        for i in range(request.number):
            saved_before, said = files.count, None
            label = f" {i + 1}/{request.number}" if request.number > 1 else ""
            log.info("Sending request%s...", label)
            response = _response(client, request.model_id, contents, config, label)
            said = response_text(response)
            for text in said:
                log.info("Model response: %s", text)
            files.save_parts(response.parts)
            images = files.saved_since(saved_before)
            reason = None if images else no_image_reason(response, said)
            # Reported before it is warned about: a stop during the warning keeps it whole.
            outcomes.append(ResponseOutcome(images, said, reason))
            if request.svg and images and all(image.path.suffix != SVG_SUFFIX for image in images):
                log.warning("Response%s held no SVG, only a raster image.", label)
            if reason is not None:
                log.warning("Response%s held no image: %s.", label, reason)
    except _STOPS as e:
        # A response that was received and is not among the outcomes yet is
        # reported with whatever of it was saved.
        if said is not None and len(outcomes) == i:
            outcomes.append(ResponseOutcome(files.saved_since(saved_before), said))
        result = GenerationResult(tuple(outcomes))
        if isinstance(e, KeyboardInterrupt):
            raise GenerationInterrupted(result) from e
        # Some failures, a network timeout among them, carry no message.
        raise GenerationError(str(e) or type(e).__name__, result) from e
    return GenerationResult(tuple(outcomes))


def _response(
    client: genai.Client,
    model_id: str,
    contents: list[types.PartUnionDict],
    config: types.GenerateContentConfig,
    label: str,
) -> types.GenerateContentResponse:
    """The model's response to one request, which is sent again if the API is too busy for it.

    label names the request in the warning that announces each wait. Raises
    what the client does, the last refusal included.
    """
    waits = iter(_RETRY_WAITS_SECONDS)
    while True:
        try:
            return client.models.generate_content(model=model_id, contents=contents, config=config)
        except json.JSONDecodeError as e:
            # The SDK lets this through when an answer of 200 is not JSON, as a
            # proxy's error page is (seen against a local transport, December
            # 2026). Caught here and nowhere wider: elsewhere it would be a bug.
            raise UnreadableResponseError(f"The API's answer was not JSON: {e}") from e
        except ValidationError as e:
            # So does this, when the JSON is not what a response holds: an
            # image that is not base64, say (seen the same way, December 2026).
            # Only the response's own failure; of anything else it is a bug.
            if e.title != types.GenerateContentResponse.__name__:
                raise
            first = e.errors()[0]
            where = ".".join(str(step) for step in first["loc"])
            raise UnreadableResponseError(
                f"The API's answer could not be read: {first['msg']} (at {where})"
            ) from e
        except genai_errors.APIError as e:
            wait = next(waits, None)
            if wait is None or e.code not in _RETRIED_STATUSES:
                raise
            log.warning(
                "Request%s was refused (HTTP %d); sending it again in %d seconds.",
                label,
                e.code,
                wait,
            )
            sleep(wait)
