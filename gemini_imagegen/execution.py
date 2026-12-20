"""Running requests: what is made ready before the first is sent, and the sending.

prepared() owns the lifetime of a command's requests: the inputs it reads,
the client it makes, the names it claims, and giving them up again.
"""

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from time import sleep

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
from .naming import DEFAULT_OUTPUT_DIR, check_name
from .output import SVG_SUFFIX, OutputFiles
from .parts import input_part, mask_edit_parts, reading_once
from .records import record_of
from .request import ImageRequest
from .result import GenerationResult, ResponseOutcome
from .translation import ModelResponse, build_config, build_contents, read_response

__all__ = ["PreparedRun", "prepared"]

log = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class PreparedRun:
    """A request that is ready to send: its inputs read and its files' name claimed.

    send() sends it and returns or raises what generate() does. It is good
    for the block of the prepared() that made it, and raises RuntimeError
    after it: by then the name may be another run's.
    """

    request: ImageRequest
    send: Callable[[], GenerationResult]


@contextmanager
def prepared(
    requests: Sequence[tuple[ImageRequest, str | None]],
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    sidecar: bool = False,
    client: genai.Client | None = None,
    on_saved: Callable[[Path], None] | None = None,
) -> Iterator[tuple[PreparedRun, ...]]:
    """Several requests made ready to send, each with its files' name.

    The send() of each sends its request as generate() does, and returns or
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
        ended = False

        def send(
            request: ImageRequest, content: list[types.PartUnionDict], files: OutputFiles
        ) -> GenerationResult:
            if ended:
                raise RuntimeError("This run's prepared() block has ended; nothing was sent")
            return _send(request, content, client, files)

        runs = []
        for (request, name), content in zip(requests, contents, strict=True):
            files = stack.enter_context(_output_files(request, directory, name, sidecar, on_saved))
            runs.append(PreparedRun(request, partial(send, request, content, files)))
        try:
            yield tuple(runs)
        finally:
            ended = True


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
    # Response i: how many images were saved before it, and what it held,
    # which is None until the response is in hand.
    i = saved_before = 0
    answer: ModelResponse | None = None
    try:
        for i in range(request.number):
            saved_before, answer = files.count, None
            label = f" {i + 1}/{request.number}" if request.number > 1 else ""
            log.info("Sending request%s...", label)
            answer = read_response(_response(client, request.model_id, contents, config, label))
            for text in answer.text:
                log.info("Model response: %s", text)
            files.save_images(answer.images)
            images = files.saved_since(saved_before)
            kind, reason = (None, None) if images else answer.no_image
            # Reported before it is warned about: a stop during the warning keeps it whole.
            outcomes.append(ResponseOutcome(images, answer.text, reason, kind))
            if request.svg and images and all(image.path.suffix != SVG_SUFFIX for image in images):
                log.warning("Response%s held no SVG, only a raster image.", label)
            if reason is not None:
                log.warning("Response%s held no image: %s.", label, reason)
    except _STOPS as e:
        # A response that was received and is not among the outcomes yet is
        # reported with whatever of it was saved.
        if answer is not None and len(outcomes) == i:
            # Why it held no image is known if it returned none with anything
            # in it. If it returned one that was not saved yet, that is the
            # stop's doing, not the response's.
            has_data = any(image.data for image in answer.images)
            kind, reason = (None, None) if has_data else answer.no_image
            outcomes.append(
                ResponseOutcome(files.saved_since(saved_before), answer.text, reason, kind)
            )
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
