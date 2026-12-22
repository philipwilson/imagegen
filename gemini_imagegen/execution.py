"""Prepares requests, sends them, and cleans up afterwards."""

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
from time import sleep

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from ._signals import signals_held
from .client import CLIENT_ERRORS, ApiKey, choose_client, closed_afterwards, message_of
from .errors import (
    GenerationError,
    GenerationInterrupted,
    OutputError,
    RequestError,
    UnreadableResponseError,
)
from .inputs import ImageFile
from .naming import DEFAULT_OUTPUT_DIR, check_name, timed_name
from .output import (
    SVG_SUFFIX,
    OutputFiles,
    ResponseImages,
    WriteError,
    group_images,
    longest_expected_suffix,
)
from .parts import input_part, mask_edit_parts, reading_once
from .records import record_of
from .request import ImageRequest
from .reservation import reserve
from .result import GenerationResult, ResponseOutcome
from .translation import ModelResponse, build_config, build_contents, read_response

__all__ = ["PreparedRun", "prepared"]

log = logging.getLogger(__name__)

# Failures with causes outside this program: the API, the network and the disk.
_EXPECTED_FAILURES: tuple[type[Exception], ...] = (
    *CLIENT_ERRORS,
    UnreadableResponseError,
    OSError,
)

# Statuses to retry: 429 (sending too fast) and 503 (model overloaded). The codes
# were checked against a local server (December 2026), because the live API cannot
# be made to return them on demand. Two waits make three attempts.
_RETRIED_STATUSES = (429, 503)
_RETRY_WAITS_SECONDS = (2, 8)

# Raised by the SDK for JSON of the wrong shape, such as a number in place of a list.
_WRONG_SHAPE: tuple[type[Exception], ...] = (TypeError, AttributeError, KeyError, IndexError)
# The prefix of the SDK functions that parse an answer (google-genai 3.9, December
# 2026).
_SDK_RESPONSE_READER = "_GenerateContentResponse_from_"


@dataclass(frozen=True)
class PreparedRun:
    """A request whose inputs are read and whose output name is claimed.

    send() sends it, and returns or raises as generate() does. It can be called
    once, inside the prepared() block. Otherwise it raises RuntimeError.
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
    find_key: Callable[[], ApiKey | None] | None = None,
    on_saved: Callable[[Path], None] | None = None,
) -> Iterator[tuple[PreparedRun, ...]]:
    """Prepare requests for sending. Each is paired with the name for its files.

    Everything that can fail without sending is done before the block starts, in
    this order: each input file is read, the client is created if none is given,
    and each name is claimed in output_dir. Requests that share a file send the
    same bytes, because it is read only once. Leaving the block releases the
    names and closes a client created here. find_key is passed to choose_client().

    The other arguments are those of generate(), except that an exception raised
    by on_saved ends the run. Raises RequestError and CredentialsError as
    generate() does.
    """
    if not isinstance(output_dir, (str, Path)):
        raise RequestError(f"output_dir must be a path, not {type(output_dir).__name__}")
    # Accept only a bool. The string 'false' is truthy, and a sidecar stores the prompt.
    if not isinstance(sidecar, bool):
        raise RequestError(f"sidecar must be True or False, not {type(sidecar).__name__}")
    if on_saved is not None and not callable(on_saved):
        raise RequestError(f"on_saved must be a function, not {type(on_saved).__name__}")
    directory = Path(output_dir)
    if "\0" in str(directory):
        raise RequestError("The output directory's name cannot hold a null character")
    for _, name in requests:
        check_name(name)
    # Cache the files' contents, and the parts built from them.
    read = reading_once()
    read_input = cache(partial(input_part, read=read))
    read_mask_edit = cache(partial(mask_edit_parts, read=read))
    contents = [build_contents(request, read_input, read_mask_edit) for request, _ in requests]
    with ExitStack() as stack:
        if client is None:
            client = stack.enter_context(closed_afterwards(choose_client(find_key)))
        names = stack.enter_context(ExitStack())
        ended = False
        sent: set[OutputFiles] = set()

        def send(
            request: ImageRequest, content: list[types.PartUnionDict], files: OutputFiles
        ) -> GenerationResult:
            if ended:
                raise RuntimeError("This run's prepared() block has ended; nothing was sent")
            if files in sent:
                raise RuntimeError("This run was sent already; nothing was sent again")
            sent.add(files)
            return _send(request, content, client, files)

        runs = []
        try:
            for (request, name), content in zip(requests, contents, strict=True):
                files = _output_files(names, request, directory, name, sidecar, on_saved)
                runs.append(PreparedRun(request, partial(send, request, content, files)))
            yield tuple(runs)
        finally:
            ended = True
            # An interrupt before this is held still leaves the names to stack.
            with signals_held():
                names.close()


def _output_files(
    names: ExitStack,
    request: ImageRequest,
    directory: Path,
    name: str | None,
    sidecar: bool,
    on_saved: Callable[[Path], None] | None,
) -> OutputFiles:
    """Claim a name for the run's files until names unwinds, and return their writer.

    Raises RequestError if the directory cannot be written to, the name is too long,
    or the sidecar could not be written. Checking this before sending avoids paying
    for images that cannot be saved.
    """
    # An upscale is one request that returns an image for each input.
    expected = len(request.inputs) if request.upscale else request.number
    try:
        reservation = reserve(
            names,
            directory,
            timed_name() if name is None else name,
            longest_expected_suffix(expected),
        )
        return OutputFiles(
            reservation,
            request.output_format,
            request.metadata(),
            record=record_of(request) if sidecar else None,
            on_saved=on_saved,
        )
    except OSError as e:
        raise RequestError(
            f"Cannot write to the output directory {directory}: {e.strerror or e}"
        ) from e
    except UnicodeEncodeError as e:
        # A file name that is not valid Unicode cannot be stored as JSON.
        raise RequestError(f"The request cannot be recorded in a sidecar: {e}") from e


def _send(
    request: ImageRequest,
    contents: list[types.PartUnionDict],
    client: genai.Client,
    files: OutputFiles,
) -> GenerationResult:
    """Send the request request.number times, saving the images of each response.

    Logs each request, the model's text, and a warning for a response without an
    image.
    """
    config = build_config(request, vertexai=bool(client.vertexai))
    request_count = 0

    def ask() -> types.GenerateContentResponse:
        nonlocal request_count
        request_count += 1
        return client.models.generate_content(
            model=request.model_id, contents=contents, config=config
        )

    # One entry for each response received. The last may still be in progress.
    history: list[ResponseOutcome | _InProgress] = []

    def result() -> GenerationResult:
        return GenerationResult(
            tuple(_finalise_outcome(request, entry) for entry in history), request_count
        )

    try:
        for i in range(request.number):
            label = f" {i + 1}/{request.number}" if request.number > 1 else ""
            log.info("Sending request%s...", label)
            answer = read_response(_response(ask, label))
            history.append(received := _InProgress(answer, ResponseImages(len(answer.images))))
            groups = group_images(answer.images)
            received.images.returned = len(groups)
            for text in answer.text:
                log.info("Model response: %s", text)
            files.save_groups(
                groups,
                received.images,
                images_match_inputs=_images_match_inputs(request, answer, len(groups)),
            )
            # A single assignment, so that an interrupt at any point finds the
            # response in the history exactly once.
            history[-1] = outcome = _outcome(request, received, finished=True)
            matched = _images_match_inputs(request, answer, len(groups))
            del answer, groups, received  # frees the image data
            saved = outcome.images
            if request.svg and saved and all(image.path.suffix != SVG_SUFFIX for image in saved):
                log.warning("Response%s held no SVG, only a raster image.", label)
            returned = len(saved) + len(outcome.unsaved)
            if request.upscale and not matched:
                log.warning(
                    "Response%s held %d images for %d inputs%s; which is of which is not known.",
                    label,
                    returned,
                    len(request.inputs),
                    ", in more than one candidate" if returned == len(request.inputs) else "",
                )
            if outcome.no_image_reason is not None:
                log.warning("Response%s held no image: %s.", label, outcome.no_image_reason)
        # Here, so that an interrupt from now on is raised with the result too.
        return result()
    except KeyboardInterrupt as e:
        raise GenerationInterrupted(result()) from e
    except _EXPECTED_FAILURES as e:
        try:
            failure = OutputError if isinstance(e, WriteError) else GenerationError
            raise failure(message_of(e), result()) from e
        except KeyboardInterrupt as interrupt:
            raise GenerationInterrupted(result()) from interrupt
    except Exception as e:
        # A bug, here or in the SDK. Add the files already saved to the traceback.
        # Read them from the history directly, because _outcome() may have failed.
        on_disk = [str(path) for entry in history for path in _files_saved_in(entry)]
        if on_disk:
            e.add_note(f"Saved before this error: {', '.join(on_disk)}")
        raise


@dataclass(frozen=True)
class _InProgress:
    """A response whose images are still being saved."""

    answer: ModelResponse
    images: ResponseImages


def _files_saved_in(entry: "ResponseOutcome | _InProgress") -> list[Path]:
    """Return every image file saved from a response, including previews."""
    saved = entry.images if isinstance(entry, ResponseOutcome) else entry.images.saved
    return [path for image in saved for path in image.files]


def _finalise_outcome(
    request: ImageRequest, entry: "ResponseOutcome | _InProgress"
) -> ResponseOutcome:
    """Return entry as an outcome, whether or not all its images were saved."""
    if isinstance(entry, ResponseOutcome):
        return entry
    return _outcome(request, entry, finished=False)


def _images_match_inputs(
    request: ImageRequest, answer: ModelResponse, returned: int | None
) -> bool:
    """Return whether the images of an upscale can be matched to its inputs by position.

    The API returns one image for each input, in order (seen December 2026).
    Images cannot be matched if there are more or fewer of them than inputs, or if
    they come from more than one candidate.
    """
    if not request.upscale or returned != len(request.inputs):
        return False
    return len({image.candidate for image in answer.images}) == 1


def _outcome(request: ImageRequest, received: _InProgress, *, finished: bool) -> ResponseOutcome:
    """Build the outcome of a response from its images' progress.

    finished is False if the run stopped before all images were saved. The
    outcome then has no reason for a missing image, unless the response held no
    image data at all.
    """
    answer, images = received.answer, received.images
    saved, unsaved = tuple(images.saved), images.all_unsaved()
    # images.returned is None until the parts are grouped. The number of parts is no
    # substitute, because an SVG and its preview are two parts of one image.
    if _images_match_inputs(request, answer, images.returned):
        sources = [item.path for item in request.inputs if isinstance(item, ImageFile)]
        saved = tuple(replace(image, source=sources[image.position - 1]) for image in saved)
        unsaved = tuple(replace(image, source=sources[image.position - 1]) for image in unsaved)
    explained = finished or not any(image.data for image in answer.images)
    kind, reason = answer.no_image if explained and not saved else (None, None)
    return ResponseOutcome(saved, answer.text, reason, kind, unsaved)


def _response(
    ask: Callable[[], types.GenerateContentResponse], label: str
) -> types.GenerateContentResponse:
    """Return the API's response to one request, retrying while the API is too busy.

    label identifies the request in the warning before each retry. Raises
    UnreadableResponseError, or any client error, including the last refusal.
    """
    waits = iter(_RETRY_WAITS_SECONDS)
    while True:
        try:
            return ask()
        except json.JSONDecodeError as e:
            # The SDK does not wrap this error when an HTTP 200 answer is not JSON,
            # such as a proxy's error page (seen against a local transport, December
            # 2026).
            raise UnreadableResponseError(f"The API's answer was not JSON: {e}") from e
        except ValidationError as e:
            # The SDK does not wrap this error either, when the JSON does not fit the
            # response model, such as image data that is not base64 (seen the same way,
            # December 2026). A ValidationError of any other model is a bug.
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
        except _WRONG_SHAPE as e:
            # A bug can raise these too, so check where the error came from.
            if not _raised_reading_the_answer(e):
                raise
            raise UnreadableResponseError(
                f"The API's answer could not be read: it is not shaped as a response is "
                f"({type(e).__name__}: {e})"
            ) from e


def _raised_reading_the_answer(error: Exception) -> bool:
    """Return whether error was raised while the SDK was parsing an answer."""
    traceback = error.__traceback__
    while traceback is not None:
        if traceback.tb_frame.f_code.co_name.startswith(_SDK_RESPONSE_READER):
            return True
        traceback = traceback.tb_next
    return False
