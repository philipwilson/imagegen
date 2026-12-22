"""Running requests: what is made ready before the first is sent, and the sending.

prepared() owns the lifetime of a command's requests: the inputs it reads,
the client it makes, the names it claims, and giving them up again.
"""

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

from .client import CLIENT_ERRORS, closed_afterwards, create_client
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
from .reservation import reserved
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

# What the SDK raises, taking apart an answer that is JSON of the wrong shape:
# a number where a list belongs, say.
_WRONG_SHAPE: tuple[type[Exception], ...] = (TypeError, AttributeError, KeyError, IndexError)
# The SDK's functions that take an answer apart all begin with this
# (google-genai 3.9, December 2026).
_SDK_RESPONSE_READER = "_GenerateContentResponse_from_"


@dataclass(frozen=True)
class PreparedRun:
    """A request that is ready to send: its inputs read and its files' name claimed.

    send() sends it and returns or raises what generate() does. It is good
    once, within the block of the prepared() that made it, and raises
    RuntimeError after either: a run is sent once, and after the block its
    name may be another run's.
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
    are generate()'s, but that what on_saved raises is not caught here: it
    ends the run as any bug would. generate() passes one that only warns.

    What can be known to fail is known before the block starts, and so
    before anything is sent. In order: every input file is read, once
    however many requests name it and whatever they use it as, so that all
    of them send the same bytes; the client is made, if none is given; and
    each request's name is claimed in output_dir, with room for the names of
    as many images as it asks for (see OutputFiles). After the block the
    claims are given up and a client made here is closed.

    Raises RequestError and CredentialsError as generate() does.
    """
    if not isinstance(output_dir, (str, Path)):
        raise RequestError(f"output_dir must be a path, not {type(output_dir).__name__}")
    # Asked for as True or False and nothing like them: 'false' is not False,
    # and a sidecar holds the prompt.
    if not isinstance(sidecar, bool):
        raise RequestError(f"sidecar must be True or False, not {type(sidecar).__name__}")
    if on_saved is not None and not callable(on_saved):
        raise RequestError(f"on_saved must be a function, not {type(on_saved).__name__}")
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
        for (request, name), content in zip(requests, contents, strict=True):
            files = _output_files(stack, request, directory, name, sidecar, on_saved)
            runs.append(PreparedRun(request, partial(send, request, content, files)))
        try:
            yield tuple(runs)
        finally:
            ended = True


def _output_files(
    stack: ExitStack,
    request: ImageRequest,
    directory: Path,
    name: str | None,
    sidecar: bool,
    on_saved: Callable[[Path], None] | None,
) -> OutputFiles:
    """Where the run's images go, under a name that is reserved until stack is unwound.

    The name is the one given, or one for the time. Raises RequestError if
    the directory does not take it, so that an image is not generated only
    to have nowhere to go.
    """
    # An upscale is one request that returns an image for each input.
    expected = len(request.inputs) if request.upscale else request.number
    try:
        reservation = stack.enter_context(
            reserved(
                directory, timed_name() if name is None else name, longest_expected_suffix(expected)
            )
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
    request_count = 0

    def ask() -> types.GenerateContentResponse:
        nonlocal request_count
        request_count += 1
        return client.models.generate_content(
            model=request.model_id, contents=contents, config=config
        )

    # Every response received, in order: what it came to or, for the one
    # being gone through, how far that has got. The one record of the run.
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
                each_is_of_its_input=_each_is_of_its_input(request, answer, len(groups)),
            )
            # In place of its progress, in one assignment: a stop finds the
            # response in the history once, whichever side of this it lands.
            # Reported before it is warned about, too, and the answer's
            # images are let go.
            history[-1] = outcome = _outcome(request, received, finished=True)
            matched = _each_is_of_its_input(request, answer, len(groups))
            del answer, groups, received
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
    except _STOPS as e:
        if isinstance(e, KeyboardInterrupt):
            raise GenerationInterrupted(result()) from e
        failure = OutputError if isinstance(e, WriteError) else GenerationError
        # Some failures, a network timeout among them, carry no message.
        raise failure(str(e) or type(e).__name__, result()) from e
    except Exception as e:
        # A bug, here or in the SDK, raised as it is. What the run had saved
        # is on disk all the same, and the traceback would not say so.
        # Read from the history as it stands: making an outcome of a response
        # in progress may be the very thing that failed.
        on_disk = [str(path) for entry in history for path in _files_saved_in(entry)]
        if on_disk:
            e.add_note(f"Saved before this error: {', '.join(on_disk)}")
        raise
    return result()


@dataclass(frozen=True)
class _InProgress:
    """A received response and its current save progress."""

    answer: ModelResponse
    images: ResponseImages


def _files_saved_in(entry: "ResponseOutcome | _InProgress") -> list[Path]:
    """Every file written for the images of a response, finished or not."""
    saved = entry.images if isinstance(entry, ResponseOutcome) else entry.images.saved
    return [path for image in saved for path in image.files]


def _finalise_outcome(
    request: ImageRequest, entry: "ResponseOutcome | _InProgress"
) -> ResponseOutcome:
    """entry as an outcome: itself, or what a response had come to when the run stopped in it."""
    if isinstance(entry, ResponseOutcome):
        return entry
    return _outcome(request, entry, finished=False)


def _each_is_of_its_input(
    request: ImageRequest, answer: ModelResponse, returned: int | None
) -> bool:
    """Whether each of the returned images is known to be of the input in its place.

    An upscale returns an image for each input, in their order (seen
    December 2026). With as many images as inputs, each is taken to be of
    the input in its place; with more or fewer, none is. Nor is any when
    they come from more than one candidate: each would be a whole answer of
    its own, and the images of two do not make up one.
    """
    in_one_answer = len({image.candidate for image in answer.images}) == 1
    return request.upscale and returned == len(request.inputs) and in_one_answer


def _outcome(request: ImageRequest, received: _InProgress, *, finished: bool) -> ResponseOutcome:
    """What a response came to, given what has become of its images.

    finished says that all of it was gone through, and not that the run was
    stopped part of the way. Why it held no image is known if it was, or if
    it returned none with anything in it; if it returned one that was not
    saved yet, that is the stop's doing and not the response's.
    """
    answer, images = received.answer, received.images
    saved, unsaved = tuple(images.saved), images.all_unsaved()
    # Not while the images are yet to be put in order: how many parts there
    # are says nothing of which is of which, an SVG's preview being a part too.
    if _each_is_of_its_input(request, answer, images.returned):
        sources = [item.path for item in request.inputs if isinstance(item, ImageFile)]
        saved = tuple(replace(image, source=sources[image.position - 1]) for image in saved)
        unsaved = tuple(replace(image, source=sources[image.position - 1]) for image in unsaved)
    explained = finished or not any(image.data for image in answer.images)
    kind, reason = answer.no_image if explained and not saved else (None, None)
    return ResponseOutcome(saved, answer.text, reason, kind, unsaved)


def _response(
    ask: Callable[[], types.GenerateContentResponse], label: str
) -> types.GenerateContentResponse:
    """The model's response to one request, which is sent again if the API is too busy for it.

    ask sends it. label names the request in the warning that announces
    each wait. Raises what the client does, the last refusal included.
    """
    waits = iter(_RETRY_WAITS_SECONDS)
    while True:
        try:
            return ask()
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
        except _WRONG_SHAPE as e:
            # Raised anywhere else, by the SDK or by this package, it is a bug.
            if not _raised_reading_the_answer(e):
                raise
            raise UnreadableResponseError(
                f"The API's answer could not be read: it is not shaped as a response is "
                f"({type(e).__name__}: {e})"
            ) from e


def _raised_reading_the_answer(error: Exception) -> bool:
    """Whether error came out of the SDK's taking apart of an answer it had received."""
    traceback = error.__traceback__
    while traceback is not None:
        if traceback.tb_frame.f_code.co_name.startswith(_SDK_RESPONSE_READER):
            return True
        traceback = traceback.tb_next
    return False
