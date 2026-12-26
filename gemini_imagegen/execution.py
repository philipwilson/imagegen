"""Carries out jobs: reads their inputs, sends their requests and saves the images."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from ._signals import signals_held
from .answer import Answer
from .api import Api, ApiError, Reach, connected
from .errors import RequestError
from .jobs import Job, Observer, Report
from .naming import SVG_SUFFIX, timed_name
from .output import OutputFiles, WriteError, longest_expected_end
from .parts import InputPart, read_inputs
from .records import record_of
from .request import ImageRequest, Request, UpscaleRequest
from .reservation import reserve
from .result import GenerationResult, RequestOutcome, SavedImage, UnsavedImage

if TYPE_CHECKING:
    from google import genai

    from .client import ApiKey

__all__ = ["execute"]

log = logging.getLogger(__name__)


def execute(
    jobs: Sequence[Job],
    output_dir: Path | str,
    *,
    sidecar: bool = False,
    client: genai.Client | None = None,
    find_key: Callable[[], ApiKey | None] | None = None,
    observer: Observer | None = None,
) -> Report:
    """Send the requests of every job, one after the other, and save the images.

    Everything that can fail without sending is done first, in this order: each input
    file is read, the client is created if none is given, and a name for the files of
    each job is claimed in output_dir. client and find_key are passed to connected().

    A request that fails does not stop those after it, unless they would fail for the
    same reason: a file cannot be written, the key is not valid, or the model's quota is
    used up. An interrupt stops them all.

    Returns a report of every request, however the execution ended. Raises RequestError
    or CredentialsError if nothing could be sent, and whatever observer raises.
    """
    directory = _checked_directory(output_dir)
    # Accept only a bool. The string 'false' is truthy, and a sidecar stores the prompt.
    if not isinstance(sidecar, bool):
        raise RequestError(f"sidecar must be True or False, not {type(sidecar).__name__}")
    observer = observer or Observer()
    progress = _Progress(jobs)
    files: list[OutputFiles] = []
    try:
        parts = read_inputs(job.request for job in jobs)
        with ExitStack() as stack:
            api = stack.enter_context(connected(client, find_key))
            files = _output_files(stack, jobs, directory, sidecar=sidecar)
            for index, number in progress.requests_to_send():
                observer.sending(index, number)
                outcome = _send(api, index, number, parts[index], files[index], progress)
                observer.finished(index, number, outcome)
        return progress.report()
    except KeyboardInterrupt:
        return progress.report(interrupted=True)
    except Exception as e:
        # Such as a bug. Add the files already saved to the traceback.
        if written := [str(path) for job_files in files for path in job_files.written]:
            e.add_note(f"Saved before this error: {', '.join(written)}")
        raise


def _checked_directory(output_dir: object) -> Path:
    if not isinstance(output_dir, (str, Path)):
        raise RequestError(f"output_dir must be a path, not {type(output_dir).__name__}")
    if "\0" in str(output_dir):
        raise RequestError("The output directory's name cannot hold a null character")
    return Path(output_dir)


def _output_files(
    stack: ExitStack, jobs: Sequence[Job], directory: Path, *, sidecar: bool
) -> list[OutputFiles]:
    """Claim a name for the files of each job until stack unwinds, and return their writers.

    Raises RequestError if the directory cannot be written to, a name is too long, or a
    sidecar could not be written. Checking this before sending avoids paying for images
    that cannot be saved.
    """
    default_name = timed_name()
    wanted = [
        (default_name if job.name is None else job.name, longest_expected_end(job.expected_images))
        for job in jobs
    ]
    try:
        return [
            OutputFiles(
                reservation, job.request.output_format, record_of(job.request), sidecar=sidecar
            )
            for job, reservation in zip(jobs, reserve(stack, directory, wanted), strict=True)
        ]
    except OSError as e:
        raise RequestError(
            f"Cannot write to the output directory {directory}: {e.strerror or e}"
        ) from e
    except UnicodeEncodeError as e:
        # A file name that is not valid Unicode cannot be stored as JSON.
        raise RequestError(f"The request cannot be recorded in a sidecar: {e}") from e


class _Progress:
    """What has come of each job's requests, and which of the others are not to be sent."""

    def __init__(self, jobs: Sequence[Job]) -> None:
        self.jobs = jobs
        self._outcomes: list[list[RequestOutcome]] = [[] for _ in jobs]
        self._failure: Exception | None = None
        # The failure that keeps the requests to a model from being sent. None stands
        # for every model.
        self._stopped: dict[str | None, Exception] = {}

    def requests_to_send(self) -> Iterator[tuple[int, int]]:
        """Yield a job's index and the number of its request, as long as there is one to send."""
        for index, job in enumerate(self.jobs):
            for number in range(1, job.number + 1):
                if self._stopped_by(job) is not None:
                    break
                yield index, number

    def record(
        self, index: int, outcome: RequestOutcome, failures: Sequence[ApiError | WriteError]
    ) -> None:
        """Add the outcome of the next request of the job at index, and what failed, in order."""
        self._outcomes[index].append(outcome)
        for failure in failures:
            self._failure = self._failure or failure
            # The later files would go to the same directory as one that cannot be written.
            reach = failure.reach if isinstance(failure, ApiError) else Reach.ALL
            if reach is not Reach.REQUEST:
                model = self.jobs[index].request.model if reach is Reach.MODEL else None
                self._stopped.setdefault(model, failure)

    def report(self, *, interrupted: bool = False) -> Report:
        """Return the report, in which a request that was not sent has the reason why."""
        results = []
        for job, outcomes in zip(self.jobs, self._outcomes, strict=True):
            stopped_by = self._stopped_by(job)
            reason = "the run was interrupted"
            if stopped_by is not None:
                reason = f"an earlier request failed: {stopped_by}"
            rest = [RequestOutcome(error=f"Not sent, because {reason}")]
            results.append(GenerationResult((*outcomes, *rest * (job.number - len(outcomes)))))
        return Report(tuple(results), self._failure, interrupted)

    def _stopped_by(self, job: Job) -> Exception | None:
        # A failure that stops every request is the last one that is sent, so one that
        # concerns the model came before it.
        return self._stopped.get(job.request.model) or self._stopped.get(None)


def _send(
    api: Api,
    index: int,
    number: int,
    parts: Sequence[InputPart],
    files: OutputFiles,
    progress: _Progress,
) -> RequestOutcome:
    """Send a request of the job at index, save its images, and record the outcome.

    If the request fails or is interrupted after a part of its answer, the images in that
    part are saved too. Logs a warning for an answer without the images that were asked for.
    """
    job = progress.jobs[index]
    request, place = job.request, job.place(number)
    calls_before = api.calls
    answer = Answer()
    refusal: ApiError | None = None
    interrupt: KeyboardInterrupt | None = None
    try:
        for response in api.ask(request, parts, place):
            answer = answer.followed_by(response)
    except ApiError as e:
        refusal = e
    except KeyboardInterrupt as e:
        interrupt = e
    upscaled: list[Path] = []
    if isinstance(request, UpscaleRequest):
        upscaled = [item.path for item in request.inputs]
    # Held, so that an interrupt never leaves a file that the report does not have.
    with signals_held():
        images, unsaved = files.save(answer.images, upscaled)
        failures = [failure for failure in (refusal, files.failure) if failure is not None]
        errors = [*(["Interrupted"] if interrupt else []), *map(str, failures)]
        outcome = RequestOutcome(
            api.calls - calls_before,
            images,
            unsaved,
            answer.text,
            # Images that could not be written were usable.
            None if images or errors else answer.no_image,
            "; ".join(errors) or None,
        )
        progress.record(index, outcome, failures)
    if interrupt is not None:
        raise interrupt
    _warn_about(request, place, outcome)
    return outcome


def _warn_about(request: Request, place: str, outcome: RequestOutcome) -> None:
    """Log what is missing from a response."""
    images = outcome.images
    if outcome.no_image is not None:
        log.warning("Response%s held no image: %s.", place, outcome.no_image.reason)
    wanted_svg = isinstance(request, ImageRequest) and request.svg
    if wanted_svg and images and all(image.path.suffix != SVG_SUFFIX for image in images):
        log.warning("Response%s held no SVG, only a raster image.", place)
    returned: list[SavedImage | UnsavedImage] = [*images, *outcome.unsaved]
    if isinstance(request, UpscaleRequest) and not all(image.source for image in returned):
        log.warning(
            "Response%s held %d images for %d inputs%s; which is of which is not known.",
            place,
            len(returned),
            len(request.inputs),
            ", in more than one candidate" if len(returned) == len(request.inputs) else "",
        )
