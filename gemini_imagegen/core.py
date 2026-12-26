"""The Python API: generate() and generate_image().

Modules that hold rules and do no I/O:
    models.py       the MODEL_SPECS table
    request.py      ImageRequest and UpscaleRequest, and their validation
    jobs.py         what execution.py is asked to do, and what it reports
    inputs.py       input types, classified by name
    formats.py      output formats and their encoders
    naming.py       names of output files
    records.py      the record of a request: its layout, and how it is checked
    old_records.py  the text that earlier versions stored in a PNG
    answer.py       reading the API's answers
    result.py       result types
    errors.py       exceptions
    _images.py      shared Pillow helpers

Modules that do the work:
    execution.py    carrying out jobs, from reading the inputs to the report
    parts.py        reading input files
    api.py          sending requests through the SDK
    client.py       authentication
    reservation.py  claiming names in the output directory
    output.py       saving images
    record_files.py sidecars, and records in PNGs
    _signals.py     interrupts, and the steps that they must not separate

The command line:
    cli.py          entry point and exit status
    options.py      the table of options, from which the next three work
    arguments.py    the parser and its help text
    settings.py     option precedence, config file, --like and --sweep
    reporting.py    printed output and the JSON document
    info.py         the gemini-imageinfo command

The library prints nothing. Progress and warnings go to the 'gemini_imagegen' logger,
and everything that a run did is also in what generate() returns or raises.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Unpack

from google import genai

from .errors import GenerationError, GenerationInterrupted, RequestError
from .execution import execute
from .jobs import Job, Observer
from .naming import DEFAULT_OUTPUT_DIR
from .request import ImageOptions, ImageRequest, UpscaleRequest
from .result import GenerationResult, RequestOutcome

__all__ = ["generate", "generate_image"]

log = logging.getLogger(__name__)


def generate(
    request: ImageRequest | UpscaleRequest,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    number: int = 1,
    name: str | None = None,
    sidecar: bool = False,
    client: genai.Client | None = None,
    on_saved: Callable[[Path], None] | None = None,
) -> GenerationResult:
    """Send request and save the returned images in output_dir.

    Args:
        request: What to generate or to enlarge.
        output_dir: Created if needed. A relative path is resolved when the run
            starts.
        number: How many times to send the request. Each normally yields one
            image, or one for each input of an upscale. A request that fails
            does not stop the others, unless they would fail for the same reason.
        name: The start of the file names: 'sunset' gives sunset_1.jpg,
            sunset_2.jpg. The default is based on the current time. No file is
            overwritten: if the name is taken, it gets a suffix (sunset-2_1.jpg).
        sidecar: Write a JSON record of the request beside each image
            (sunset_1.json), with the prompt, the options and the input paths.
        client: The genai client to use. By default, one is created from the
            environment (see create_client) and closed afterwards.
        on_saved: Called with the path of each image file, including previews,
            once all files of its response are written. If it raises an
            Exception, that is logged and the run continues.

    Returns:
        What came of each request: the images saved, or why there were none.
        Paths are under output_dir as given.

    Raises:
        RequestError: An argument or an input file is unusable. Nothing was sent.
        CredentialsError: No usable credentials were found. Nothing was sent, and
            output_dir was not created.
        GenerationError: A request failed, or a file could not be written. result
            has what came of every request.
        GenerationInterrupted: The run was interrupted. result is as above.
    """
    if on_saved is not None and not callable(on_saved):
        raise RequestError(f"on_saved must be a function, not {type(on_saved).__name__}")
    job = Job(request, number, name)
    report = execute(
        [job], output_dir, sidecar=sidecar, client=client, observer=_Listener(job, on_saved)
    )
    (result,) = report.results
    if report.interrupted:
        raise GenerationInterrupted(result)
    if report.failure is not None:
        wrong = sum(outcome.error is not None for outcome in result.outcomes)
        count = "" if number == 1 else f"{wrong} of {number} requests failed or were not sent: "
        raise GenerationError(f"{count}{report.failure}", result) from report.failure
    return result


class _Listener(Observer):
    """Logs the progress of a job, and passes the saved files on to on_saved."""

    def __init__(self, job: Job, on_saved: Callable[[Path], None] | None) -> None:
        self._job = job
        self._on_saved = on_saved

    def sending(self, job: int, number: int) -> None:  # noqa: ARG002 - there is only one job
        log.info("Sending request%s...", self._job.place(number))

    def finished(self, job: int, number: int, outcome: RequestOutcome) -> None:  # noqa: ARG002
        for text in outcome.text:
            log.info("Model response: %s", text)
        for path in outcome.files:
            log.info("Saved: %s", path)
            if self._on_saved is None:
                continue
            try:
                self._on_saved(path)
            except Exception as e:  # the caller's code can raise anything
                log.warning("on_saved failed for %s: %r.", path, e, exc_info=True)
        if outcome.error is not None:
            log.warning("Request%s failed: %s", self._job.place(number), outcome.error)


def generate_image(
    prompt: str,
    *,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    number: int = 1,
    name: str | None = None,
    sidecar: bool = False,
    client: genai.Client | None = None,
    on_saved: Callable[[Path], None] | None = None,
    **options: Unpack[ImageOptions],
) -> GenerationResult:
    """Build an ImageRequest from prompt and options, and pass it to generate().

    options are the keyword arguments of ImageRequest. The other arguments are
    those of generate(). Raises RequestError for an invalid option, and whatever
    generate() raises.
    """
    return generate(
        ImageRequest(prompt, **options),
        output_dir,
        number=number,
        name=name,
        sidecar=sidecar,
        client=client,
        on_saved=on_saved,
    )
