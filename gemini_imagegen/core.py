"""The Python API: generate() and generate_image().

Modules that hold rules and do no I/O:
    models.py       the MODEL_SPECS table
    request.py      ImageRequest and its validation
    inputs.py       input types, classified by name
    formats.py      output formats and their encoders
    naming.py       names of output files
    records.py      the record of a request: its layout, and how it is checked
    old_records.py  the text that earlier versions stored in a PNG
    result.py       result types
    errors.py       exceptions
    _images.py      shared Pillow helpers

Modules that do the work:
    execution.py    preparing requests, sending them and cleaning up
    translation.py  converting requests and responses to and from SDK types
    parts.py        reading input files
    client.py       authentication
    reservation.py  claiming a run's name in the output directory
    output.py       saving images
    record_files.py sidecars, and records in PNGs
    _signals.py     interrupts, and the steps that they must not separate

The command line:
    cli.py          entry point and exit status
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

from .errors import GenerationError, GenerationInterrupted
from .execution import prepared
from .naming import DEFAULT_OUTPUT_DIR
from .request import ImageOptions, ImageRequest
from .result import GenerationResult

__all__ = ["generate", "generate_image"]

log = logging.getLogger(__name__)


def generate(
    request: ImageRequest,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    name: str | None = None,
    sidecar: bool = False,
    client: genai.Client | None = None,
    on_saved: Callable[[Path], None] | None = None,
) -> GenerationResult:
    """Send request and save the returned images in output_dir.

    Args:
        request: What to generate.
        output_dir: Created if needed. A relative path is resolved when the run
            starts.
        name: The start of the file names: 'sunset' gives sunset_1.jpg,
            sunset_2.jpg. The default is based on the current time. No file is
            overwritten: if the name is taken, it gets a suffix (sunset-2_1.jpg).
        sidecar: Write a JSON record of the request beside each image
            (sunset_1.json), with the prompt, the options and the input paths.
        client: The genai client to use. By default, one is created from the
            environment (see create_client) and closed afterwards.
        on_saved: Called with the absolute path of each image file, including
            previews, once the file and its sidecar are written. If it raises an
            Exception, that is logged and the run continues.

    Returns:
        The images saved from each response, or why there were none. Paths are
        under output_dir as given.

    Raises:
        RequestError: An argument or an input file is unusable. Nothing was sent.
        CredentialsError: No usable credentials were found. Nothing was sent, and
            output_dir was not created.
        GenerationError: The run failed. result holds what it completed, and
            __cause__ is the underlying error. The subclass OutputError means
            that a file could not be written.
        GenerationInterrupted: The run was interrupted. result holds what it
            completed.
    """
    result = None
    try:
        with prepared(
            [(request, name)],
            output_dir,
            sidecar=sidecar,
            client=client,
            on_saved=_observer(on_saved),
        ) as (run,):
            try:
                result = run.send()
            except (GenerationError, GenerationInterrupted) as e:
                result = e.result
                raise
    except KeyboardInterrupt as e:
        if result is None or isinstance(e, GenerationInterrupted):
            raise
        # Interrupted during cleanup, when the run already has a result.
        raise GenerationInterrupted(result) from e
    return result


def _observer(on_saved: Callable[[Path], None] | None) -> Callable[[Path], None] | None:
    """Wrap on_saved so that an Exception it raises is logged and the run continues.

    A value that is not callable is returned unchanged, for prepared() to reject.
    """
    if on_saved is None or not callable(on_saved):
        return on_saved

    def notify_safely(path: Path) -> None:
        try:
            on_saved(path)
        except Exception as e:  # the caller's code can raise anything
            log.warning("on_saved failed for %s: %r.", path, e, exc_info=True)

    return notify_safely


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
    """Build an ImageRequest from prompt and options, and pass it to generate().

    options are the keyword arguments of ImageRequest. The other arguments are
    those of generate(). Raises RequestError for an invalid option, and whatever
    generate() raises.
    """
    request = ImageRequest(prompt, **options)
    return generate(
        request, output_dir, name=name, sidecar=sidecar, client=client, on_saved=on_saved
    )
