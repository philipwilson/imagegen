"""Image generation with Gemini image models (generate_content).

generate() sends an ImageRequest; generate_image() builds the request from
keyword arguments first. Both are one request through execution.py.

The rules, which touch neither a file, the network nor the SDK:
    models.py       the MODEL_SPECS table
    request.py      ImageRequest and its checks
    inputs.py       the inputs, classified by name
    formats.py      the output formats and their encoders
    naming.py       what a run's files are called
    result.py       what a run returns
    errors.py       what all of them raise

Doing the work:
    execution.py    making requests ready, sending them, and cleaning up
    translation.py  what the SDK is given for a request, and what its response says
    parts.py        reading the input files
    client.py       authentication
    reservation.py  a run's name, claimed in its output directory
    output.py       saving the images
    records.py      the record of a request kept with its images

The command line:
    cli.py          the entry point: one command from arguments to exit status
    arguments.py    the parser and its help
    settings.py     where each option gets its value, and the runs of a command
    reporting.py    what is printed
    info.py         gemini-imageinfo

The package's __init__ is its public interface.

Progress and warnings go to the 'gemini_imagegen' logger; nothing is printed.
What a run did is in what generate() returns or raises, never only in the log.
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
    once it and its sidecar are written: a way to follow a long run. The
    path is absolute, so it is the file's wherever the working directory is
    by then; the paths in the result are under output_dir as it was given,
    which if relative is where it was when the run started. It is
    told and no more. An Exception it raises is logged as a warning and the
    run goes on, since the file is saved either way; an interrupt it raises
    stops the run as any other does.

    client is the genai client to send it with, for a caller that has one or
    sends many requests. Left out, one is created from the environment (see
    create_client) and closed afterwards.

    Returns:
        What the run came to: its responses say what each response held, the
        images saved with their previews and sidecars, or why it held none.
        Its files are every image file saved, empty if there was no image.

    Raises:
        RequestError: an input file is missing or unusable, name is not a
            plain file name, output_dir cannot be written to, or sidecar or
            on_saved is not what it should be; nothing was sent.
        CredentialsError: no credentials were found; nothing was sent, and
            output_dir was not created.
        GenerationError: the run failed; its result is what the run came to
            before that, any images saved among it, and __cause__ is the
            failure. It is an OutputError if what failed was writing a file.
        GenerationInterrupted: the run was interrupted (it is a
            KeyboardInterrupt); its result is what the run came to before that.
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
        # Interrupted while cleaning up, after a run that finished or failed:
        # what it came to is kept.
        raise GenerationInterrupted(result) from e
    return result


def _observer(on_saved: Callable[[Path], None] | None) -> Callable[[Path], None] | None:
    """on_saved as a run of generate()'s calls it: told, and no more.

    An Exception it raises is warned about and the run goes on: the file
    is saved whatever became of telling someone, and the rest of the run is
    still owed. An interrupt is not caught. What is not a function is
    passed on as it is, for prepared() to refuse.
    """
    if on_saved is None or not callable(on_saved):
        return on_saved

    def notify_safely(path: Path) -> None:
        try:
            on_saved(path)
        except Exception as e:  # the caller's own code: whatever it raises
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
