"""Command-line interface for Gemini image generation.

Exit status: 0 if at least one file was saved, 1 if the run failed or saved
nothing, 2 for a request that could not be sent as written (a mistake on the
command line, an unusable input file or an output directory that cannot be
written to), 130 if interrupted.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import __version__
from .core import DEFAULT_OUTPUT_DIR, generate
from .errors import GenerationError, ImagegenError, RequestError
from .formats import OUTPUT_FORMATS, carries_metadata, stores_alpha
from .models import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    IMAGE_SIZES,
    MODEL_SPECS,
    PANORAMIC_ASPECT_RATIOS,
    TEMPERATURE_RANGE,
    THINKING_LEVELS,
    ModelSpec,
    models_supporting,
)
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    UPSCALE_IMAGE_SIZES,
    ImageRequest,
)

__all__ = ["build_parser", "main"]

EXIT_FAILED = 1
EXIT_USAGE = 2  # what argparse itself exits with
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT
# Given as the prompt, it stands for standard input, as it does for a file elsewhere.
_STDIN = "-"


class _ConsoleHandler(logging.Handler):
    """Print the library's log records: progress to stdout, warnings to stderr."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            print(f"Warning: {record.getMessage()}", file=sys.stderr)
        else:
            print(record.getMessage())


@contextmanager
def _library_log_printed() -> Iterator[None]:
    """Show the library's progress and warnings on the console while the block runs."""
    logger = logging.getLogger(__package__)
    handler = _ConsoleHandler()
    level, propagate = logger.level, logger.propagate
    # Printed here and nowhere else: a handler further up would print it again.
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        # setLevel, not an assignment: it also forgets what the loggers
        # below this one worked out while the level was INFO.
        logger.setLevel(level)
        logger.propagate = propagate


def _model_help() -> str:
    models = ", ".join(f"{alias} ({spec.name})" for alias, spec in MODEL_SPECS.items())
    return f"Model: {models}. Default: {DEFAULT_MODEL}"


def _models(predicate: Callable[[ModelSpec], bool]) -> str:
    """The aliases of the models satisfying predicate, for a help string."""
    return ", ".join(models_supporting(predicate))


def _one_of(choices: Iterable[str]) -> str:
    """How an option's values are shown in the usage line: {a,b,c}.

    They are not given to argparse as choices: whether a value is one of
    them is for ImageRequest to say, like every other rule about a request.
    """
    return f"{{{','.join(choices)}}}"


def _size_limits_help() -> str:
    """Which models take each image size that not every model takes."""
    notes = []
    for size in IMAGE_SIZES:
        takers = [alias for alias, spec in MODEL_SPECS.items() if size in spec.image_sizes]
        if len(takers) < len(MODEL_SPECS):
            notes.append(f"{size} is supported by: {', '.join(takers)}.")
    return " ".join(notes)


def _format_help() -> str:
    opaque = ", ".join(name for name in OUTPUT_FORMATS if not stores_alpha(name))
    recording = ", ".join(name for name in OUTPUT_FORMATS if carries_metadata(name))
    return (
        "Save each image in this format, converting it unless it came in that format. "
        "Default: save it as the model returned it (a JPEG, or a PNG with --transparent). "
        "An image saved as it came keeps Google's Content Credentials; a converted one "
        f"has none. Not combinable with --transparent: {opaque}. Always converted, to "
        f"record the prompt and options in the file: {recording}"
    )


def _counted(count: int, noun: str) -> str:
    """'1 image', '3 images'."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _summary(request: ImageRequest) -> str:
    """What the request asks for, one option per line."""
    if request.upscale:
        lines = [f"Request: upscale {_counted(len(request.inputs), 'image')}"]
    else:
        # On one line, however many the prompt has.
        prompt = " ".join(request.prompt.split())
        lines = [
            f"Request: {_counted(request.number, 'image')}",
            f"  Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}",
        ]
    lines.append(f"  Model: {request.model_id}")
    if request.effective_aspect_ratio is not None:
        lines.append(f"  Aspect ratio: {request.effective_aspect_ratio}")
    if request.temperature is not None:
        lines.append(f"  Temperature: {request.temperature}")
    if request.image_size is not None:
        lines.append(f"  Image size: {request.image_size}")
    if request.thinking_level is not None:
        lines.append(f"  Thinking level: {request.thinking_level}")
    if request.google_search:
        lines.append("  Google Search grounding: enabled")
    if request.transparent:
        lines.append("  Background: transparent")
    if request.svg:
        lines.append("  Output: layered SVG with raster preview")
    if request.mask is not None:
        lines.append(f"  Mask: {request.mask} (edits limited to its white area)")
    if request.output_format is not None:
        lines.append(f"  Format: {request.output_format.upper()}")
    if request.inputs:
        lines.append(f"  Inputs: {len(request.inputs)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The command line's parser, with its help derived from MODEL_SPECS."""
    parser = argparse.ArgumentParser(
        prog="gemini-imagegen",
        description="Generate images using Gemini (Nano Banana) image models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "A serene Japanese garden at sunset"
  %(prog)s --model pro "A cyberpunk cityscape"
  %(prog)s --aspect 16:9 "Mountain landscape"
  %(prog)s -f prompt.txt --model pro
  %(prog)s -o posters --name eclipse "Poster of a solar eclipse"
  %(prog)s -i photo.jpg "Convert to watercolor painting"
  %(prog)s -n 4 "Generate four variations"
  %(prog)s -t 1.5 "More creative output"
  %(prog)s --format webp "A crystal ball"
  %(prog)s --model nb21 --image-size 4K "Ultra high-res poster"
  %(prog)s --model nb21 --aspect 8:1 --image-size 2K "Panoramic skyline banner"
  %(prog)s --thinking high "Detailed infographic explaining solar eclipses"
  %(prog)s --search "5-day weather forecast poster for Tokyo"
  %(prog)s --model nb3 --image-size 8K "Print-resolution botanical poster"
  %(prog)s --transparent "Die-cut sticker of a smiling red apple"
  %(prog)s --svg "Flat coffee shop logo with the text HELLO BREW"
  %(prog)s --format png "Photo of a lighthouse at dusk"
  %(prog)s --image-size 1280x720 "Video thumbnail of a rocket launch"
  %(prog)s -i photo.jpg --mask sky.png "Add a hot air balloon"
  %(prog)s --upscale -i photo.jpg --image-size 4K
  %(prog)s -i talk.mp4 "Poster summarising this video"
  %(prog)s -i report.pdf "Infographic of the key figures"
        """,
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Text description of the image to generate; - reads it from standard input",
    )
    parser.add_argument(
        "--prompt-file",
        "--file",
        "-f",
        type=Path,
        metavar="FILE",
        help="Read the prompt from a UTF-8 text file",
    )
    parser.add_argument(
        "--input",
        "--image",
        "-i",
        action="append",
        dest="inputs",
        metavar="INPUT",
        help=(
            "Input(s), repeatable: reference image(s) for editing, PDF "
            "files, and video files or YouTube URLs. Video is supported by: "
            f"{_models(lambda s: s.supports_video)}"
        ),
    )
    parser.add_argument(
        "--model", "-m", metavar=_one_of(MODEL_SPECS), default=DEFAULT_MODEL, help=_model_help()
    )
    parser.add_argument(
        "--aspect",
        "--aspect-ratio",
        "-a",
        metavar=_one_of(ASPECT_RATIOS),
        help=(
            f"Aspect ratio. Default: {DEFAULT_ASPECT_RATIO}. Not combinable with a custom "
            f"WIDTHxHEIGHT --image-size. Panoramic ratios ({', '.join(PANORAMIC_ASPECT_RATIOS)}) "
            f"are supported by: {_models(lambda s: s.supports_panoramic)}"
        ),
    )
    parser.add_argument(
        "--number", "-n", type=int, default=1, help="Number of images to generate. Default: 1"
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        help=f"Generation temperature, {TEMPERATURE_RANGE[0]}-{TEMPERATURE_RANGE[1]}",
    )
    parser.add_argument("--format", metavar=_one_of(OUTPUT_FORMATS), help=_format_help())
    parser.add_argument(
        "--output-dir",
        "--output",
        "-o",
        type=Path,
        metavar="DIR",
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f"Directory to save the files in, created if need be. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--name",
        help=(
            "What to call the files: NAME_1, NAME_2 and so on, each with its format's "
            "extension. Default: gemini_<date>_<time>. No file is overwritten: a name "
            "that is taken gains a suffix (NAME-2_1)"
        ),
    )
    parser.add_argument(
        "--image-size",
        metavar=_one_of((*IMAGE_SIZES, "WIDTHxHEIGHT")),
        help=(
            f"Output image size. {_size_limits_help()} "
            f"Custom WIDTHxHEIGHT pixel dimensions ({CUSTOM_DIMENSION_MIN}-{CUSTOM_DIMENSION_MAX} "
            "per side, not combinable with --aspect) are supported by: "
            f"{_models(lambda s: s.supports_custom_dimensions)}"
        ),
    )
    parser.add_argument(
        "--thinking",
        "--thinking-level",
        metavar=_one_of(THINKING_LEVELS),
        help=(
            "Reasoning depth. "
            + "; ".join(
                f"{alias}: {'/'.join(spec.thinking_levels)}" for alias, spec in MODEL_SPECS.items()
            )
        ),
    )
    parser.add_argument(
        "--search",
        "--google-search",
        action="store_true",
        help=(
            "Enable Google Search grounding for real-world/current facts. Supported by: "
            f"{_models(lambda s: s.supports_search)}"
        ),
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help=(
            "Generate on a transparent background (RGBA). Supported by: "
            f"{_models(lambda s: s.supports_transparent)}"
        ),
    )
    parser.add_argument(
        "--svg",
        action="store_true",
        help=(
            "Generate a layered SVG with editable text, saved as .svg plus a raster "
            "preview. Not combinable with --search or --image-size 8K. "
            f"Supported by: {_models(lambda s: s.supports_svg)}"
        ),
    )
    parser.add_argument(
        "--mask",
        type=Path,
        help=(
            "Binary PNG mask for the first --input: only its white area is edited. "
            "Must match that image in pixel dimensions; the image must be opaque. "
            f"Not combinable with --svg. Supported by: {_models(lambda s: s.supports_mask)}"
        ),
    )
    parser.add_argument(
        "--upscale",
        action="store_true",
        help=(
            "Enlarge the --input image(s) to --image-size "
            f"({'/'.join(UPSCALE_IMAGE_SIZES)}) without changing their content; takes no "
            "prompt. Not combinable with --aspect, --search, --svg, --transparent, --mask or -n. "
            f"Supported by: {_models(lambda s: s.supports_upscale)}"
        ),
    )
    return parser


def _resolve_prompt(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    """The prompt from the command line, standard input or --prompt-file, or none.

    Exits if the place named cannot supply one. Whether the run needs a
    prompt is for ImageRequest to say.
    """
    prompt: str | None = args.prompt
    file: Path | None = args.prompt_file
    if file is not None:
        if prompt is not None:
            parser.error("Cannot specify both a prompt and --prompt-file/-f")
        try:
            prompt = file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as e:
            parser.error(f"Cannot read --prompt-file {file}: {e}")
        if not prompt:
            parser.error(f"--prompt-file {file} is empty")
    elif prompt == _STDIN:
        try:
            prompt = sys.stdin.read().strip()
        except (OSError, UnicodeDecodeError) as e:
            parser.error(f"Cannot read the prompt from standard input: {e}")
        if not prompt:
            parser.error("Standard input held no prompt")
    return prompt or ""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    prompt = _resolve_prompt(parser, args)
    # A .env file in the working directory, or the nearest one above it, can
    # supply the credentials.
    load_dotenv(find_dotenv(usecwd=True))

    try:
        request = ImageRequest(
            prompt=prompt,
            model=args.model,
            aspect_ratio=args.aspect,
            inputs=args.inputs or (),
            number=args.number,
            temperature=args.temperature,
            output_format=args.format,
            image_size=args.image_size,
            thinking_level=args.thinking,
            google_search=args.search,
            transparent=args.transparent,
            svg=args.svg,
            mask=args.mask,
            upscale=args.upscale,
        )
        print(_summary(request))
        with _library_log_printed():
            saved_files = generate(request, args.output_dir, name=args.name).files
    except GenerationError as e:
        print(f"Error generating image: {e}", file=sys.stderr)
        if e.result.files:
            print(
                f"The run stopped early, after saving {_counted(len(e.result.files), 'file')}:",
                file=sys.stderr,
            )
            for saved_file in e.result.files:
                print(f"  {saved_file}", file=sys.stderr)
        return EXIT_FAILED
    except RequestError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except ImagegenError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        # Each file was reported as it was saved, so nothing more needs listing.
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED

    if not saved_files:
        print("No image was saved.", file=sys.stderr)
        return EXIT_FAILED
    print(f"\nSaved {_counted(len(saved_files), 'file')}")
    return 0
