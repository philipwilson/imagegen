"""Command-line interface for Gemini image generation.

Exit status: 0 if at least one file was saved, 1 if the run failed or saved
nothing, 2 for a request that could not be sent as written (a mistake on the
command line or an unusable input file), 130 if interrupted.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import __version__
from .core import DEFAULT_OUTPUT_DIR, generate
from .errors import GenerationError, ImagegenError, RequestError
from .models import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    EXTREME_ASPECT_RATIOS,
    IMAGE_SIZES,
    MAX_INPUTS,
    MODEL_SPECS,
    TEMPERATURE_RANGE,
    THINKING_LEVELS,
    ModelSpec,
    models_supporting,
)
from .output import DEFAULT_OUTPUT_FORMAT, OUTPUT_FORMATS
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    SVG_IMAGE_SIZES,
    UPSCALE_IMAGE_SIZES,
    ImageRequest,
    parse_custom_dimensions,
)

__all__ = ["main"]

EXIT_USAGE = 2  # what argparse itself exits with
EXIT_INTERRUPTED = 130  # the shell's convention: 128 + SIGINT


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
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _model_help() -> str:
    parts = []
    for alias, spec in MODEL_SPECS.items():
        note = f"; DEPRECATED: {spec.deprecated}" if spec.deprecated else ""
        parts.append(f"{alias} ({spec.description}{note})")
    return f"Model: {', '.join(parts)}. Default: {DEFAULT_MODEL}"


def _models(predicate: Callable[[ModelSpec], bool]) -> str:
    """The aliases of the models satisfying predicate, for a help string."""
    return ", ".join(models_supporting(predicate))


def _has_panoramic_ratios(spec: ModelSpec) -> bool:
    return set(EXTREME_ASPECT_RATIOS) <= set(spec.aspect_ratios)


def _image_size(value: str) -> str:
    """argparse type for --image-size: a named size or custom WIDTHxHEIGHT."""
    if value in IMAGE_SIZES or parse_custom_dimensions(value):
        return value
    raise argparse.ArgumentTypeError(
        f"invalid value '{value}' (choose from {', '.join(IMAGE_SIZES)}, "
        "or custom WIDTHxHEIGHT such as 1024x768)"
    )


def _build_parser() -> argparse.ArgumentParser:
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
  %(prog)s -i photo.jpg "Convert to watercolor painting"
  %(prog)s -n 4 "Generate four variations"
  %(prog)s -t 1.5 "More creative output"
  %(prog)s --format webp "Save as WebP"
  %(prog)s --model nb21 --image-size 4K "Ultra high-res poster"
  %(prog)s --model nb21 --aspect 8:1 --image-size 2K "Panoramic skyline banner"
  %(prog)s --thinking high "Detailed infographic explaining solar eclipses"
  %(prog)s --search "5-day weather forecast poster for Tokyo"
  %(prog)s --model nb3 --image-size 8K "Print-resolution botanical poster"
  %(prog)s --transparent "Die-cut sticker of a smiling red apple"
  %(prog)s --svg "Flat coffee shop logo with the text HELLO BREW"
  %(prog)s --format jpeg "Photo of a lighthouse at dusk"
  %(prog)s --image-size 1280x720 "Video thumbnail of a rocket launch"
  %(prog)s -i photo.jpg --mask sky.png "Add a hot air balloon"
  %(prog)s --upscale -i photo.jpg --image-size 4K
  %(prog)s -i talk.mp4 "Poster summarising this video"
  %(prog)s -i report.pdf "Infographic of the key figures"
        """,
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("prompt", nargs="?", help="Text description of the image to generate")
    parser.add_argument("--file", "-f", type=Path, help="Read the prompt from a UTF-8 text file")
    parser.add_argument(
        "--input",
        "--image",
        "-i",
        action="append",
        dest="inputs",
        metavar="INPUT",
        help=(
            f"Input(s), max {MAX_INPUTS}, repeatable: reference image(s) for editing, PDF "
            "files, and video files or YouTube URLs. Video is supported by: "
            f"{_models(lambda s: s.supports_video)}"
        ),
    )
    parser.add_argument(
        "--model", "-m", choices=tuple(MODEL_SPECS), default=DEFAULT_MODEL, help=_model_help()
    )
    parser.add_argument(
        "--aspect",
        "-a",
        choices=ASPECT_RATIOS,
        help=(
            f"Aspect ratio. Default: {DEFAULT_ASPECT_RATIO}. Not combinable with a custom "
            f"WIDTHxHEIGHT --image-size. Panoramic ratios ({', '.join(EXTREME_ASPECT_RATIOS)}) "
            f"are supported by: {_models(_has_panoramic_ratios)}"
        ),
    )
    parser.add_argument(
        "--number", "-n", type=int, default=1, help="Number of images to generate. Default: 1"
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        help="Generation temperature, {}-{}".format(*TEMPERATURE_RANGE),
    )
    parser.add_argument(
        "--format",
        choices=OUTPUT_FORMATS,
        default=DEFAULT_OUTPUT_FORMAT,
        help=(
            f"Output format. Default: {DEFAULT_OUTPUT_FORMAT}. jpeg is not combinable with "
            "--transparent; only png files carry prompt metadata"
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--image-size",
        type=_image_size,
        metavar=f"{{{','.join(IMAGE_SIZES)},WIDTHxHEIGHT}}",
        help=(
            f"Output image size. 4K is supported by: {_models(lambda s: '4K' in s.image_sizes)}; "
            f"8K by: {_models(lambda s: '8K' in s.image_sizes)}; "
            f"not supported by: {_models(lambda s: not s.image_sizes)}. "
            f"Custom WIDTHxHEIGHT pixel dimensions ({CUSTOM_DIMENSION_MIN}-{CUSTOM_DIMENSION_MAX} "
            "per side, not combinable with --aspect or --svg) are supported by: "
            f"{_models(lambda s: s.supports_custom_dimensions)}"
        ),
    )
    parser.add_argument(
        "--thinking",
        type=str.lower,
        choices=THINKING_LEVELS,
        help=(
            "Reasoning depth (allowed levels depend on model). Supported by: "
            f"{_models(lambda s: bool(s.thinking_levels))}; "
            f"not supported by: {_models(lambda s: not s.thinking_levels)}"
        ),
    )
    parser.add_argument(
        "--search",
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
            f"preview. Sizes {'/'.join(SVG_IMAGE_SIZES)} only; not combinable with --search. "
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
    """The prompt from the command line or --file; exits with a usage error if neither fits."""
    prompt: str | None = args.prompt
    file: Path | None = args.file
    if args.upscale:
        if file is not None or prompt is not None:
            parser.error("--upscale takes no prompt")
        return ""
    if file is None:
        if prompt is None or not prompt.strip():
            parser.error("Either provide a prompt or use --file/-f to read from a file")
        return prompt
    if prompt is not None:
        parser.error("Cannot specify both a prompt and --file/-f")
    try:
        prompt = file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as e:
        parser.error(f"Cannot read --file {file}: {e}")
    if not prompt:
        parser.error(f"--file {file} is empty")
    return prompt


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (sys.argv if argv is None) and return the exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    prompt = _resolve_prompt(parser, args)
    # A .env file in the working directory (or above it) can supply the credentials.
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
        with _library_log_printed():
            saved_files = generate(request, args.output)
    except GenerationError as e:
        print(f"Error generating image: {e}", file=sys.stderr)
        if e.saved_files:
            print(
                f"The run stopped early; {len(e.saved_files)} file(s) were saved before the "
                "failure:",
                file=sys.stderr,
            )
            for saved_file in e.saved_files:
                print(f"  {saved_file}", file=sys.stderr)
        return 1
    except RequestError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except ImagegenError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        # Each file was reported as it was saved, so nothing more needs listing.
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED

    if not saved_files:
        return 1
    print(f"\nSaved {len(saved_files)} file(s)")
    return 0
