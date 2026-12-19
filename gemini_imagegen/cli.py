"""Command-line interface for Gemini image generation."""

import argparse
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import __version__
from .client import GENERATION_ERRORS
from .core import GenerationInterrupted, generate
from .models import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    EXTREME_ASPECT_RATIOS,
    IMAGE_SIZES,
    MODEL_SPECS,
    THINKING_LEVELS,
    models_supporting,
)
from .output import OUTPUT_FORMATS
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    CUSTOM_DIMENSION_PATTERN,
    SVG_IMAGE_SIZES,
    UPSCALE_IMAGE_SIZES,
    ImageRequest,
)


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
        note = f"; DEPRECATED: {spec.deprecated}" if spec.deprecated else ''
        parts.append(f"{alias} ({spec.description}{note})")
    return f"Model: {', '.join(parts)}. Default: {DEFAULT_MODEL}"


def _image_size(value: str) -> str:
    """argparse type for --image-size: a named size or custom WIDTHxHEIGHT."""
    if value in IMAGE_SIZES or CUSTOM_DIMENSION_PATTERN.fullmatch(value):
        return value
    raise argparse.ArgumentTypeError(
        f"invalid value '{value}' (choose from {', '.join(IMAGE_SIZES)}, "
        "or custom WIDTHxHEIGHT such as 1024x768)"
    )


def _build_parser() -> argparse.ArgumentParser:
    model_choices = list(MODEL_SPECS)
    parser = argparse.ArgumentParser(
        description='Generate images using Gemini (Nano Banana) image models',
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
        """
    )
    parser.add_argument(
        '--version', '-V',
        action='version',
        version=f'%(prog)s {__version__}'
    )
    parser.add_argument(
        'prompt',
        nargs='?',
        help='Text description of the image to generate'
    )
    parser.add_argument(
        '--file', '-f',
        type=Path,
        help='Read prompt from a file'
    )
    parser.add_argument(
        '--image', '-i',
        action='append',
        dest='images',
        metavar='INPUT',
        help=(
            'Input(s), max 14, repeatable: reference image(s) for editing, PDF files, '
            'and video files or YouTube URLs. Video is supported by: '
            f"{', '.join(models_supporting(lambda s: s.supports_video))}"
        )
    )
    parser.add_argument(
        '--model', '-m',
        choices=model_choices,
        default=DEFAULT_MODEL,
        help=_model_help()
    )
    parser.add_argument(
        '--aspect', '-a',
        choices=ASPECT_RATIOS,
        help=(
            'Aspect ratio. Default: 1:1. Not combinable with a custom '
            'WIDTHxHEIGHT --image-size. Panoramic ratios '
            f"({', '.join(EXTREME_ASPECT_RATIOS)}) are supported by: "
            f"{', '.join(models_supporting(lambda s: EXTREME_ASPECT_RATIOS[0] in s.aspect_ratios))}"
        )
    )
    parser.add_argument(
        '--number', '-n',
        type=int,
        default=1,
        help='Number of images to generate. Default: 1'
    )
    parser.add_argument(
        '--temperature', '-t',
        type=float,
        help='Generation temperature 0.0-2.0'
    )
    parser.add_argument(
        '--format',
        choices=OUTPUT_FORMATS,
        default='png',
        help=(
            'Output format. Default: png. jpeg is not combinable with --transparent; '
            'only png files carry prompt metadata'
        )
    )
    parser.add_argument(
        '--output', '-o',
        default='output',
        help='Output directory. Default: output'
    )
    parser.add_argument(
        '--image-size',
        type=_image_size,
        metavar=f"{{{','.join(IMAGE_SIZES)},WIDTHxHEIGHT}}",
        help=(
            f"Output image size. 4K is supported by: "
            f"{', '.join(models_supporting(lambda s: '4K' in s.image_sizes))}; "
            f"8K by: {', '.join(models_supporting(lambda s: '8K' in s.image_sizes))}; "
            f"not supported by: {', '.join(models_supporting(lambda s: not s.image_sizes))}. "
            f"Custom WIDTHxHEIGHT pixel dimensions ({CUSTOM_DIMENSION_MIN}-{CUSTOM_DIMENSION_MAX} "
            "per side, not combinable with --aspect or --svg) are supported by: "
            f"{', '.join(models_supporting(lambda s: s.supports_custom_dimensions))}"
        )
    )
    parser.add_argument(
        '--thinking',
        choices=THINKING_LEVELS,
        help=(
            'Reasoning depth (allowed levels depend on model). Supported by: '
            f"{', '.join(models_supporting(lambda s: bool(s.thinking_levels)))}; "
            f"not supported by: {', '.join(models_supporting(lambda s: not s.thinking_levels))}"
        )
    )
    parser.add_argument(
        '--search',
        action='store_true',
        help=(
            'Enable Google Search grounding for real-world/current facts. Supported by: '
            f"{', '.join(models_supporting(lambda s: s.supports_search))}"
        )
    )

    parser.add_argument(
        '--transparent',
        action='store_true',
        help=(
            'Generate on a transparent background (RGBA). Supported by: '
            f"{', '.join(models_supporting(lambda s: s.supports_transparent))}"
        )
    )
    parser.add_argument(
        '--svg',
        action='store_true',
        help=(
            'Generate a layered SVG with editable text, saved as .svg plus a raster '
            f"preview. Sizes {'/'.join(SVG_IMAGE_SIZES)} only; not combinable with --search. "
            f"Supported by: {', '.join(models_supporting(lambda s: s.supports_svg))}"
        )
    )
    parser.add_argument(
        '--mask',
        type=Path,
        help=(
            'Binary PNG mask for the first --image: only its white area is edited. '
            'Must match that image in pixel dimensions; the image must be opaque. '
            'Not combinable with --svg. Supported by: '
            f"{', '.join(models_supporting(lambda s: s.supports_mask))}"
        )
    )
    parser.add_argument(
        '--upscale',
        action='store_true',
        help=(
            'Enlarge the --image input(s) to --image-size '
            f"({'/'.join(UPSCALE_IMAGE_SIZES)}) without changing their content; takes no "
            'prompt. Not combinable with --aspect, --search, --svg, --transparent, --mask or -n. '
            f"Supported by: {', '.join(models_supporting(lambda s: s.supports_upscale))}"
        )
    )
    return parser


def _resolve_prompt(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    """The prompt from the command line or --file; exits with a message if neither fits."""
    if args.upscale:
        if args.file or args.prompt is not None:
            parser.error("--upscale takes no prompt")
        prompt = ''
    elif args.file and args.prompt is not None:
        parser.error("Cannot specify both a prompt and --file/-f")
    elif args.file:
        if not args.file.exists():
            print(f"Error: File not found: {args.file}", file=sys.stderr)
            sys.exit(1)
        prompt = args.file.read_text().strip()
        if not prompt:
            print(f"Error: File is empty: {args.file}", file=sys.stderr)
            sys.exit(1)
    elif args.prompt and args.prompt.strip():
        prompt = args.prompt
    else:
        parser.error("Either provide a prompt or use --file/-f to read from a file")
    return prompt


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    prompt = _resolve_prompt(parser, args)
    # A .env file in the working directory (or above it) can supply the credentials.
    load_dotenv(find_dotenv(usecwd=True))

    try:
        request = ImageRequest(
            prompt=prompt,
            model=args.model,
            aspect_ratio=args.aspect,
            images=args.images or (),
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
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except GenerationInterrupted as e:
        print(f"Error generating image: {e}", file=sys.stderr)
        print(
            f"The run stopped early; {len(e.saved_files)} file(s) were saved before the failure:",
            file=sys.stderr,
        )
        for saved_file in e.saved_files:
            print(f"  {saved_file}", file=sys.stderr)
        sys.exit(1)
    except GENERATION_ERRORS as e:
        print(f"Error generating image: {e}", file=sys.stderr)
        sys.exit(1)

    if not saved_files:
        sys.exit(1)
    print(f"\nSaved {len(saved_files)} file(s)")
    sys.exit(0)


if __name__ == '__main__':
    main()
