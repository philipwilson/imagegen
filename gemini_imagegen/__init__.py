"""Generate images with Google's Gemini (Nano Banana) image models.

This module is the package's public interface: everything meant to be used
from outside is imported here. The submodules are how it is put together, and
what they hold beyond these names can change between releases.
"""

from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING

from .errors import (
    CredentialsError,
    GenerationError,
    GenerationInterrupted,
    ImagegenError,
    OutputError,
    RequestError,
)
from .formats import OUTPUT_FORMATS
from .inputs import ImageFile, Input, PdfFile, VideoFile, YouTubeVideo, parse_input
from .models import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    IMAGE_SIZES,
    MODEL_SPECS,
    PANORAMIC_ASPECT_RATIOS,
    STANDARD_ASPECT_RATIOS,
    TEMPERATURE_RANGE,
    THINKING_LEVELS,
    ModelSpec,
)
from .naming import DEFAULT_OUTPUT_DIR
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    METADATA_KEYS,
    UPSCALE_IMAGE_SIZES,
    ImageOptions,
    ImageRequest,
)
from .result import GenerationResult, NoImageKind, ResponseOutcome, SavedImage, UnsavedImage

if TYPE_CHECKING:
    from .client import API_KEY_VARIABLES, REQUEST_TIMEOUT_SECONDS, create_client
    from .core import generate, generate_image

__version__ = version("gemini-imagegen")

# The names that need the SDK, and the module each is in. Loading the SDK
# takes a quarter of a second, which a command that sends nothing (--help,
# gemini-imageinfo) should not pay, so these are imported when first asked for.
_NEEDS_THE_SDK = {
    "API_KEY_VARIABLES": "client",
    "REQUEST_TIMEOUT_SECONDS": "client",
    "create_client": "client",
    "generate": "core",
    "generate_image": "core",
}


# Hidden from a type checker, which would take it to mean that the package
# has every name: the imports above tell it which ones there are.
if not TYPE_CHECKING:  # pragma: no branch

    def __getattr__(name: str) -> object:
        if name not in _NEEDS_THE_SDK:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(import_module(f".{_NEEDS_THE_SDK[name]}", __name__), name)
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_NEEDS_THE_SDK))


__all__ = [
    "API_KEY_VARIABLES",
    "ASPECT_RATIOS",
    "CUSTOM_DIMENSION_MAX",
    "CUSTOM_DIMENSION_MIN",
    "DEFAULT_ASPECT_RATIO",
    "DEFAULT_MODEL",
    "DEFAULT_OUTPUT_DIR",
    "IMAGE_SIZES",
    "METADATA_KEYS",
    "MODEL_SPECS",
    "OUTPUT_FORMATS",
    "PANORAMIC_ASPECT_RATIOS",
    "REQUEST_TIMEOUT_SECONDS",
    "STANDARD_ASPECT_RATIOS",
    "TEMPERATURE_RANGE",
    "THINKING_LEVELS",
    "UPSCALE_IMAGE_SIZES",
    "CredentialsError",
    "GenerationError",
    "GenerationInterrupted",
    "GenerationResult",
    "ImageFile",
    "ImageOptions",
    "ImageRequest",
    "ImagegenError",
    "Input",
    "ModelSpec",
    "NoImageKind",
    "OutputError",
    "PdfFile",
    "RequestError",
    "ResponseOutcome",
    "SavedImage",
    "UnsavedImage",
    "VideoFile",
    "YouTubeVideo",
    "__version__",
    "create_client",
    "generate",
    "generate_image",
    "parse_input",
]
