"""Generate images with Google's Gemini (Nano Banana) image models.

This module is the public interface. Anything in a submodule that is not
exported here can change between releases.
"""

from importlib import import_module
from importlib.metadata import version
from typing import TYPE_CHECKING

from .errors import (
    CredentialsError,
    GenerationError,
    GenerationInterrupted,
    ImagegenError,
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
    UPSCALE_IMAGE_SIZES,
    ImageOptions,
    ImageRequest,
    UpscaleRequest,
)
from .result import (
    GenerationResult,
    NoImage,
    NoImageKind,
    RequestOutcome,
    SavedImage,
    UnsavedImage,
)

if TYPE_CHECKING:
    from .client import API_KEY_VARIABLES, REQUEST_TIMEOUT_SECONDS, create_client
    from .core import generate, generate_image

__version__ = version("gemini-imagegen")

# Names imported on first use, and the module each comes from. They need the
# SDK, which takes a quarter of a second to load; --help and gemini-imageinfo
# do without it.
_NEEDS_THE_SDK = {
    "API_KEY_VARIABLES": "client",
    "REQUEST_TIMEOUT_SECONDS": "client",
    "create_client": "client",
    "generate": "core",
    "generate_image": "core",
}


# Hidden from type checkers, which would otherwise accept any attribute name.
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
    "NoImage",
    "NoImageKind",
    "PdfFile",
    "RequestError",
    "RequestOutcome",
    "SavedImage",
    "UnsavedImage",
    "UpscaleRequest",
    "VideoFile",
    "YouTubeVideo",
    "__version__",
    "create_client",
    "generate",
    "generate_image",
    "parse_input",
]
