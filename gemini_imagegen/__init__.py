"""Generate images with Google's Gemini (Nano Banana) image models.

This module is the package's public interface: everything meant to be used
from outside is imported here. The submodules are how it is put together, and
what they hold beyond these names can change between releases.
"""

from importlib.metadata import version

from .client import API_KEY_VARIABLES, REQUEST_TIMEOUT_SECONDS, create_client
from .core import DEFAULT_OUTPUT_DIR, generate, generate_image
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
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    DEFAULT_ASPECT_RATIO,
    METADATA_KEYS,
    UPSCALE_IMAGE_SIZES,
    ImageOptions,
    ImageRequest,
)
from .result import GenerationResult, ResponseOutcome, SavedImage

__version__ = version("gemini-imagegen")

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
    "PdfFile",
    "RequestError",
    "ResponseOutcome",
    "SavedImage",
    "VideoFile",
    "YouTubeVideo",
    "__version__",
    "create_client",
    "generate",
    "generate_image",
    "parse_input",
]
