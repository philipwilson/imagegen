"""Generate images with Google's Gemini (Nano Banana) image models."""

from importlib.metadata import version

from .client import REQUEST_TIMEOUT_SECONDS, create_client
from .core import generate, generate_image
from .errors import CredentialsError, GenerationError, ImagegenError, RequestError
from .inputs import ImageFile, Input, PdfFile, VideoFile, YouTubeVideo
from .models import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    IMAGE_SIZES,
    MAX_INPUTS,
    MODEL_SPECS,
    TEMPERATURE_RANGE,
    THINKING_LEVELS,
    ModelSpec,
)
from .output import OUTPUT_FORMATS
from .request import (
    CUSTOM_DIMENSION_MAX,
    CUSTOM_DIMENSION_MIN,
    SVG_IMAGE_SIZES,
    UPSCALE_IMAGE_SIZES,
    ImageRequest,
)

__version__ = version("gemini-imagegen")

# Everything the docstrings of generate() and ImageRequest name.
__all__ = [
    "ASPECT_RATIOS",
    "CUSTOM_DIMENSION_MAX",
    "CUSTOM_DIMENSION_MIN",
    "DEFAULT_MODEL",
    "IMAGE_SIZES",
    "MAX_INPUTS",
    "MODEL_SPECS",
    "OUTPUT_FORMATS",
    "REQUEST_TIMEOUT_SECONDS",
    "SVG_IMAGE_SIZES",
    "TEMPERATURE_RANGE",
    "THINKING_LEVELS",
    "UPSCALE_IMAGE_SIZES",
    "CredentialsError",
    "GenerationError",
    "ImageFile",
    "ImageRequest",
    "ImagegenError",
    "Input",
    "ModelSpec",
    "PdfFile",
    "RequestError",
    "VideoFile",
    "YouTubeVideo",
    "__version__",
    "create_client",
    "generate",
    "generate_image",
]
