"""Generate images with Google's Gemini (Nano Banana) image models."""

from importlib.metadata import version

from .core import generate, generate_image
from .errors import CredentialsError, GenerationError, ImagegenError, RequestError
from .models import MAX_INPUTS, MODEL_SPECS, TEMPERATURE_RANGE, ModelSpec
from .output import OUTPUT_FORMATS
from .request import SVG_IMAGE_SIZES, UPSCALE_IMAGE_SIZES, ImageRequest

__version__ = version("gemini-imagegen")

__all__ = [
    "MAX_INPUTS",
    "MODEL_SPECS",
    "OUTPUT_FORMATS",
    "SVG_IMAGE_SIZES",
    "TEMPERATURE_RANGE",
    "UPSCALE_IMAGE_SIZES",
    "CredentialsError",
    "GenerationError",
    "ImageRequest",
    "ImagegenError",
    "ModelSpec",
    "RequestError",
    "__version__",
    "generate",
    "generate_image",
]
