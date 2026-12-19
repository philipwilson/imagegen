"""Generate images with Google's Gemini (Nano Banana) image models."""

from importlib.metadata import version

from .core import generate, generate_image
from .errors import CredentialsError, GenerationError, ImagegenError, RequestError
from .request import ImageRequest

__version__ = version("gemini-imagegen")

__all__ = [
    "CredentialsError",
    "GenerationError",
    "ImageRequest",
    "ImagegenError",
    "RequestError",
    "__version__",
    "generate",
    "generate_image",
]
