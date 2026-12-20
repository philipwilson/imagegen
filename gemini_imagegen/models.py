"""The model table: every per-model capability lives in MODEL_SPECS."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial

__all__ = [
    "ASPECT_RATIOS",
    "DEFAULT_MODEL",
    "EXTREME_ASPECT_RATIOS",
    "GEMINI3_ASPECT_RATIOS",
    "GEMINI_ASPECT_RATIOS",
    "IMAGE_SIZES",
    "MAX_INPUTS",
    "MODEL_SPECS",
    "TEMPERATURE_RANGE",
    "THINKING_LEVELS",
    "ModelSpec",
    "models_supporting",
]

GEMINI_ASPECT_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")
# Wide/tall panoramic ratios. Accepted by gemini-3.1-flash-image,
# gemini-3.1-flash-lite-image, gemini-nano-banana-2.1 and gemini-nano-banana-3;
# rejected (HTTP 400) by gemini-2.5-flash-image and gemini-3-pro-image as of
# October 2026.
EXTREME_ASPECT_RATIOS = ("1:4", "4:1", "1:8", "8:1")
GEMINI3_ASPECT_RATIOS = GEMINI_ASPECT_RATIOS + EXTREME_ASPECT_RATIOS

# Every model accepts a temperature in this range and this many inputs of any
# kind (reference images, PDFs, videos) per request.
TEMPERATURE_RANGE = (0.0, 2.0)
MAX_INPUTS = 14


@dataclass(frozen=True)
class ModelSpec:
    """Capabilities of one model alias; ImageRequest checks every option against it."""

    model_id: str
    description: str
    aspect_ratios: tuple[str, ...]
    image_sizes: tuple[str, ...] = ()  # the named sizes accepted; empty: none
    # Google's deprecation note; shown in help and warned about at run time.
    deprecated: str | None = None
    # Modalities requested per generate_content call. TEXT lets a model explain
    # a refusal, but some models misbehave when it is requested.
    response_modalities: tuple[str, ...] = ("TEXT", "IMAGE")
    thinking_levels: tuple[str, ...] = ()  # the levels accepted; empty: none
    supports_search: bool = False  # Google Search grounding
    supports_transparent: bool = False  # transparent (RGBA) output
    supports_svg: bool = False  # layered SVG output
    supports_custom_dimensions: bool = False  # WIDTHxHEIGHT as the image size
    supports_mask: bool = False  # binary mask editing
    supports_upscale: bool = False  # enlarging inputs unchanged
    supports_video: bool = False  # video inputs (file or YouTube URL)


# A Gemini 3 family model: what the family shares, which an entry overrides
# by field name where it differs.
_gemini3 = partial(
    ModelSpec,
    aspect_ratios=GEMINI3_ASPECT_RATIOS,
    image_sizes=("1K", "2K", "4K"),
    thinking_levels=("minimal", "high"),
    supports_search=True,
    supports_video=True,
)


MODEL_SPECS: dict[str, ModelSpec] = {
    # The original Nano Banana: no image sizes, panoramic ratios, thinking or search.
    "flash": ModelSpec(
        model_id="gemini-2.5-flash-image",
        description="Nano Banana - original model",
        aspect_ratios=GEMINI_ASPECT_RATIOS,
        deprecated="shutdown 2027-03-15, use flash-lite or nb21",
    ),
    "flash2": _gemini3(
        model_id="gemini-3.1-flash-image",
        description="Nano Banana 2",
        deprecated="since 2026-10-06, no shutdown date yet, use nb21 or nb3",
    ),
    "flash-lite": _gemini3(
        model_id="gemini-3.1-flash-lite-image",
        description="Nano Banana 2 Lite",
        supports_search=False,
    ),
    # Pro accepts image sizes and Google Search, but not panoramic ratios
    # (verified October 2026) or video inputs (verified December 2026).
    "pro": _gemini3(
        model_id="gemini-3-pro-image",
        description="Nano Banana Pro - higher quality",
        aspect_ratios=GEMINI_ASPECT_RATIOS,
        thinking_levels=("low", "high"),
        supports_video=False,
    ),
    # nb21 returns every image twice (same pixels, re-encoded) when TEXT is
    # also requested, so one request would save two files. Requesting IMAGE alone
    # yields exactly one part (verified October 2026).
    "nb21": _gemini3(
        model_id="gemini-nano-banana-2.1",
        description="Nano Banana 2.1",
        response_modalities=("IMAGE",),
        thinking_levels=("minimal", "medium", "high"),
    ),
    # Nano Banana 3 (released 2026-12-08, Gemini API paid tier only). Adds 8K
    # output, transparent backgrounds, layered SVG output and custom
    # WIDTHxHEIGHT dimensions, binary mask editing and upscaling. Unlike nb21
    # it returns a single image part when TEXT is also requested. Ratios,
    # sizes, thinking levels, search, temperature, transparency, SVG, custom
    # dimensions, mask editing, upscaling and video/PDF inputs were verified
    # against the Gemini API in December 2026.
    "nb3": _gemini3(
        model_id="gemini-nano-banana-3",
        description="Nano Banana 3 - latest, up to 8K",
        image_sizes=("1K", "2K", "4K", "8K"),
        thinking_levels=("minimal", "medium", "high"),
        supports_transparent=True,
        supports_svg=True,
        supports_custom_dimensions=True,
        supports_mask=True,
        supports_upscale=True,
    ),
}

DEFAULT_MODEL = "nb3"


def _union(values: Callable[[ModelSpec], Iterable[str]]) -> tuple[str, ...]:
    """Every value some model accepts, in first-seen order."""
    return tuple(dict.fromkeys(value for spec in MODEL_SPECS.values() for value in values(spec)))


ASPECT_RATIOS = _union(lambda spec: spec.aspect_ratios)
IMAGE_SIZES = _union(lambda spec: spec.image_sizes)
# Shallowest first. A level missing from this order fails at import.
_THINKING_ORDER = ("minimal", "low", "medium", "high")
THINKING_LEVELS = tuple(
    sorted(_union(lambda spec: spec.thinking_levels), key=_THINKING_ORDER.index)
)


def models_supporting(predicate: Callable[[ModelSpec], bool]) -> list[str]:
    """The aliases whose spec satisfies predicate(spec), in table order."""
    return [alias for alias, spec in MODEL_SPECS.items() if predicate(spec)]
