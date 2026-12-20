"""The model table: every per-model capability lives in MODEL_SPECS."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "ASPECT_RATIOS",
    "DEFAULT_MODEL",
    "IMAGE_SIZES",
    "MODEL_SPECS",
    "PANORAMIC_ASPECT_RATIOS",
    "STANDARD_ASPECT_RATIOS",
    "TEMPERATURE_RANGE",
    "THINKING_LEVELS",
    "ModelSpec",
    "models_supporting",
]

STANDARD_ASPECT_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")
# Wide and tall panoramic ratios. Accepted by gemini-3.1-flash-lite-image,
# gemini-nano-banana-2.1 and gemini-nano-banana-3; rejected (HTTP 400) by
# gemini-3-pro-image as of October 2026.
PANORAMIC_ASPECT_RATIOS = ("1:4", "4:1", "1:8", "8:1")

# Every model accepts a temperature in this range; flash-lite and nb3 answered
# HTTP 400 just outside either end (verified December 2026).
TEMPERATURE_RANGE = (0.0, 2.0)


@dataclass(frozen=True)
class ModelSpec:
    """Capabilities of one model alias; ImageRequest checks every option against it."""

    model_id: str
    name: str  # what Google calls the model
    aspect_ratios: tuple[str, ...]
    image_sizes: tuple[str, ...]  # the named sizes accepted
    thinking_levels: tuple[str, ...]
    # Modalities requested per generate_content call. TEXT lets a model explain
    # a refusal, but some models misbehave when it is requested.
    response_modalities: tuple[str, ...] = ("TEXT", "IMAGE")
    supports_search: bool = False  # Google Search grounding
    supports_transparent: bool = False  # transparent (RGBA) output
    supports_svg: bool = False  # layered SVG output
    supports_custom_dimensions: bool = False  # WIDTHxHEIGHT as the image size
    supports_mask: bool = False  # binary mask editing
    supports_upscale: bool = False  # enlarging inputs unchanged
    supports_video: bool = False  # video inputs (file or YouTube URL)

    @property
    def supports_panoramic(self) -> bool:
        """Whether the model accepts the panoramic aspect ratios."""
        return set(PANORAMIC_ASPECT_RATIOS) <= set(self.aspect_ratios)


_ALL_ASPECT_RATIOS = STANDARD_ASPECT_RATIOS + PANORAMIC_ASPECT_RATIOS
_SIZES_TO_4K = ("1K", "2K", "4K")

# Each entry states everything its model can do; a capability it leaves out is
# one the model lacks. Read-only: the checks and the command line's help are
# both derived from it at import.
MODEL_SPECS: Mapping[str, ModelSpec] = MappingProxyType(
    {
        "flash-lite": ModelSpec(
            model_id="gemini-3.1-flash-lite-image",
            name="Nano Banana 2 Lite",
            aspect_ratios=_ALL_ASPECT_RATIOS,
            image_sizes=_SIZES_TO_4K,
            thinking_levels=("minimal", "high"),
            supports_video=True,
        ),
        # Pro accepts image sizes and Google Search, but not panoramic ratios
        # (verified October 2026) or video inputs (verified December 2026).
        "pro": ModelSpec(
            model_id="gemini-3-pro-image",
            name="Nano Banana Pro",
            aspect_ratios=STANDARD_ASPECT_RATIOS,
            image_sizes=_SIZES_TO_4K,
            thinking_levels=("low", "high"),
            supports_search=True,
        ),
        # nb21 returns every image twice (same pixels, re-encoded) when TEXT is
        # also requested, so one request would save two files. Requesting IMAGE
        # alone yields exactly one part (verified October 2026).
        "nb21": ModelSpec(
            model_id="gemini-nano-banana-2.1",
            name="Nano Banana 2.1",
            aspect_ratios=_ALL_ASPECT_RATIOS,
            image_sizes=_SIZES_TO_4K,
            thinking_levels=("minimal", "medium", "high"),
            response_modalities=("IMAGE",),
            supports_search=True,
            supports_video=True,
        ),
        # Nano Banana 3 (released 2026-12-08, Gemini API paid tier only). Adds
        # 8K output, transparent backgrounds, layered SVG output and custom
        # WIDTHxHEIGHT dimensions, binary mask editing and upscaling. Unlike
        # nb21 it returns a single image part when TEXT is also requested.
        # Ratios, sizes, thinking levels, search, temperature, transparency,
        # SVG, custom dimensions, mask editing, upscaling and video/PDF inputs
        # were verified against the Gemini API in December 2026.
        "nb3": ModelSpec(
            model_id="gemini-nano-banana-3",
            name="Nano Banana 3",
            aspect_ratios=_ALL_ASPECT_RATIOS,
            image_sizes=(*_SIZES_TO_4K, "8K"),
            thinking_levels=("minimal", "medium", "high"),
            supports_search=True,
            supports_video=True,
            supports_transparent=True,
            supports_svg=True,
            supports_custom_dimensions=True,
            supports_mask=True,
            supports_upscale=True,
        ),
    }
)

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
