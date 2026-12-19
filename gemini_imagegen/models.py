"""The model table: every per-model capability lives in MODEL_SPECS."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

GEMINI_ASPECT_RATIOS = ('1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9')
# Wide/tall panoramic ratios. Accepted by gemini-3.1-flash-image,
# gemini-3.1-flash-lite-image, gemini-nano-banana-2.1 and gemini-nano-banana-3;
# rejected (HTTP 400) by gemini-2.5-flash-image and gemini-3-pro-image as of
# October 2026.
EXTREME_ASPECT_RATIOS = ('1:4', '4:1', '1:8', '8:1')
GEMINI3_ASPECT_RATIOS = GEMINI_ASPECT_RATIOS + EXTREME_ASPECT_RATIOS

TEMPERATURE_RANGE = (0.0, 2.0)
MAX_REFERENCE_IMAGES = 14


@dataclass(frozen=True)
class ModelSpec:
    """Capabilities of one model alias; ImageRequest checks every option against it."""

    model_id: str
    description: str
    aspect_ratios: tuple[str, ...]
    image_sizes: tuple[str, ...] = ()     # empty: --image-size not accepted
    max_reference_images: int = MAX_REFERENCE_IMAGES   # 0: reference images not accepted
    supports_temperature: bool = True
    # Google's deprecation note; shown in help and warned about at run time.
    deprecated: str | None = None
    # Modalities requested per generate_content call. TEXT lets a model explain
    # a refusal, but some models misbehave when it is requested.
    response_modalities: tuple[str, ...] = ('TEXT', 'IMAGE')
    thinking_levels: tuple[str, ...] = ()  # empty: --thinking not accepted
    supports_search: bool = False          # True: --search (Google Search grounding) accepted
    supports_transparent: bool = False     # True: --transparent (RGBA output) accepted
    supports_svg: bool = False             # True: --svg (layered SVG output) accepted
    supports_custom_dimensions: bool = False  # True: custom WIDTHxHEIGHT --image-size accepted
    supports_mask: bool = False            # True: --mask (binary mask editing) accepted
    supports_upscale: bool = False         # True: --upscale (enlarge inputs unchanged) accepted
    supports_video: bool = False           # True: video inputs (file or YouTube URL) accepted


# What the Gemini 3 image family shares; an entry overrides only what differs.
_GEMINI3_DEFAULTS: dict[str, Any] = {
    'aspect_ratios': GEMINI3_ASPECT_RATIOS,
    'image_sizes': ('1K', '2K', '4K'),
    'thinking_levels': ('minimal', 'high'),
    'supports_search': True,
    'supports_video': True,
}


def _gemini3(model_id: str, description: str, **overrides: Any) -> ModelSpec:
    """A Gemini 3 family model: the shared capabilities, with overrides by field name."""
    return ModelSpec(model_id, description, **{**_GEMINI3_DEFAULTS, **overrides})


MODEL_SPECS: dict[str, ModelSpec] = {
    # The original Nano Banana: no --image-size, panoramic ratios, thinking or search.
    'flash': ModelSpec(
        model_id='gemini-2.5-flash-image',
        description='Nano Banana - original model',
        aspect_ratios=GEMINI_ASPECT_RATIOS,
        deprecated='shutdown 2027-03-15, use flash-lite or nb21',
    ),
    'flash2': _gemini3('gemini-3.1-flash-image', 'Nano Banana 2',
                       deprecated='since 2026-10-06, no shutdown date yet, use nb21 or nb3'),
    'flash-lite': _gemini3('gemini-3.1-flash-lite-image', 'Nano Banana 2 Lite',
                           supports_search=False),
    # Pro accepts --image-size and Google Search, but not panoramic ratios or
    # video inputs (verified against the API).
    'pro': _gemini3('gemini-3-pro-image', 'Nano Banana Pro - higher quality',
                    aspect_ratios=GEMINI_ASPECT_RATIOS,
                    thinking_levels=('low', 'high'),
                    supports_video=False),
    # nb21 returns every image twice (same pixels, re-encoded) when TEXT is
    # also requested, so -n 1 would save two files. Requesting IMAGE alone
    # yields exactly one part (verified October 2026).
    'nb21': _gemini3('gemini-nano-banana-2.1', 'Nano Banana 2.1',
                     response_modalities=('IMAGE',),
                     thinking_levels=('minimal', 'medium', 'high')),
    # Nano Banana 3 (released 2026-12-08, Gemini API paid tier only). Adds 8K
    # output, transparent backgrounds, layered SVG output and custom
    # WIDTHxHEIGHT dimensions, binary mask editing and upscaling. Unlike nb21
    # it returns a single image part when TEXT is also requested. Ratios,
    # sizes, thinking levels, search, temperature, transparency, SVG, custom
    # dimensions, mask editing, upscaling and video/PDF inputs were verified
    # against the Gemini API in December 2026.
    'nb3': _gemini3('gemini-nano-banana-3', 'Nano Banana 3 - latest, up to 8K',
                    image_sizes=('1K', '2K', '4K', '8K'),
                    thinking_levels=('minimal', 'medium', 'high'),
                    supports_transparent=True,
                    supports_svg=True,
                    supports_custom_dimensions=True,
                    supports_mask=True,
                    supports_upscale=True),
}

DEFAULT_MODEL = 'nb3'

# Alias -> model ID, kept for callers that only need the mapping.
MODELS = {alias: spec.model_id for alias, spec in MODEL_SPECS.items()}


def _union(attr: str) -> list[str]:
    """Ordered union of a tuple-valued spec attribute across all models."""
    seen: dict[str, None] = {}
    for spec in MODEL_SPECS.values():
        for value in getattr(spec, attr):
            seen.setdefault(value, None)
    return list(seen)


ASPECT_RATIOS = _union('aspect_ratios')   # every ratio some model accepts
IMAGE_SIZES = _union('image_sizes')       # every size some model accepts
_THINKING_ORDER = ('minimal', 'low', 'medium', 'high')
_thinking_union = _union('thinking_levels')
THINKING_LEVELS = [
    *(lvl for lvl in _THINKING_ORDER if lvl in _thinking_union),
    *(lvl for lvl in _thinking_union if lvl not in _THINKING_ORDER),
]


def models_supporting(predicate: Callable[[ModelSpec], bool]) -> list[str]:
    """Aliases whose spec satisfies predicate(spec). Used to build CLI help."""
    return [alias for alias, spec in MODEL_SPECS.items() if predicate(spec)]
