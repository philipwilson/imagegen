"""Reads the text that versions 0.1 and 0.2 stored in a PNG, instead of a record.

It has an entry for each option that was set. Nothing is written in this form any more.
"""

from collections.abc import Mapping

from .records import Record, alias_of

__all__ = ["record_of_text"]

# How the model's id starts. Nothing else tells this text from that of another program,
# some of which store a prompt under the same key. Version 0.1 also had Imagen models.
_MODEL_ID_PREFIXES = ("gemini-", "imagen-")
_PLAIN = ("prompt", "aspect_ratio", "image_size", "thinking_level")
# The options that are flags, with the key and the value that mean True.
_FLAGS = {
    "google_search": ("google_search", "true"),
    "transparent": ("background", "transparent"),
    "svg": ("svg_preview", "true"),
    "upscale": ("upscale", "true"),
}
_KEYS = (
    "prompt",
    "model",
    *_PLAIN[1:],
    "temperature",
    *(key for key, _ in _FLAGS.values()),
    "mask_edit",
)


def record_of_text(text: Mapping[str, str]) -> Record | None:
    """Return the record that a PNG's text amounts to, or None if no release wrote it.

    An option that the text does not name had its default value. The text says that there
    was a mask or an upscale, but not which files they used.
    """
    if not text.get("model", "").startswith(_MODEL_ID_PREFIXES):
        return None
    # No release wrote this key. The text beside it can mean more than is read here, such
    # as that there were inputs, and a request without them would be another one.
    if "record_version" in text:
        return None
    options: dict[str, object] = {name: text.get(name) for name in _PLAIN}
    options["prompt"] = text.get("prompt", "")
    options["model"] = alias_of(text["model"])
    options["temperature"] = _number_or_text(text["temperature"]) if "temperature" in text else None
    options |= {option: text.get(key) == word for option, (key, word) in _FLAGS.items()}
    if "mask_edit" in text:
        withheld: tuple[str, ...] = ("inputs", "mask")
    else:
        withheld = ("inputs",) if "upscale" in text else ()
    return Record({key: text[key] for key in _KEYS if key in text}, options, withheld)


def _number_or_text(text: str) -> float | str:
    """Return text as a number, or unchanged if it is not one, for ImageRequest to reject."""
    try:
        return float(text)
    except ValueError:
        return text
