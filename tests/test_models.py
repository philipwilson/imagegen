"""The model table: what must hold for every entry."""

import pytest
from google.genai import types

from gemini_imagegen import models


def test_default_model_is_in_the_table():
    assert models.DEFAULT_MODEL in models.MODEL_SPECS


@pytest.mark.parametrize("alias", models.MODEL_SPECS)
def test_every_thinking_level_is_one_the_sdk_knows(alias):
    # core looks each level up by name in the SDK's enum.
    for level in models.MODEL_SPECS[alias].thinking_levels:
        assert level.upper() in types.ThinkingLevel.__members__


def test_thinking_levels_are_listed_shallowest_first():
    assert models.THINKING_LEVELS == ("minimal", "low", "medium", "high")


def test_unions_cover_every_model():
    for spec in models.MODEL_SPECS.values():
        assert set(spec.aspect_ratios) <= set(models.ASPECT_RATIOS)
        assert set(spec.image_sizes) <= set(models.IMAGE_SIZES)


def test_models_supporting_filters_by_capability():
    assert models.models_supporting(lambda s: s.supports_video) == [
        "flash2",
        "flash-lite",
        "nb21",
        "nb3",
    ]
