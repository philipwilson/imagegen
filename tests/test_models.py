"""The model table."""

from gemini_imagegen import models


def test_nb3_spec():
    spec = models.MODEL_SPECS["nb3"]
    assert spec.model_id == "gemini-nano-banana-3"
    assert spec.image_sizes == ("1K", "2K", "4K", "8K")
    assert spec.aspect_ratios == models.GEMINI3_ASPECT_RATIOS
    assert spec.thinking_levels == ("minimal", "medium", "high")
    assert spec.supports_search
    assert spec.deprecated is None
    assert "8K" in models.IMAGE_SIZES


def test_video_capability_per_model():
    assert models.models_supporting(lambda s: s.supports_video) == [
        "flash2",
        "flash-lite",
        "nb21",
        "nb3",
    ]
