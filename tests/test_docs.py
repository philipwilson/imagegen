"""The README keeps up with the model table and the command line."""

from pathlib import Path

import pytest

from gemini_imagegen import cli, models

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


def _capability_row(alias):
    """The model's row of the README's capability table, as MODEL_SPECS has it."""
    spec = models.MODEL_SPECS[alias]
    flags = [
        set(models.PANORAMIC_ASPECT_RATIOS) <= set(spec.aspect_ratios),
        spec.supports_search,
        spec.supports_video,
        spec.supports_transparent,
        spec.supports_svg,
        spec.supports_custom_dimensions,
        spec.supports_mask,
        spec.supports_upscale,
    ]
    cells = [
        f"`{alias}`",
        ", ".join(spec.image_sizes),
        ", ".join(spec.thinking_levels),
        *("yes" if flag else "no" for flag in flags),
    ]
    return f"| {' | '.join(cells)} |"


@pytest.mark.parametrize("alias", models.MODEL_SPECS)
def test_readme_lists_every_model_as_the_table_describes_it(alias):
    spec = models.MODEL_SPECS[alias]
    assert f"| `--model {alias}` | `{spec.model_id}` | {spec.description} |" in README


@pytest.mark.parametrize("alias", models.MODEL_SPECS)
def test_readme_states_every_models_capabilities(alias):
    assert _capability_row(alias) in README


def test_readme_names_the_default_model():
    assert f"`{models.DEFAULT_MODEL}` is the default" in README


def test_readme_documents_every_option():
    options = [
        option
        for action in cli._build_parser()._actions
        for option in action.option_strings
        if option.startswith("--") and option not in ("--help", "--version")
    ]
    assert options
    missing = [option for option in options if f"`{option}`" not in README]
    assert missing == []
