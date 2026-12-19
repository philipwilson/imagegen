"""The README keeps up with the model table and the command line."""

from pathlib import Path

import pytest

from gemini_imagegen import cli, models

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("alias", models.MODEL_SPECS)
def test_readme_lists_every_model(alias):
    spec = models.MODEL_SPECS[alias]
    assert f"| `--model {alias}` | `{spec.model_id}` |" in README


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
