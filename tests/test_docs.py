"""Tests that the README matches the model table and the command line."""

import json
import re
import tomllib
from pathlib import Path

import pytest
from PIL import Image

import gemini_imagegen
from gemini_imagegen import cli, models
from tests.helpers import fake_client

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
PYTHON_EXAMPLES = re.findall(r"^```python\n(.*?)^```", README, re.DOTALL | re.MULTILINE)


def _capability_row(alias):
    """Return the model's expected row in the README's capability table."""
    spec = models.MODEL_SPECS[alias]
    flags = [
        spec.supports_panoramic,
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
    assert f"| `--model {alias}` | `{spec.model_id}` | {spec.name} |" in README


@pytest.mark.parametrize("alias", models.MODEL_SPECS)
def test_readme_states_every_models_capabilities(alias):
    assert _capability_row(alias) in README


def test_readme_names_the_default_model():
    assert f"`{models.DEFAULT_MODEL}` is the default" in README


def test_readme_documents_every_option():
    options = set(re.findall(r"--[a-z][a-z-]+", cli.build_parser().format_usage()))
    options -= {"--version"}
    assert len(options) > 10
    missing = [option for option in options if f"`{option}`" not in README]
    assert missing == []


def test_the_changelog_has_a_section_for_the_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(
        rf"^## {re.escape(project['version'])} \(\d{{4}}-\d\d-\d\d\)$", changelog, re.M
    )


@pytest.mark.parametrize("example", PYTHON_EXAMPLES, ids=lambda example: example.splitlines()[0])
def test_the_readmes_python_examples_run(example, tmp_path, monkeypatch, fake_api):
    """Run each example as written, with a fake client and the files that it names."""
    monkeypatch.chdir(tmp_path)
    fake_api()
    monkeypatch.setattr(gemini_imagegen, "create_client", lambda: fake_client()[0])
    Image.new("RGB", (8, 8), "blue").save("photo.jpg")
    Image.new("L", (8, 8), 255).save("sky.png")
    Path("talk.mp4").write_bytes(b"a video")
    Path("output").mkdir()
    Image.new("RGB", (8, 8), "red").save("output/gemini_20261219_123456_1.png")
    exec(compile(example, "README.md", "exec"), {})


def test_the_readme_shows_the_document_that_json_prints(tmp_path, monkeypatch, capsys, fake_api):
    (example,) = re.findall(r"^```json\n(.*?)^```", README, re.DOTALL | re.MULTILINE)
    monkeypatch.chdir(tmp_path)
    fake_api()
    assert cli.main(["--json", "--name", "boat", "A paper boat"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(example)


def test_the_readme_has_python_examples_to_run():
    assert len(PYTHON_EXAMPLES) >= 2
