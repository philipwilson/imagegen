"""Tests that the modules holding rules do not depend on the SDK or do any I/O."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import gemini_imagegen

PACKAGE = Path(gemini_imagegen.__file__).parent
# What each module may import from this package, and from third parties.
RULES: dict[str, tuple[set[str], set[str]]] = {
    "errors": ({"result"}, set()),
    "result": (set(), set()),
    "answer": ({"result"}, set()),
    "jobs": ({"errors", "naming", "request", "result"}, set()),
    "models": (set(), set()),
    "naming": ({"errors"}, set()),
    "inputs": ({"errors"}, set()),
    "_images": (set(), {"PIL"}),
    "formats": ({"_images"}, {"PIL"}),
    "request": ({"errors", "formats", "inputs", "models"}, set()),
    "records": ({"inputs", "models", "request"}, set()),
    "old_records": ({"records"}, set()),
}
# Standard library modules for I/O and logging, which these modules may not import.
OFF_LIMITS = {"logging", "os", "shutil", "tempfile", "socket", "urllib", "http", "subprocess"}


def _imports(module):
    """Return (modules of this package, other top-level modules) that module imports."""
    own, others = set(), set()
    for node in ast.walk(ast.parse((PACKAGE / f"{module}.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level:
            own.add(node.module)
        elif isinstance(node, ast.ImportFrom):
            others.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Import):
            others.update(alias.name.split(".")[0] for alias in node.names)
    return own, others


@pytest.mark.parametrize("module", RULES)
def test_a_module_of_rules_imports_only_what_it_may(module):
    own, others = _imports(module)
    may_import, third_party = RULES[module]
    assert own <= may_import
    assert others - sys.stdlib_module_names <= third_party
    assert not others & OFF_LIMITS


@pytest.mark.parametrize(
    "command",
    [
        "import gemini_imagegen",
        "import gemini_imagegen.info",
        "from gemini_imagegen import ImageRequest, cli; cli.build_parser().format_help()",
    ],
)
def test_what_sends_nothing_does_not_load_the_sdk(command):
    check = f"import sys; {command}; sys.exit('google.genai' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", check], check=False).returncode == 0


def test_the_names_that_need_the_sdk_are_still_the_packages():
    for name in gemini_imagegen._NEEDS_THE_SDK:
        assert name in gemini_imagegen.__all__
        assert getattr(gemini_imagegen, name) is not None
    missing = "nothing_here"
    with pytest.raises(AttributeError, match="no attribute 'nothing_here'"):
        getattr(gemini_imagegen, missing)
    assert set(gemini_imagegen._NEEDS_THE_SDK) <= set(dir(gemini_imagegen))


def test_the_package_lists_the_names_it_has_not_loaded_yet():
    listed = "import gemini_imagegen as g; names = dir(g)"
    check = f"import sys; {listed}; sys.exit(not set(g._NEEDS_THE_SDK) <= set(names))"
    assert subprocess.run([sys.executable, "-c", check], check=False).returncode == 0


def test_a_type_checker_is_not_told_the_package_has_every_name(tmp_path):
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        "import gemini_imagegen as gg\nprint(gg.DEFAULT_MODLE)\nprint(gg.generate)\n",
        encoding="utf-8",
    )
    checked = subprocess.run(
        [sys.executable, "-m", "mypy", "--no-incremental", str(consumer)],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert 'has no attribute "DEFAULT_MODLE"' in checked.stdout
    assert checked.stdout.count("error:") == 1
