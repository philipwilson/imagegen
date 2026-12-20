"""The modules that hold the rules stay clear of the SDK, the network and each other's files."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import gemini_imagegen

PACKAGE = Path(gemini_imagegen.__file__).parent
# What each may import from this package, and from outside the standard
# library: only formats.py, for its encoders, imports anything from outside.
RULES: dict[str, tuple[set[str], set[str]]] = {
    "errors": ({"result"}, set()),
    "result": (set(), set()),
    "models": (set(), set()),
    "naming": ({"errors"}, set()),
    "inputs": ({"errors"}, set()),
    "formats": (set(), {"PIL"}),
    "request": ({"errors", "formats", "inputs", "models"}, set()),
}
# Reading, writing, the network and printing are for the other modules.
OFF_LIMITS = {"logging", "os", "shutil", "tempfile", "socket", "urllib", "http", "subprocess"}


def _imports(module):
    """(this package's modules, other top-level modules) that the module imports."""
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
    with pytest.raises(AttributeError, match="no attribute 'nothing_here'"):
        _ = gemini_imagegen.nothing_here
