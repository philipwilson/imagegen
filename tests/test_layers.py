"""The modules that hold the rules stay clear of the SDK, the network and each other's files."""

import ast
from pathlib import Path

import pytest

import gemini_imagegen

PACKAGE = Path(gemini_imagegen.__file__).parent
# What each may import from this package; none of them may import the SDK.
RULES = {
    "errors": {"result"},
    "result": set(),
    "models": set(),
    "inputs": {"errors"},
    "formats": {"_images"},
    "request": {"errors", "formats", "inputs", "models"},
}


def _imports(module):
    """(this package's modules, other packages) that the module imports."""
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
    assert own <= RULES[module]
    assert "google" not in others
