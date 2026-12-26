"""Ground truth must stay out of the unsupervised stages."""

import ast

import pytest

from tests.conftest import REPO

PACKAGE = REPO / "src" / "deepfake_detection"
UNSUPERVISED = ("preprocessing", "datasets", "clustering", "models", "training", "inference")


@pytest.mark.parametrize("package", UNSUPERVISED)
def test_no_import_of_evaluation(package):
    files = list((PACKAGE / package).glob("*.py"))
    assert files
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{alias.name}" for alias in node.names]
            assert not any("evaluation" in name for name in names), path
