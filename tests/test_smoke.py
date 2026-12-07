"""Basic package import and blinding-boundary sanity checks."""

import ast
from pathlib import Path

import axiom


def test_package_version() -> None:
    assert axiom.__version__ == "0.1.0"


def test_planner_and_agents_never_import_faults() -> None:
    """Enforce the static blinding boundary: planner/ and agents/ must never import axiom.faults."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "axiom"
    for restricted_pkg in ("planner", "agents"):
        pkg_dir = src_root / restricted_pkg
        for py_file in pkg_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("axiom.faults"), (
                            f"Blinding violation in {py_file}: imports {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    assert not module.startswith("axiom.faults"), (
                        f"Blinding violation in {py_file}: imports from {module}"
                    )
