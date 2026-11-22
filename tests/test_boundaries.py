"""The web image ships no trainer package.

`apps/` must never import `trainer`: that package pulls in torch, which is deliberately
absent from the web image, so any such import is a 500 at runtime and invisible to tests
that run in the development venv. This test enforces the boundary statically.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_PACKAGES = ("apps", "shared")


def _modules() -> list[Path]:
    files: list[Path] = []
    for package in WEB_PACKAGES:
        files.extend(sorted((ROOT / package).rglob("*.py")))
    return files


def test_web_packages_never_import_the_trainer() -> None:
    offenders: list[str] = []
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if name == "trainer" or name.startswith("trainer."):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} -> {name}")
    assert not offenders, (
        "apps/ and shared/ must not import the trainer package (torch is not in the "
        "web image): " + "; ".join(offenders)
    )


def test_artifact_paths_are_shared() -> None:
    """Both processes must agree on where weights live."""
    from shared.artifacts import state_path_for

    assert state_path_for(Path("/data/models/1/training/model.onnx")).name == (
        "model.state.pt"
    )
