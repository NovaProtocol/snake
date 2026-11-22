from __future__ import annotations

from pathlib import Path


def state_path_for(artifact: Path) -> Path:
    """Where a compiled artifact's weight state lives.

    Shared so the web process can locate and copy weights during promotion without
    importing the trainer package, which carries torch and is not in the web image.
    """
    return artifact.with_suffix(".state.pt")
