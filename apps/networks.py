from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

FORMAT = "snake-network/1"
FEATURE_SPEC = "snake-rel-v1"
FEATURE_DIM = 24
MIN_BOARD = 5
MAX_BOARD = 200
MAX_SIDECAR_BYTES = 64 * 1024

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")


def valid_id(value: str) -> bool:
    """Reject ids that could escape the networks directory."""
    return bool(_ID.fullmatch(value)) and ".." not in value


def _board(payload: dict[str, Any]) -> dict[str, int]:
    board = payload.get("board")
    if not isinstance(board, dict):
        raise ValueError("board is required")
    try:
        width = int(board.get("width"))
        height = int(board.get("height"))
    except (TypeError, ValueError) as exc:
        raise ValueError("board width and height must be integers") from exc
    if not (MIN_BOARD <= width <= MAX_BOARD and MIN_BOARD <= height <= MAX_BOARD):
        raise ValueError(f"board must be {MIN_BOARD}-{MAX_BOARD} cells per side")
    return {"width": width, "height": height}


def _read_sidecar(path: Path, network_id: str) -> dict[str, Any]:
    if path.stat().st_size > MAX_SIDECAR_BYTES:
        raise ValueError("sidecar is too large")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("sidecar is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("sidecar must be an object")
    if payload.get("format") != FORMAT:
        raise ValueError("unknown sidecar format")
    if payload.get("feature_spec") != FEATURE_SPEC:
        raise ValueError("unknown feature spec")
    if int(payload.get("input_dim", FEATURE_DIM)) != FEATURE_DIM:
        raise ValueError("input dimension does not match the feature spec")
    if int(payload.get("output_dim", 1)) != 1:
        raise ValueError("only one score per direction is supported")
    if str(payload.get("output_mode", "score")) != "score":
        raise ValueError("only score output mode is supported")

    board = _board(payload)
    stats = payload.get("stats")
    if not isinstance(stats, dict):
        stats = {}
    stats["working"] = bool(stats.get("working", False))

    payload["id"] = network_id
    payload["name"] = str(payload.get("name") or network_id)
    payload["board"] = board
    payload["max_score"] = board["width"] * board["height"]
    payload["stats"] = stats
    return payload


def list_networks(directory: Path) -> list[dict[str, Any]]:
    """Read every servable network from disk; never cached between calls."""
    if not directory.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for model in directory.glob("*.onnx"):
        network_id = model.stem
        if not valid_id(network_id):
            continue
        sidecar = directory / f"{network_id}.json"
        if not sidecar.is_file():
            continue
        try:
            network = _read_sidecar(sidecar, network_id)
        except (OSError, TypeError, ValueError):
            continue
        network["model_url"] = f"/api/networks/{network_id}/model"
        found.append(network)
    found.sort(key=lambda item: (str(item.get("created_at") or ""), item["id"]), reverse=True)
    return found


def get_network(directory: Path, network_id: str) -> dict[str, Any] | None:
    if not valid_id(network_id):
        return None
    if not (directory / f"{network_id}.onnx").is_file():
        return None
    sidecar = directory / f"{network_id}.json"
    if not sidecar.is_file():
        return None
    try:
        network = _read_sidecar(sidecar, network_id)
    except (OSError, TypeError, ValueError):
        return None
    network["model_url"] = f"/api/networks/{network_id}/model"
    return network


def model_file(directory: Path, network_id: str) -> Path | None:
    """Resolve a model path and refuse anything outside the networks directory."""
    if not valid_id(network_id):
        return None
    try:
        root = directory.resolve()
    except OSError:
        return None
    path = (root / f"{network_id}.onnx").resolve()
    if path.parent != root or not path.is_file():
        return None
    return path


def etag(path: Path) -> str:
    stat = path.stat()
    return f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
