import os
import sys
import tempfile
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "training"))

os.environ.setdefault("DEPLOYMENT_TYPE", "debug")
_NETWORKS = Path(tempfile.mkdtemp(prefix="snake-networks-"))
os.environ["NETWORKS_DIR"] = str(_NETWORKS)

from fastapi.testclient import TestClient  # noqa: E402

from apps import create_app  # noqa: E402

APP = create_app()


def _network_sidecar(network_id: str = "alpha", **overrides):
    payload = {
        "format": "snake-network/1",
        "id": network_id,
        "name": network_id.title(),
        "created_at": "2026-11-22T00:00:00+00:00",
        "board": {"width": 10, "height": 10},
        "feature_spec": "snake-rel-v1",
        "input_dim": 24,
        "output_dim": 1,
        "output_mode": "score",
        "architecture": {"summary": "MLP 24 -> 64 -> 1", "parameters": 1741},
        "training": {"algorithm": "imitation", "loss": "bce_with_logits"},
        "stats": {
            "runs": 50,
            "successes": 48,
            "success_rate": 0.96,
            "working": True,
            "avg_length": 92.5,
            "avg_steps": 640.2,
            "avg_time_to_max_score_s": 1.25,
            "avg_step_ms": 2.1,
            "max_score": 100,
            "eval_seed": 12345,
        },
        "source": "class ScoringMLP: ...",
    }
    payload.update(overrides)
    return payload


@pytest.fixture(scope="session")
def networks_dir() -> Path:
    return _NETWORKS


@pytest.fixture(autouse=True)
def _clean_networks() -> None:
    _NETWORKS.mkdir(parents=True, exist_ok=True)
    for path in _NETWORKS.iterdir():
        if path.is_file():
            path.unlink()
    yield


@pytest.fixture()
def network_sidecar():
    return _network_sidecar


@pytest.fixture()
def client():
    with TestClient(APP) as test_client:
        yield test_client


@pytest.fixture()
def write_network(networks_dir: Path, network_sidecar):
    def _write(network_id: str = "alpha", **overrides) -> Path:
        import json

        (networks_dir / f"{network_id}.onnx").write_bytes(b"onnx-bytes")
        (networks_dir / f"{network_id}.json").write_text(
            json.dumps(network_sidecar(network_id, **overrides)),
            encoding="utf-8",
        )
        return networks_dir / f"{network_id}.onnx"

    return _write
