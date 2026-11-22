from __future__ import annotations

import json

from apps import networks


def test_missing_directory_is_empty(tmp_path):
    assert networks.list_networks(tmp_path / "missing") == []


def test_sidecar_without_model_is_not_listed(tmp_path, network_sidecar):
    directory = tmp_path / "networks"
    directory.mkdir()
    (directory / "alpha.json").write_text(json.dumps(network_sidecar("alpha")))
    assert networks.list_networks(directory) == []


def test_model_without_sidecar_is_not_listed(tmp_path):
    directory = tmp_path / "networks"
    directory.mkdir()
    (directory / "alpha.onnx").write_bytes(b"bytes")
    assert networks.list_networks(directory) == []


def test_unknown_feature_spec_is_skipped(tmp_path, network_sidecar):
    directory = tmp_path / "networks"
    directory.mkdir()
    (directory / "alpha.onnx").write_bytes(b"bytes")
    (directory / "alpha.json").write_text(
        json.dumps(network_sidecar("alpha", feature_spec="other")),
    )
    assert networks.list_networks(directory) == []


def test_board_out_of_range_is_skipped(tmp_path, network_sidecar):
    directory = tmp_path / "networks"
    directory.mkdir()
    (directory / "alpha.onnx").write_bytes(b"bytes")
    (directory / "alpha.json").write_text(
        json.dumps(network_sidecar("alpha", board={"width": 4, "height": 10})),
    )
    assert networks.list_networks(directory) == []


def test_input_dimension_mismatch_is_skipped(tmp_path, network_sidecar):
    directory = tmp_path / "networks"
    directory.mkdir()
    (directory / "alpha.onnx").write_bytes(b"bytes")
    (directory / "alpha.json").write_text(
        json.dumps(network_sidecar("alpha", input_dim=12)),
    )
    assert networks.list_networks(directory) == []


def test_listing_derives_max_score_and_working(tmp_path, network_sidecar):
    directory = tmp_path / "networks"
    directory.mkdir()
    (directory / "alpha.onnx").write_bytes(b"bytes")
    (directory / "alpha.json").write_text(
        json.dumps(network_sidecar("alpha", stats={"runs": 50, "working": True})),
    )
    items = networks.list_networks(directory)
    assert len(items) == 1
    assert items[0]["max_score"] == 100
    assert items[0]["stats"]["working"] is True


def test_model_path_rejects_traversal(tmp_path):
    directory = tmp_path / "networks"
    directory.mkdir()
    (directory / "alpha.onnx").write_bytes(b"bytes")
    assert networks.model_file(directory, "../alpha") is None
    assert networks.model_file(directory, "alpha") == (directory / "alpha.onnx").resolve()


def test_get_network_unknown_is_none(tmp_path):
    assert networks.get_network(tmp_path, "nope") is None
