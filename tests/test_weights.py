"""Weights must survive: export ships what was trained, and state round-trips.

These tests exist because the first cut of the worker trained a module and then exported a
freshly initialised one, so training had no effect on the artifact at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from shared.graph import default_graph, simple_hidden
from trainer.export import export, load_state, save_state, state_path_for
from trainer.to_torch import build


def probe(width: int = 20, height: int = 20, extras: int = 10):
    """Inputs for one graph, at the widths that graph declares.

    The extras width is a property of the graph - one number per ticked field - so a literal
    ten here would test the test rather than the export.
    """
    torch_probe = {
        "board.self": torch.zeros(1, height, width),
        "board.enemy": torch.zeros(1, height, width),
        "board.food": torch.zeros(1, height, width),
        "extras": torch.zeros(extras),
    }
    onnx_probe = {
        "self": np.zeros((1, height, width), np.float32),
        "enemy": np.zeros((1, height, width), np.float32),
        "food": np.zeros((1, height, width), np.float32),
        "extras": np.zeros((extras,), np.float32),
    }
    return torch_probe, onnx_probe


def _trained(width: int = 20, height: int = 20):
    module, _, names = build(default_graph(), width, height)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.4)
    return module, names


def test_export_ships_the_module_it_is_given(tmp_path: Path):
    module, names = _trained()
    target = tmp_path / "model.onnx"
    export(module, names, 20, 20, target)

    torch_probe, onnx_probe = probe(extras=module.extras_width)
    with torch.no_grad():
        expected = module(*[torch_probe[name] for name in names]).numpy().ravel()
    actual = ort.InferenceSession(str(target)).run(None, onnx_probe)[0].ravel()

    # Relative, not absolute: two runtimes pick different accumulation orders and ONNX Runtime
    # may fold constants per session, so the last float32 digits differ. `atol=1e-6` alone
    # failed on a value of -5.09 that agreed to 1e-7 relative - noise, read as a mismatch. A
    # re-initialised export is wrong by whole units, so this still catches the real thing.
    assert np.allclose(expected, actual, rtol=1e-4, atol=1e-4), (
        "the exported graph does not match the trained module - export is "
        "re-initialising instead of serialising"
    )


def test_state_round_trip_restores_behaviour(tmp_path: Path):
    module, names = _trained()
    target = tmp_path / "model.onnx"
    save_state(module, target)
    assert state_path_for(target).is_file()

    torch_probe, _ = probe(extras=module.extras_width)
    with torch.no_grad():
        expected = module(*[torch_probe[name] for name in names]).numpy().ravel()

    fresh, _, fresh_names = build(default_graph(), 20, 20)
    report = load_state(fresh, target)
    assert report["restored"] == len(module.state_dict())
    assert report["resized"] == 0

    with torch.no_grad():
        restored = fresh(*[torch_probe[name] for name in fresh_names]).numpy().ravel()
    assert np.allclose(expected, restored, atol=1e-6)


def test_inserting_an_activation_keeps_every_weight(tmp_path: Path):
    """The reported case: a ReLU added after training must not discard the model."""
    module, _ = _trained()
    target = tmp_path / "model.onnx"
    save_state(module, target)
    before = {key: value.clone() for key, value in module.state_dict().items()}

    edited = json.loads(json.dumps(default_graph()))
    edited["nodes"].append({"id": "added", "kind": "relu", "config": {}})
    edited["edges"] = [
        edge for edge in edited["edges"] if not (edge["from"] == "conv" and edge["to"] == "act")
    ]
    edited["edges"] += [
        {"from": "conv", "to": "added"},
        {"from": "added", "to": "act"},
    ]

    rebuilt, _, _ = build(edited, 20, 20)
    report = load_state(rebuilt, target)

    assert report["restored"] == len(before)
    assert report["resized"] == 0
    assert report["missing"] == 0
    for key, value in before.items():
        assert torch.equal(value, rebuilt.state_dict()[key]), key


def test_resizing_a_layer_keeps_the_overlapping_block(tmp_path: Path):
    module, _ = _trained()
    target = tmp_path / "model.onnx"
    save_state(module, target)
    old_dense = module.state_dict()["ops.extras_dense.weight"].clone()
    old_head = module.state_dict()["ops.head.weight"].clone()

    edited = json.loads(json.dumps(default_graph()))
    for node in edited["nodes"]:
        if node["id"] == "extras_dense":
            node["config"]["units"] = 128

    rebuilt, _, _ = build(edited, 20, 20)
    report = load_state(rebuilt, target)
    state = rebuilt.state_dict()

    assert report["resized"] >= 1
    assert torch.equal(old_dense, state["ops.extras_dense.weight"][:32])
    # The concat feeding head widened from 96 to 192; its old columns survive.
    assert torch.equal(old_head, state["ops.head.weight"][:, :96])


def test_missing_state_is_a_clean_first_run(tmp_path: Path):
    module, _, _ = build(simple_hidden(20, 20), 20, 20)
    report = load_state(module, tmp_path / "absent.onnx")
    assert report["restored"] == 0
    assert report["source"] is None


def test_compile_restores_rather_than_reinitialising(tmp_path: Path):
    """A recompile after an edit must not throw the weights away."""
    module, names = _trained()
    target = tmp_path / "training" / "model.onnx"
    save_state(module, target)
    torch_probe, onnx_probe = probe(extras=module.extras_width)
    with torch.no_grad():
        expected = module(*[torch_probe[name] for name in names]).numpy().ravel()

    rebuilt, _, rebuilt_names = build(default_graph(), 20, 20)
    load_state(rebuilt, target)
    export(rebuilt, rebuilt_names, 20, 20, target)

    actual = ort.InferenceSession(str(target)).run(None, onnx_probe)[0].ravel()
    assert np.allclose(expected, actual, atol=1e-6)
