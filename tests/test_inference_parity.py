"""jax-js inference must reproduce the server's numbers exactly.

Inference now runs in the browser on jax-js. The server still has one model path — the
promotion benchmark through ONNX Runtime — so the two have to agree, or a model would be
measured on one set of weights and played on another.

This pins the whole chain: the same weights loaded into torch, exported to ONNX, and run
through the browser's TypeScript forward pass. Any operator that drifts (a concat axis, a
pool convention, a Linear layout) will show up here long before it reaches a match.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
FRONTEND = BASE / "frontend"

HARNESS = """
import { readFileSync } from "node:fs";
import { loadModel } from "../src/train/jaxInference.ts";
import { forward, toTree, npFromPlane } from "../src/train/jaxGraph.ts";

const payload = JSON.parse(readFileSync(process.argv[2], "utf8"));
const tensors = payload.tensors.map((t) => ({ ...t, data: new Float32Array(t.data) }));
const model = loadModel(payload.graph, tensors, payload.board.width, payload.board.height);

const W = payload.board.width, H = payload.board.height;
const plane = new Float32Array(W * H);
plane[Math.floor(H / 2) * W + Math.floor(W / 2)] = 1;

// forward() consumes its inputs, so build a fresh set for each call.
const fresh = () => new Map([
  [model.wired.get("board.self"), npFromPlane(plane, [1, H, W])],
  [model.wired.get("board.enemy"), npFromPlane(new Float32Array(W * H), [1, H, W])],
  [model.wired.get("board.food"), npFromPlane(new Float32Array(W * H), [1, H, W])],
  [model.wired.get("extras"), npFromPlane(new Float32Array(10), [10])],
]);

const out = forward(model.graph, model.shapes, toTree(model.params, model.specs), fresh(), model.order);
const vals = [];
const walk = (n) => { if (typeof n === "number") { vals.push(n); return; } for (const c of n) walk(c); };
walk(out.js());
console.log(JSON.stringify(vals));
"""


def _reference(graph, width: int, height: int):
    """Build the module, export it, and return ONNX scores plus the tensors used."""
    import numpy as np
    import onnxruntime as ort
    import torch

    from shared.artifacts import state_path_for
    from trainer.export import export, save_state
    from trainer.to_torch import build

    module, _, names = build(graph, width, height)
    module.eval()

    directory = Path(tempfile.mkdtemp())
    target = directory / "model.onnx"
    export(module, names, width, height, target)
    # `export` writes only the ONNX graph; the tensors the client loads come from the
    # state file beside it, so it has to exist for this comparison to mean anything.
    save_state(module, target)

    plane = np.zeros((1, height, width), dtype=np.float32)
    plane[0, height // 2, width // 2] = 1.0
    feeds = {
        "self": plane,
        "enemy": np.zeros((1, height, width), np.float32),
        "food": np.zeros((1, height, width), np.float32),
        "extras": np.zeros(10, np.float32),
    }
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    scores = np.ravel(session.run(["scores"], feeds)[0])

    state = torch.load(state_path_for(target), map_location="cpu", weights_only=False)
    tensors = [
        {"name": name, "shape": list(value.shape), "data": value.flatten().tolist()}
        for name, value in state["state_dict"].items()
    ]
    return [float(v) for v in scores], tensors


def _client_scores(graph, tensors, width: int, height: int):
    script = FRONTEND / "tests" / "_inference_parity.ts"
    payload_file = Path(tempfile.mkdtemp()) / "payload.json"
    payload_file.write_text(
        json.dumps({"graph": graph, "board": {"width": width, "height": height}, "tensors": tensors})
    )
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(HARNESS)
    try:
        result = subprocess.run(
            ["node", "--experimental-strip-types", str(script.relative_to(FRONTEND)), str(payload_file)],
            cwd=FRONTEND,
            capture_output=True,
            text=True,
            timeout=300,
        )
    finally:
        script.unlink(missing_ok=True)
    if result.returncode != 0:
        raise AssertionError(f"harness failed: {result.stderr[-900:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("board", [10, 20, 30])
def test_jax_forward_matches_onnx(board: int):
    from shared.graph import default_graph

    graph = default_graph(board, board)
    expected, tensors = _reference(graph, board, board)
    actual = _client_scores(graph, tensors, board, board)

    assert len(actual) == 4
    for index, (left, right) in enumerate(zip(expected, actual)):
        # float32 through two runtimes: agreement to five decimals is exact arithmetic,
        # not a fudge factor.
        assert abs(left - right) < 1e-5, (
            f"score {index} differs: onnx {left!r} vs jax {right!r}"
        )


def test_jax_matches_on_the_stacked_board_graph():
    """The default preset exercises concat, conv, pool and the two-branch merge."""
    from shared.graph import default_graph

    graph = default_graph(20, 20)
    kinds = {node["kind"] for node in graph["nodes"]}
    assert {"concat", "conv2d", "global_avg_pool", "linear"} <= kinds

    expected, tensors = _reference(graph, 20, 20)
    actual = _client_scores(graph, tensors, 20, 20)
    assert max(abs(a - b) for a, b in zip(expected, actual)) < 1e-5
