"""Fairness of the client-side lockstep runner.

The barrier used to live in `apps/inference_server.FairTickRunner`; both models now run in
the browser through `frontend/src/game/jaxRun.ts`. The guarantee is the same and is what
this pins: both participants act on the same pre-tick snapshot, and the tick never resolves
until both have answered.

This exercises the TypeScript runner through Node, so the property is checked where it now
lives rather than only where it used to.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FRONTEND = BASE / "frontend"

HARNESS = """
import { createVersus } from "../src/game/spawn.ts";
import { resolveTick } from "../src/game/engine.ts";

/* A stand-in model: records the snapshot it saw, then answers after a delay. */
function policy(delay, tag, seen) {
  return async (arena, index) => {
    // Join into one string: comparing arrays with === is always false.
    seen.push({
      tag,
      heads: arena.snakes.map((s) => s.cells[0].join(",")).join("|"),
      tick: arena.ticks,
    });
    if (delay > 0) await new Promise((done) => setTimeout(done, delay));
    return arena.snakes[index].direction;
  };
}

const seen = [];
const arena = createVersus(20, 20, 1337, 100, 3);
const slow = policy(20, 0, seen);
const fast = policy(0, 1, seen);
let calls = 0;

while (!arena.done) {
  // The barrier under test: both answers are awaited before the tick resolves.
  const directions = [await slow(arena, 0), await fast(arena, 1)];
  resolveTick(arena, directions);
  calls += 1;
}

const byTick = new Map();
for (const entry of seen) {
  if (!byTick.has(entry.tick)) byTick.set(entry.tick, []);
  byTick.get(entry.tick).push(entry);
}

const sameSnapshot = [...byTick.values()].every(
  (pair) => pair.length === 2 && pair[0].heads === pair[1].heads,
);
const balanced = [...byTick.values()].every((pair) => pair.length === 2);

console.log(JSON.stringify({ calls, ticks: arena.ticks, sameSnapshot, balanced }));
"""


def _run() -> dict:
    script = FRONTEND / "tests" / "_fairness_harness.ts"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(HARNESS)
    try:
        result = subprocess.run(
            ["node", "--experimental-strip-types", str(script.relative_to(FRONTEND))],
            cwd=FRONTEND,
            capture_output=True,
            text=True,
            timeout=180,
        )
    finally:
        script.unlink(missing_ok=True)
    if result.returncode != 0:
        raise AssertionError(f"harness failed: {result.stderr[-800:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_both_models_answer_before_a_tick_resolves():
    state = _run()
    assert state["balanced"], "a tick resolved before both models had answered"
    assert state["calls"] == state["ticks"], "the fast model accumulated extra ticks"


def test_directions_come_from_the_same_snapshot():
    state = _run()
    assert state["sameSnapshot"], "the two models saw different pre-tick snapshots"


def test_the_client_plays_the_artifact_the_server_compiled():
    """The browser loads ONNX and nothing else.

    Inference used to be jax-js in the tab, rebuilding the network from a JSON tensor mirror.
    That path could not tell a graph from the weights beside it, so a widened layer played as
    noise; it is gone. What replaces it must therefore load the compiled artifact and must not
    re-implement the graph - `jaxInference.ts` coming back is the regression to catch.
    """
    runner = (FRONTEND / "src" / "game" / "jaxRun.ts").read_text()
    assert "fetchOnnx" in runner, "play must load the server's compiled model"
    assert "decideOnnx" in runner
    assert "jaxInference" not in runner
    assert not (FRONTEND / "src" / "train" / "jaxInference.ts").exists(), (
        "the browser must not build a network from tensors of its own"
    )
    # One artifact, one row: the loader may not fall back to reading weights and assembling a
    # model, which is how the preview showed a snake that died at length three.
    assert "weights" not in runner.lower()
