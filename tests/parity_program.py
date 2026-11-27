"""Compare the Python interpreter against the TypeScript evaluator, tick by tick.

The whole point of compiling to opcodes is that there is one definition of the reward. That
only holds if the interpreter and the evaluator agree, so this runs both over an identical
arena and compares the reward, the kill reason and the log lines on every tick.

Arena states are generated in Python, evaluated there, then sent to the browser as plain data
for the TypeScript side to evaluate on the same states.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.engine.arena import Arena, Snake
from trainer.program import ProgramRunner

# The Early-game program, as the browser compiles it. Kept here as the compiled artifact so
# this test needs no browser to check the interpreter against the evaluator.
COMPILED: dict = json.loads(Path("/tmp/bench3/compiled-early.json").read_text())


def make_arena(seed: int, length: int, food: tuple[int, int] | None) -> Arena:
    import random

    rng = random.Random(seed)
    cells = [(5, 10)]
    for _ in range(length - 1):
        cells.append((cells[-1][0], min(19, cells[-1][1] + 1)))
    arena = Arena(width=20, height=20, seed=seed, step_cap=100000)
    arena.snakes = [Snake(cells=cells, direction=(0, -1))]
    arena.food = food
    arena.ticks = rng.randrange(0, 40)
    return arena


def main() -> int:
    runner = ProgramRunner(COMPILED)

    states = []
    for seed in range(40):
        length = 3 + seed % 12
        food = ((seed * 7) % 20, (seed * 11) % 20)
        arena = make_arena(seed, length, food)
        states.append(
            {
                "width": arena.width,
                "height": arena.height,
                "ticks": arena.ticks,
                "food": list(arena.food) if arena.food else None,
                "snakes": [{"cells": [list(c) for c in arena.snakes[0].cells], "score": 0.0}],
                "ate": seed % 5 == 0,
                "died": seed % 17 == 0,
                "lastAteTick": max(0, arena.ticks - (seed % 9)),
            }
        )

    # Python side.
    py: list[dict] = []
    for state in states:
        arena = Arena(width=state["width"], height=state["height"], seed=0, step_cap=100000)
        arena.snakes = [Snake(cells=[tuple(c) for c in state["snakes"][0]["cells"]])]
        arena.food = tuple(state["food"]) if state["food"] else None
        arena.ticks = state["ticks"]
        reward, kill, logs = runner.reward(
            arena,
            0,
            last_ate_tick=state["lastAteTick"],
            ate=state["ate"],
            died=state["died"],
        )
        py.append({"reward": reward, "kill": kill, "logs": logs})

    # TypeScript side, on the same states.
    script = Path("/tmp/bench3/eval-ts.mjs")
    out = subprocess.run(
        ["node", str(script), json.dumps(states), json.dumps(COMPILED)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if out.returncode != 0:
        print("browser side failed:")
        print(out.stderr[-800:])
        return 1
    js = json.loads(out.stdout.strip().split("\n")[-1])

    worst = 0.0
    mismatches = 0
    for i, (a, b) in enumerate(zip(py, js)):
        delta = abs(a["reward"] - b["reward"])
        worst = max(worst, delta)
        if delta > 1e-6 or a["kill"] != b["kill"] or a["logs"] != b["logs"]:
            mismatches += 1
            if mismatches <= 3:
                print(f"  tick {i}: py={a['reward']:.6f} kill={a['kill']} logs={a['logs']}")
                print(f"          js={b['reward']:.6f} kill={b['kill']} logs={b['logs']}")

    print(f"{len(states)} states compared")
    print(f"max reward difference: {worst:.2e}")
    print(f"mismatches: {mismatches}")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
