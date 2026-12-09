"""Emit arena states and the interpreter's verdict on them, for the browser to compare."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.engine.arena import Arena, Snake
from trainer.program import ProgramRunner

COMPILED = json.loads(Path("/tmp/bench3/compiled-early.json").read_text())
runner = ProgramRunner(COMPILED)

states, answers = [], []
for seed in range(40):
    length = 3 + seed % 12
    cells = [(5, 10)]
    for _ in range(length - 1):
        cells.append((cells[-1][0], min(19, cells[-1][1] + 1)))
    food = ((seed * 7) % 20, (seed * 11) % 20)
    ticks = seed * 3
    ate = seed % 5 == 0
    died = seed % 17 == 0
    last = max(0, ticks - (seed % 9))
    state = {"width": 20, "height": 20, "ticks": ticks, "food": list(food),
             "snakes": [{"cells": [list(c) for c in cells], "score": 0.0}],
             "ate": ate, "died": died, "lastAteTick": last}
    states.append(state)
    arena = Arena(width=20, height=20, seed=0, step_cap=100000)
    arena.snakes = [Snake(cells=[tuple(c) for c in cells])]
    arena.food = food
    arena.ticks = ticks
    reward, kill, logs = runner.reward(arena, 0, last_ate_tick=last, ate=ate, died=died)
    answers.append({"reward": reward, "kill": kill, "logs": logs})

print(json.dumps({"states": states, "py": answers}))
