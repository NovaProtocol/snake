"""Server-side inference with an explicit both-models barrier.

A versus tick must not resolve until both participants have produced a direction from the
same pre-tick snapshot. `FairTickRunner` gathers both calls, so a slow model delays the
tick for everyone instead of being skipped or given less time.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import onnxruntime as ort

from shared.engine.arena import Arena
from shared.engine.observe import build_inputs, choose_direction
from shared.engine.rules import resolve_tick

_SESSIONS: dict[tuple[str, int, int], ort.InferenceSession] = {}

INPUT_NAMES = ("self", "enemy", "food", "extras")


def get_session(path: str, width: int, height: int) -> ort.InferenceSession:
    """One session per (model file, board), reused across ticks."""
    key = (path, width, height)
    session = _SESSIONS.get(key)
    if session is None:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        _SESSIONS[key] = session
    return session


def clear_sessions() -> None:
    _SESSIONS.clear()


class Policy(Protocol):
    async def act(self, arena: Arena, index: int) -> tuple[int, int]: ...


class OnnxPolicy:
    """Wraps one compiled graph as a policy the arena can drive.

    `width`/`height` are the board the model was compiled for, not the arena it plays on.
    When the arena is smaller, the model sees a padded frame of its own size and the extra
    area reads as walls.
    """

    def __init__(self, path: str, width: int, height: int, delay: float = 0.0) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.delay = delay

    def _infer(self, arena: Arena, index: int) -> tuple[int, int]:
        session = get_session(self.path, self.width, self.height)
        # A graph may declare any subset of the four contract inputs, so feed exactly
        # the names the session asks for.
        declared = {item.name for item in session.get_inputs()}
        built = build_inputs(arena, index, self.width, self.height)
        feeds = {}
        for name, (values, shape) in built.items():
            onnx_name = _onnx_name(name)
            if onnx_name not in declared:
                continue
            feeds[onnx_name] = np.asarray(values, dtype=np.float32).reshape(shape)
        scores = session.run(["scores"], feeds)[0]
        return choose_direction(arena, index, list(np.ravel(scores)))

    async def act(self, arena: Arena, index: int) -> tuple[int, int]:
        if self.delay:
            await asyncio.sleep(self.delay)
        return await asyncio.to_thread(self._infer, arena, index)


def _onnx_name(name: str) -> str:
    return {
        "board.self": "self",
        "board.enemy": "enemy",
        "board.food": "food",
        "extras": "extras",
    }[name]


def scripted_policy(script: list[tuple[int, int]]) -> Policy:
    """Deterministic policy for tests: replays directions, then holds."""

    class _Scripted:
        def __init__(self) -> None:
            self.index = 0

        async def act(self, arena: Arena, index: int) -> tuple[int, int]:
            if self.index < len(script):
                direction = script[self.index]
                self.index += 1
                return direction
            return arena.snakes[index].direction

    return _Scripted()


class FairTickRunner:
    """Advance an arena tick by tick, never resolving before both policies answer."""

    def __init__(self, arena: Arena, policies: list[Policy]) -> None:
        self.arena = arena
        self.policies = policies
        self.frames: list[dict[str, Any]] = []

    async def step(self) -> dict[str, Any]:
        """One tick: every policy acts on the same snapshot, then the tick resolves."""
        directions = list(
            await asyncio.gather(
                *(policy.act(self.arena, index) for index, policy in enumerate(self.policies))
            )
        )
        event = resolve_tick(self.arena, directions)
        event["snapshot_index"] = len(self.frames)
        self.frames.append(_frame(self.arena, event))
        return event

    async def run(self, max_ticks: int = 4000) -> dict[str, Any]:
        while not self.arena.done and self.arena.ticks < max_ticks:
            await self.step()
        return {
            "ticks": self.arena.ticks,
            "result": self.arena.result,
            "scores": [round(snake.score, 4) for snake in self.arena.snakes],
            "lengths": [snake.length for snake in self.arena.snakes],
        }


def _frame(arena: Arena, event: dict[str, Any]) -> dict[str, Any]:
    return {
        "tick": arena.ticks,
        "food": list(arena.food) if arena.food else None,
        "snakes": event.get("snakes", []),
        "events": event.get("events", []),
        "done": arena.done,
        "result": arena.result,
    }
