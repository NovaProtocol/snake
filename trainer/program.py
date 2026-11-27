"""Execute a compiled reward program against an arena.

The block graph is not re-implemented here. `frontend/src/reward/compile.ts` turns it into a
flat list of operations, and this runs that list. One definition of the semantics, so the
browser preview and the server run cannot disagree about what a program pays.

The instruction list is plain JSON:

    {"ops":    [{"out": "b1:value", "kind": "add", "args": ["a:value", null]}],
     "reward": "b2:value",
     "kills":  [{"when": "b3:value", "reason": "stalled"}],
     "logs":   [{"when": "b4:value", "message": "looking"}]}

Values are numbers, booleans, positions, or lists of numbers. Everything the graph can hold is
one of those, which keeps the interpreter small.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from shared.engine.arena import Arena

# A position that does not exist. Every distance and path op treats a negative coordinate as
# "not there", which is how the browser behaves too.
NOWHERE = (-1, -1)


def _num(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return False


def _pos(value: Any) -> tuple[int, int]:
    if isinstance(value, (tuple, list)) and len(value) == 2 and not isinstance(value[0], (tuple, list)):
        return (int(value[0]), int(value[1]))
    return NOWHERE


def _occupied(arena: Arena, index: int) -> set[tuple[int, int]]:
    taken: set[tuple[int, int]] = set()
    for i, snake in enumerate(arena.snakes):
        if i == index or not snake.alive:
            continue
        taken.update(snake.cells)
    return taken


def reachable_from(arena: Arena, index: int) -> int:
    """Empty cells reachable from the head, treating the body as wall.

    The tail is excluded from the walls because it moves away this tick, matching the browser.
    """
    snake = arena.snakes[index]
    blocked = set(snake.cells[1:-1])
    start = snake.head
    seen = {start}
    stack = [start]
    while stack:
        x, y = stack.pop()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < arena.width and 0 <= ny < arena.height):
                continue
            if (nx, ny) in seen or (nx, ny) in blocked:
                continue
            seen.add((nx, ny))
            stack.append((nx, ny))
    return len(seen)


def tail_reachable(arena: Arena, index: int) -> bool:
    snake = arena.snakes[index]
    if len(snake.cells) < 3:
        return True
    blocked = set(snake.cells[1:-1])
    tail = snake.tail
    start = snake.head
    seen = {start}
    stack = [start]
    while stack:
        x, y = stack.pop()
        if (x, y) == tail:
            return True
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < arena.width and 0 <= ny < arena.height):
                continue
            if (nx, ny) in seen or (nx, ny) in blocked:
                continue
            seen.add((nx, ny))
            stack.append((nx, ny))
    return False


def open_areas(arena: Arena, index: int) -> list[int]:
    snake = arena.snakes[index]
    blocked = set(snake.cells)
    seen: set[tuple[int, int]] = set()
    sizes: list[int] = []
    for y in range(arena.height):
        for x in range(arena.width):
            if (x, y) in seen or (x, y) in blocked:
                continue
            size = 0
            stack = [(x, y)]
            seen.add((x, y))
            while stack:
                cx, cy = stack.pop()
                size += 1
                for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < arena.width and 0 <= ny < arena.height):
                        continue
                    if (nx, ny) in seen or (nx, ny) in blocked:
                        continue
                    seen.add((nx, ny))
                    stack.append((nx, ny))
            sizes.append(size)
    return sizes


def path_distance(arena: Arena, index: int, start: tuple[int, int], goal: tuple[int, int]) -> int | None:
    """Shortest route around every body, or None when there is none."""
    if min(start) < 0 or min(goal) < 0:
        return None
    if not (0 <= start[0] < arena.width and 0 <= start[1] < arena.height):
        return None
    if not (0 <= goal[0] < arena.width and 0 <= goal[1] < arena.height):
        return None

    snake = arena.snakes[index]
    # Every body except the tail, which vacates this tick.
    blocked = set(snake.cells[1:-1]) | _occupied(arena, index)
    if start in blocked:
        blocked.discard(start)

    if start == goal:
        return 0
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (x, y), distance = queue.popleft()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < arena.width and 0 <= ny < arena.height):
                continue
            if (nx, ny) in seen:
                continue
            if (nx, ny) in blocked and (nx, ny) != goal:
                continue
            if (nx, ny) == goal:
                return distance + 1
            seen.add((nx, ny))
            queue.append(((nx, ny), distance + 1))
    return None


class ProgramRunner:
    """Runs one compiled program against one arena tick."""

    __slots__ = ("program", "ops")

    def __init__(self, program: dict[str, Any]) -> None:
        self.program = program
        self.ops = program.get("ops") or []

    def reward(
        self,
        arena: Arena,
        index: int,
        *,
        last_ate_tick: int,
        ate: bool = False,
        died: bool = False,
        won: bool = False,
    ) -> tuple[float, str | None, list[str]]:
        """The reward for this tick, the kill reason if the program ends the episode, and logs."""
        values: dict[str, Any] = {}
        context = {
            "arena": arena,
            "index": index,
            "last_ate_tick": last_ate_tick,
            "ate": ate,
            "died": died,
            "won": won,
            # Reads are memoised for this tick. A program asks for the same board state from
            # several places - the Early-game graph reads `reachable` twice and
            # `tailReachable` twice - and each is a full flood fill over the board. Measured
            # at 14 + 7 calls per tick, recomputing made the reward 6.6 ms, more than twenty
            # times the rest of the step. The arena cannot change inside one evaluation.
            "cache": {},
        }

        for op in self.ops:
            values[op["out"]] = self._apply(op, values, context)

        reward = _num(values.get(self.program.get("reward") or "", 0.0))

        kill: str | None = None
        for entry in self.program.get("kills") or []:
            if _bool(values.get(entry.get("when") or "", False)):
                kill = str(entry.get("reason") or "ended by the program")
                break

        logs: list[str] = []
        for entry in self.program.get("logs") or []:
            if not _bool(values.get(entry.get("when") or "", False)):
                continue
            message = entry.get("message") or "logged"
            logs.append(str(message))

        return reward, kill, logs

    # -- one operation ---------------------------------------------------------------

    def _apply(self, op: dict[str, Any], values: dict[str, Any], ctx: dict[str, Any]) -> Any:
        kind = op.get("kind")
        config = op.get("config") or {}
        args = op.get("args") or []

        def arg(i: int) -> Any:
            if i >= len(args) or args[i] is None:
                return None
            return values.get(args[i])

        arena: Arena = ctx["arena"]
        index: int = ctx["index"]

        if kind == "read":
            return self._read(config.get("subject", "mine"), config.get("field", ""), ctx)

        if kind == "constant":
            return float(config.get("value", 0))
        if kind == "position":
            return (int(config.get("x", 0)), int(config.get("y", 0)))

        if kind == "add":
            return sum(_num(values.get(a, 0)) for a in args if a)
        if kind == "multiply":
            product = 1.0
            any_wired = False
            for a in args:
                if not a:
                    continue
                product *= _num(values.get(a, 0))
                any_wired = True
            return product if any_wired else 1.0
        if kind == "subtract":
            return _num(arg(0)) - _num(arg(1))
        if kind == "divide":
            divisor = _num(arg(1))
            return 0.0 if divisor == 0 else _num(arg(0)) / divisor
        if kind == "abs":
            return abs(_num(arg(0)))
        if kind == "min":
            vals = [_num(values[a]) for a in args if a]
            return min(vals) if vals else math.inf
        if kind == "max":
            vals = [_num(values[a]) for a in args if a]
            return max(vals) if vals else -math.inf
        if kind == "mod":
            divisor = _num(arg(1))
            return 0.0 if divisor == 0 else math.fmod(_num(arg(0)), divisor)
        if kind == "floor":
            return float(math.floor(_num(arg(0))))
        if kind == "round":
            return float(round(_num(arg(0))))
        if kind == "negate":
            return -_num(arg(0))
        if kind == "power":
            return math.pow(_num(arg(0)), _num(arg(1)))
        if kind == "clamp":
            low = float(config.get("min", -1))
            high = float(config.get("max", 1))
            return min(max(_num(arg(0)), low), high)

        if kind == "compare":
            a, b = _num(arg(0)), _num(arg(1))
            operator = config.get("op", "gt")
            return {
                "lt": a < b,
                "lte": a <= b,
                "gt": a > b,
                "gte": a >= b,
                "eq": a == b,
            }.get(operator, a != b)

        if kind == "and":
            return all(_bool(values[a]) for a in args if a)
        if kind == "or":
            return any(_bool(values[a]) for a in args if a)
        if kind == "not":
            return not _bool(arg(0))
        if kind == "if":
            return _num(arg(1)) if _bool(arg(0)) else _num(arg(2))

        if kind == "distance":
            a, b = _pos(arg(0)), _pos(arg(1))
            if min(a) < 0 or min(b) < 0:
                return 0.0
            dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
            return math.sqrt(dx * dx + dy * dy) if config.get("metric") == "euclidean" else float(dx + dy)

        if kind == "path":
            distance = path_distance(arena, index, _pos(arg(0)), _pos(arg(1)))
            if distance is not None:
                return float(distance)
            mode = config.get("missing", "zero")
            if mode == "fixed":
                return float(config.get("missingValue", 0))
            if mode == "node":
                return _num(arg(2))
            return 0.0

        if kind == "positionX":
            return float(_pos(arg(0))[0])
        if kind == "positionY":
            return float(_pos(arg(0))[1])
        if kind == "makePosition":
            return (round(_num(arg(0))), round(_num(arg(1))))
        if kind == "samePosition":
            return _pos(arg(0)) == _pos(arg(1))

        if kind == "format":
            template = str(config.get("template", ""))
            out = template
            for i, name in enumerate(_placeholders(template)):
                value = arg(i)
                text = (
                    "NULL"
                    if value is None
                    else f"({value[0]},{value[1]})"
                    if isinstance(value, (tuple, list)) and len(value) == 2 and not isinstance(value[0], (tuple, list))
                    else str(value)
                    if isinstance(value, (bool, str))
                    else f"{float(value):.3f}"
                )
                out = out.replace("{" + name + "}", text, 1)
            return out

        if kind == "countAreas":
            areas = arg(0)
            return float(len(areas)) if isinstance(areas, list) else 0.0

        # Unknown op: contributes nothing rather than failing the whole run.
        return 0.0

    # -- reading the board -----------------------------------------------------------

    def _read(self, subject: str, field: str, ctx: dict[str, Any]) -> Any:
        cache: dict[str, Any] = ctx["cache"]
        key = f"{subject}:{field}"
        if key in cache:
            return cache[key]
        value = self._read_uncached(subject, field, ctx)
        cache[key] = value
        return value

    def _read_uncached(self, subject: str, field: str, ctx: dict[str, Any]) -> Any:
        arena: Arena = ctx["arena"]
        index: int = ctx["index"]
        snake = arena.snakes[index]

        # Branch per field rather than building a dict of every field.
        #
        # A dict literal evaluates all its values, so each read computed the entire set -
        # reachable, tail_reachable and open_areas - whether or not that field was asked for.
        # The Early-game program then paid for three full flood fills on every read, ten reads
        # a tick. This is the difference between 6.8 ms and 0.3 ms per tick.
        if subject == "mine":
            if field == "head":
                return (snake.head[0], snake.head[1])
            if field == "neck":
                return (snake.cells[1][0], snake.cells[1][1]) if len(snake.cells) > 1 else (snake.head[0], snake.head[1])
            if field == "tail":
                return (snake.tail[0], snake.tail[1])
            if field == "length":
                return float(len(snake.cells))
            if field == "score":
                return float(snake.score)
            if field == "x":
                return float(snake.head[0])
            if field == "y":
                return float(snake.head[1])
            return 0.0

        if subject == "board":
            if field == "food":
                return (arena.food[0], arena.food[1]) if arena.food else NOWHERE
            if field == "width":
                return float(arena.width)
            if field == "height":
                return float(arena.height)
            if field == "cells":
                return float(arena.width * arena.height)
            if field == "ticks":
                return float(arena.ticks)
            if field == "areas":
                return open_areas(arena, index)
            return 0.0

        if subject == "game":
            if field == "ate":
                return bool(ctx["ate"])
            if field == "died":
                return bool(ctx["died"])
            if field == "won":
                return bool(ctx["won"])
            if field == "lastAteTick":
                return float(ctx["last_ate_tick"])
            if field == "tick":
                return float(arena.ticks)
            if field == "reachable":
                return float(reachable_from(arena, index))
            if field == "reachableRatio":
                # The same flood fill as `reachable`, so read it through the cache rather
                # than repeating it: a program asking for both would otherwise pay twice.
                shared: dict[str, Any] = ctx["cache"]
                total = shared.get("game:reachable")
                if total is None:
                    total = float(reachable_from(arena, index))
                    shared["game:reachable"] = total
                return total / max(1, arena.width * arena.height)
            if field == "tailReachable":
                return tail_reachable(arena, index)
            return 0.0

        return 0.0


def _placeholders(template: str) -> list[str]:
    names: list[str] = []
    i = 0
    while i < len(template):
        if template[i] == "{":
            close = template.find("}", i + 1)
            if close > i + 1:
                name = template[i + 1: close]
                if name.replace("_", "").isalnum():
                    names.append(name)
                    i = close + 1
                    continue
        i += 1
    return names
