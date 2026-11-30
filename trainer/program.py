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


# The grid is walked with a flat bytearray and integer cell indices rather than a set of
# (x, y) tuples. Measured on a 20x20 board: a set-of-tuples BFS costs 467 us per call and
# this shape costs a fraction of that, because no tuple is allocated and no hash is taken per
# cell - and at batch 1024 the reward program was 69% of every training step.
#
# A bytearray is the visited map: 0 unseen, 1 seen. The stack is a plain list of ints. Both
# are reused across calls through a module-level scratch buffer keyed by board size, since
# allocating 400 bytes per call per arena per tick is most of what made it slow.


class _Scratch:
    """Per-size buffers, reused between calls.

    Nothing here is thread safe, and nothing needs to be: the trainer is one process stepping
    one batch at a time.
    """

    __slots__ = ("size", "seen", "stack", "blocked")

    def __init__(self, size: int) -> None:
        self.size = size
        self.seen = bytearray(size)
        self.blocked = bytearray(size)
        self.stack = [0] * size

    def reset(self) -> None:
        # Slice assignment from a bytes literal, which is a memcpy. A Python loop here would
        # cost more than the traversal it is preparing for.
        self.seen[:] = _ZEROS[: self.size]
        self.blocked[:] = _ZEROS[: self.size]


_SCRATCH: dict[int, _Scratch] = {}
# Shared zero buffer: slice-assigning from a Python bytes object is a single memcpy, while a
# loop or a repeated bytes literal is not.
_ZEROS = bytes(4096)


def _scratch(width: int, height: int) -> _Scratch:
    size = width * height
    scratch = _SCRATCH.get(size)
    if scratch is None:
        scratch = _Scratch(size)
        _SCRATCH[size] = scratch
    scratch.reset()
    return scratch


def reachable_from(arena: Arena, index: int) -> int:
    """Empty cells reachable from the head, treating the body as wall.

    The tail is excluded from the walls because it moves away this tick, matching the browser.
    """
    snake = arena.snakes[index]
    width = arena.width
    cells = snake.cells
    scratch = _scratch(width, arena.height)
    blocked = scratch.blocked
    seen = scratch.seen
    stack = scratch.stack

    # Every body cell except the head and the tail.
    for i in range(1, len(cells) - 1):
        x, y = cells[i]
        blocked[y * width + x] = 1

    start = cells[0][1] * width + cells[0][0]
    seen[start] = 1
    stack[0] = start
    depth = 1
    count = 1
    size = width * arena.height

    while depth:
        depth -= 1
        cell = stack[depth]
        # Neighbours as index offsets, guarded by the edges rather than by a bounds check per
        # step: left and right cannot wrap because the column is compared first.
        column = cell % width
        nxt = cell - width
        if nxt >= 0 and not seen[nxt] and not blocked[nxt]:
            seen[nxt] = 1
            count += 1
            stack[depth] = nxt
            depth += 1
        nxt = cell + width
        if nxt < size and not seen[nxt] and not blocked[nxt]:
            seen[nxt] = 1
            count += 1
            stack[depth] = nxt
            depth += 1
        if column:
            nxt = cell - 1
            if not seen[nxt] and not blocked[nxt]:
                seen[nxt] = 1
                count += 1
                stack[depth] = nxt
                depth += 1
        if column < width - 1:
            nxt = cell + 1
            if not seen[nxt] and not blocked[nxt]:
                seen[nxt] = 1
                count += 1
                stack[depth] = nxt
                depth += 1

    return count


def tail_reachable(arena: Arena, index: int) -> bool:
    """Whether the head can still reach its own tail. Losing that is the enclosure signal."""
    snake = arena.snakes[index]
    cells = snake.cells
    if len(cells) < 3:
        return True

    width = arena.width
    scratch = _scratch(width, arena.height)
    blocked = scratch.blocked
    seen = scratch.seen
    stack = scratch.stack

    for i in range(1, len(cells) - 1):
        x, y = cells[i]
        blocked[y * width + x] = 1

    goal = cells[-1][1] * width + cells[-1][0]
    start = cells[0][1] * width + cells[0][0]
    seen[start] = 1
    stack[0] = start
    depth = 1
    size = width * arena.height

    while depth:
        depth -= 1
        cell = stack[depth]
        if cell == goal:
            return True
        column = cell % width
        for nxt in (cell - width, cell + width):
            if 0 <= nxt < size and not seen[nxt] and not blocked[nxt]:
                seen[nxt] = 1
                stack[depth] = nxt
                depth += 1
        if column:
            nxt = cell - 1
            if not seen[nxt] and not blocked[nxt]:
                seen[nxt] = 1
                stack[depth] = nxt
                depth += 1
        if column < width - 1:
            nxt = cell + 1
            if not seen[nxt] and not blocked[nxt]:
                seen[nxt] = 1
                stack[depth] = nxt
                depth += 1
    return False


def open_area_count(arena: Arena, index: int) -> int:
    """How many separate regions of empty space there are.

    Same flood fill as `open_areas` but without collecting the sizes. The Early-game program
    only asks for the count (`countAreas` takes `len` of the list), so building a list of every
    region per arena per tick was paying for something nothing read - measured at 0.23 ms of a
    0.52 ms reward call, on 1024 arenas every tick.
    """
    snake = arena.snakes[index]
    width = arena.width
    size = width * arena.height
    scratch = _scratch(width, arena.height)
    blocked = scratch.blocked
    seen = scratch.seen
    stack = scratch.stack

    for x, y in snake.cells:
        blocked[y * width + x] = 1

    regions = 0
    for start in range(size):
        if seen[start] or blocked[start]:
            continue
        regions += 1
        seen[start] = 1
        stack[0] = start
        depth = 1
        while depth:
            depth -= 1
            cell = stack[depth]
            column = cell % width
            for nxt in (cell - width, cell + width):
                if 0 <= nxt < size and not seen[nxt] and not blocked[nxt]:
                    seen[nxt] = 1
                    stack[depth] = nxt
                    depth += 1
            if column:
                nxt = cell - 1
                if not seen[nxt] and not blocked[nxt]:
                    seen[nxt] = 1
                    stack[depth] = nxt
                    depth += 1
            if column < width - 1:
                nxt = cell + 1
                if not seen[nxt] and not blocked[nxt]:
                    seen[nxt] = 1
                    stack[depth] = nxt
                    depth += 1
    return regions


def open_areas(arena: Arena, index: int) -> list[int]:
    """Every separate region of empty space, as sizes."""
    snake = arena.snakes[index]
    width = arena.width
    size = width * arena.height
    scratch = _scratch(width, arena.height)
    blocked = scratch.blocked
    seen = scratch.seen
    stack = scratch.stack

    for x, y in snake.cells:
        blocked[y * width + x] = 1

    sizes: list[int] = []
    for start in range(size):
        if seen[start] or blocked[start]:
            continue
        seen[start] = 1
        stack[0] = start
        depth = 1
        area = 0
        while depth:
            depth -= 1
            cell = stack[depth]
            area += 1
            column = cell % width
            for nxt in (cell - width, cell + width):
                if 0 <= nxt < size and not seen[nxt] and not blocked[nxt]:
                    seen[nxt] = 1
                    stack[depth] = nxt
                    depth += 1
            if column:
                nxt = cell - 1
                if not seen[nxt] and not blocked[nxt]:
                    seen[nxt] = 1
                    stack[depth] = nxt
                    depth += 1
            if column < width - 1:
                nxt = cell + 1
                if not seen[nxt] and not blocked[nxt]:
                    seen[nxt] = 1
                    stack[depth] = nxt
                    depth += 1
        sizes.append(area)
    return sizes


def _blocked_cells(arena: Arena, index: int, start: tuple[int, int], board) -> set[tuple[int, int]]:
    """Every cell a route may not use, with `start` always free.

    On the live board the learner's own body blocks except its tail, which vacates this tick.
    On a recorded frame every snake blocks except every tail, because that is what the board
    looked like at that moment - the point of asking is to see the plan before the head itself
    got in the way.
    """
    if board is None:
        blocked = set(arena.snakes[index].cells[1:-1]) | _occupied(arena, index)
    else:
        blocked = set()
        for cells in (board.cells if hasattr(board, "cells") else board["cells"]):
            blocked.update(cells[1:-1] if len(cells) > 1 else cells)
    blocked.discard(start)
    return blocked


def path_route(
    arena: Arena,
    index: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    board=None,
) -> list[tuple[int, int]] | None:
    """Cells from `start` to `goal` around every body, including both ends, or None.

    `board` is a recorded `Frame` to walk instead of the live one.
    """
    if min(start) < 0 or min(goal) < 0:
        return None
    if not (0 <= start[0] < arena.width and 0 <= start[1] < arena.height):
        return None
    if not (0 <= goal[0] < arena.width and 0 <= goal[1] < arena.height):
        return None
    if start == goal:
        return [start]

    blocked = _blocked_cells(arena, index, start, board)
    came: dict[tuple[int, int], tuple[int, int]] = {}
    queue = deque([start])
    seen = {start}
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nxt = (x + dx, y + dy)
            if not (0 <= nxt[0] < arena.width and 0 <= nxt[1] < arena.height):
                continue
            if nxt in seen or (nxt in blocked and nxt != goal):
                continue
            came[nxt] = (x, y)
            if nxt == goal:
                route = [nxt]
                while route[-1] != start:
                    route.append(came[route[-1]])
                route.reverse()
                return route
            seen.add(nxt)
            queue.append(nxt)
    return None


def path_distance(
    arena: Arena, index: int, start: tuple[int, int], goal: tuple[int, int], board=None
) -> int | None:
    """Shortest route length around every body, or None when there is none."""
    route = path_route(arena, index, start, goal, board)
    return None if route is None else len(route) - 1


def _board_state(arena: Arena, ticks_ago: int = 0) -> dict:
    """Every snake's cells and the food, as a value a Path block can walk."""
    frame = history_frame(arena, ticks_ago) if ticks_ago else None
    if frame is None:
        cells = [tuple(snake.cells) for snake in arena.snakes]
        food = arena.food
    else:
        cells = [frame.cells[index] for index in range(len(arena.snakes))]
        food = frame.food
    return {"cells": cells, "food": food}


def _board_value(value: Any) -> dict | None:
    """A value that came out of a Read set to Board state, or None for the live board."""
    return value if isinstance(value, dict) and "cells" in value else None


def history_frame(arena: Arena, ticks_ago: int):
    """The frame from `ticks_ago` ticks back, clamped to what is recorded."""
    if not arena.history:
        return None
    step = max(1, int(ticks_ago))
    return arena.history[max(0, len(arena.history) - step)]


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

        # Resolved inline rather than through a closure. `arg` used to be defined here, which
        # allocated one function object per operation per call - sixteen million of them for a
        # 500-tick batch of 1024 arenas - and the allocation showed up as over half the cost
        # of the whole reward program.
        count = len(args)

        arena: Arena = ctx["arena"]
        index: int = ctx["index"]

        if kind == "read":
            return self._read(config, ctx)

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
            return _num((values.get(args[0]) if 0 < count and args[0] else None)) - _num((values.get(args[1]) if 1 < count and args[1] else None))
        if kind == "divide":
            divisor = _num((values.get(args[1]) if 1 < count and args[1] else None))
            return 0.0 if divisor == 0 else _num((values.get(args[0]) if 0 < count and args[0] else None)) / divisor
        if kind == "abs":
            return abs(_num((values.get(args[0]) if 0 < count and args[0] else None)))
        if kind == "min":
            vals = [_num(values[a]) for a in args if a]
            return min(vals) if vals else math.inf
        if kind == "max":
            vals = [_num(values[a]) for a in args if a]
            return max(vals) if vals else -math.inf
        if kind == "mod":
            divisor = _num((values.get(args[1]) if 1 < count and args[1] else None))
            return 0.0 if divisor == 0 else math.fmod(_num((values.get(args[0]) if 0 < count and args[0] else None)), divisor)
        if kind == "floor":
            return float(math.floor(_num((values.get(args[0]) if 0 < count and args[0] else None))))
        if kind == "round":
            return float(round(_num((values.get(args[0]) if 0 < count and args[0] else None))))
        if kind == "negate":
            return -_num((values.get(args[0]) if 0 < count and args[0] else None))
        if kind == "power":
            return math.pow(_num((values.get(args[0]) if 0 < count and args[0] else None)), _num((values.get(args[1]) if 1 < count and args[1] else None)))
        if kind == "clamp":
            low = float(config.get("min", -1))
            high = float(config.get("max", 1))
            return min(max(_num((values.get(args[0]) if 0 < count and args[0] else None)), low), high)

        if kind == "compare":
            a, b = _num((values.get(args[0]) if 0 < count and args[0] else None)), _num((values.get(args[1]) if 1 < count and args[1] else None))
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
            return not _bool((values.get(args[0]) if 0 < count and args[0] else None))
        if kind == "if":
            return _num((values.get(args[1]) if 1 < count and args[1] else None)) if _bool((values.get(args[0]) if 0 < count and args[0] else None)) else _num((values.get(args[2]) if 2 < count and args[2] else None))

        if kind == "distance":
            a, b = _pos((values.get(args[0]) if 0 < count and args[0] else None)), _pos((values.get(args[1]) if 1 < count and args[1] else None))
            if min(a) < 0 or min(b) < 0:
                return 0.0
            dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
            return math.sqrt(dx * dx + dy * dy) if config.get("metric") == "euclidean" else float(dx + dy)

        if kind == "path":
            start = _pos((values.get(args[0]) if 0 < count and args[0] else None))
            goal = _pos((values.get(args[1]) if 1 < count and args[1] else None))
            # A board value on the third input walks that board instead of the live one, so a
            # program can ask for a route on the board as it stood before the move.
            board = _board_value(values.get(args[2]) if 2 < count and args[2] else None)
            route = path_route(arena, index, start, goal, board)
            port = config.get("port", "distance")
            if port == "reachable":
                return route is not None
            if port == "next":
                if route is not None and len(route) > 1:
                    return route[1]
                return goal if route is not None else start
            if route is not None:
                return float(len(route) - 1)
            mode = config.get("missing", "zero")
            if mode == "fixed":
                return float(config.get("missingValue", 0))
            if mode == "node":
                return _num((values.get(args[2]) if 2 < count and args[2] else None))
            return 0.0

        if kind == "positionX":
            return float(_pos((values.get(args[0]) if 0 < count and args[0] else None))[0])
        if kind == "positionY":
            return float(_pos((values.get(args[0]) if 0 < count and args[0] else None))[1])
        if kind == "makePosition":
            return (round(_num((values.get(args[0]) if 0 < count and args[0] else None))), round(_num((values.get(args[1]) if 1 < count and args[1] else None))))
        if kind == "samePosition":
            return _pos((values.get(args[0]) if 0 < count and args[0] else None)) == _pos((values.get(args[1]) if 1 < count and args[1] else None))

        if kind == "format":
            template = str(config.get("template", ""))
            out = template
            for i, name in enumerate(_placeholders(template)):
                value = values.get(args[i]) if i < count and args[i] else None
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
            areas = (values.get(args[0]) if 0 < count and args[0] else None)
            # A number when the program read `areaCount`, which skips building the list.
            if isinstance(areas, (int, float)):
                return float(areas)
            return float(len(areas)) if isinstance(areas, list) else 0.0

        # Unknown op: contributes nothing rather than failing the whole run.
        return 0.0

    # -- reading the board -----------------------------------------------------------

    def _read(self, config: dict[str, Any], ctx: dict[str, Any]) -> Any:
        subject = str(config.get("subject", "mine"))
        field = str(config.get("field", ""))
        # 0 is now; n is the board n ticks ago.
        ticks_ago = max(0, int(config.get("nthTick", 0) or 0))
        cache: dict[str, Any] = ctx["cache"]
        key = f"{subject}:{ticks_ago}:{field}"
        if key in cache:
            return cache[key]
        value = self._read_uncached(subject, field, ctx, ticks_ago)
        cache[key] = value
        return value

    def _read_uncached(
        self, subject: str, field: str, ctx: dict[str, Any], ticks_ago: int = 1
    ) -> Any:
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
            if ticks_ago:
                # The board that many ticks back, if it was recorded.
                frame = history_frame(arena, ticks_ago)
                if frame is not None and index < len(frame.cells):
                    cells = frame.cells[index]
                    score = frame.scores[index]
                else:
                    cells = tuple(snake.cells)
                    score = float(snake.score)
            else:
                cells = tuple(snake.cells)
                score = float(snake.score)
            if not cells:
                return NOWHERE if field in ("head", "neck", "tail", "lastMove") else 0.0
            if field == "head":
                return (cells[0][0], cells[0][1])
            if field == "neck" or field == "lastMove":
                cell = cells[1] if len(cells) > 1 else cells[0]
                return (cell[0], cell[1])
            if field == "tail":
                return (cells[-1][0], cells[-1][1])
            if field == "length":
                return float(len(cells))
            if field == "score":
                return score
            if field == "x":
                return float(cells[0][0])
            if field == "y":
                return float(cells[0][1])
            return 0.0

        if subject == "history":
            frame = history_frame(arena, max(1, ticks_ago))
            if frame is None or index >= len(frame.cells):
                # Nothing recorded yet (the first tick): answer with the live board so a
                # program comparing two ticks compares something real.
                cells = tuple(snake.cells)
                score = float(snake.score)
            else:
                cells = frame.cells[index]
                score = frame.scores[index]
            if not cells:
                return NOWHERE if field in ("head", "neck", "tail") else 0.0
            if field == "head":
                return (cells[0][0], cells[0][1])
            if field == "neck":
                cell = cells[1] if len(cells) > 1 else cells[0]
                return (cell[0], cell[1])
            if field == "tail":
                return (cells[-1][0], cells[-1][1])
            if field == "length":
                return float(len(cells))
            if field == "score":
                return score
            if field == "cells":
                return [cell for cell in cells]
            if field == "food":
                food = frame.food if frame is not None else arena.food
                return (food[0], food[1]) if food else NOWHERE
            if field == "ticksAgo":
                return float(ticks_ago)
            return 0.0

        if subject == "board":
            if field == "state":
                return _board_state(arena, ticks_ago)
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
            if field == "areaCount":
                # Counted without building the size list, which is what `countAreas` wants.
                return open_area_count(arena, index)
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
                key = f"game:{ticks_ago}:reachable"
                total = shared.get(key)
                if total is None:
                    total = float(reachable_from(arena, index))
                    shared[key] = total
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
