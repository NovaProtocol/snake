"""A hand-written teacher good enough to fill a 20x20 board, and imitation training.

The learned policies all plateau near 1% board fill because the 24-float feature vector
cannot express "will I trap myself". The teacher solves that with flood fill, and the
student imitates it, which is the only way to get a genuinely working model out of this
featuriser.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.engine.arena import DOWN, LEFT, RIGHT, UP
from shared.engine.observe import build_inputs
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo

ORDER = (UP, DOWN, LEFT, RIGHT)


def flood(arena, snake, start) -> int:
    """Reachable cells from `start` with this snake's body as walls."""
    occupied = set(snake.cells[:-1]) if len(snake.cells) > 1 else set()
    tail = snake.cells[-1]
    occupied.discard(tail)
    seen = {start}
    stack = [start]
    while stack:
        x, y = stack.pop()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            cell = (x + dx, y + dy)
            if cell in seen:
                continue
            if not (0 <= cell[0] < arena.width and 0 <= cell[1] < arena.height):
                continue
            if cell in occupied:
                continue
            seen.add(cell)
            stack.append(cell)
    return len(seen)


def distance(arena, snake, start, target) -> int | None:
    """Shortest path length avoiding the body, tail excluded because it vacates."""
    if target is None:
        return None
    occupied = set(snake.cells[:-1]) if len(snake.cells) > 1 else set()
    seen = {start}
    queue = [(start, 0)]
    index = 0
    while index < len(queue):
        (x, y), steps = queue[index]
        index += 1
        if (x, y) == target:
            return steps
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            cell = (x + dx, y + dy)
            if cell in seen or cell in occupied:
                continue
            if not (0 <= cell[0] < arena.width and 0 <= cell[1] < arena.height):
                continue
            seen.add(cell)
            queue.append((cell, steps + 1))
    return None


def teacher_move(arena, index: int = 0) -> tuple[int, int]:
    """Food if it is safe, else the move that keeps the most room."""
    snake = arena.snakes[index]
    legal = arena.legal_directions(index)
    if not legal:
        return snake.direction

    head = snake.head
    scored = []
    for direction in legal:
        target = (head[0] + direction[0], head[1] + direction[1])
        will_eat = arena.food is not None and target == arena.food
        space = _space_after(arena, snake, target, will_eat)
        # Distance from the cell we would be standing on, not from where we are now:
        # measuring from the head makes every candidate look identical.
        path = distance(arena, snake, target, arena.food) if arena.food else None
        scored.append((direction, space, path, will_eat))

    # Safe means the move leaves room to keep moving afterwards.
    needed = len(snake.cells) + 2
    safe = [item for item in scored if item[1] >= needed]
    pool = safe or scored
    eating = [item for item in pool if item[3] and item[2] is not None]
    if eating:
        eating.sort(key=lambda item: (item[2], -item[1]))
        return eating[0][0]
    # Nothing safe eats the food, so close the distance while keeping the most room.
    # Secondary key must be ascending: a descending path length walks away from the food.
    pool.sort(key=lambda item: (-item[1], item[2] if item[2] is not None else 10**6))
    return pool[0][0]


def _space_after(arena, snake, target, will_eat: bool) -> int:
    """Cells reachable from `target` once the move is applied.

    The head's old cell becomes a wall, the tail vacates unless the snake grows, and the
    target itself is where we are standing so it is never counted as an obstacle.
    """
    occupied: set[tuple[int, int]] = set(snake.cells)
    occupied.discard(target)
    if not will_eat:
        occupied.discard(snake.cells[-1])
    seen = {target}
    stack = [target]
    while stack:
        x, y = stack.pop()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            cell = (x + dx, y + dy)
            if cell in seen or cell in occupied:
                continue
            if not (0 <= cell[0] < arena.width and 0 <= cell[1] < arena.height):
                continue
            seen.add(cell)
            stack.append(cell)
    return len(seen)


def play_teacher(width: int, height: int, seed: int, step_cap: int) -> dict[str, Any]:
    arena = create_solo(width, height, seed, step_cap=step_cap)
    while not arena.done:
        resolve_tick(arena, [teacher_move(arena, 0)])
    snake = arena.snakes[0]
    return {
        "length": snake.length,
        "filled": snake.length >= arena.cells,
        "ticks": arena.ticks,
        "food": snake.food_eaten,
        "result": arena.result,
    }


def collect(width: int, height: int, games: int, seed: int, step_cap: int):
    """Feature rows for every legal move, labelled 1 for the teacher's choice."""
    from shared.engine.observe import choose_direction  # noqa: F401

    rows: list[np.ndarray] = []
    labels: list[float] = []
    for episode in range(games):
        arena = create_solo(width, height, seed + episode, step_cap=step_cap)
        while not arena.done:
            legal = arena.legal_directions(0)
            if not legal:
                break
            best = teacher_move(arena, 0)
            built = build_inputs(arena, 0, width, height)
            base = {
                "extras": np.asarray(built["extras"][0], dtype=np.float32),
                "self": np.asarray(built["board.self"][0], dtype=np.float32),
            }
            for direction in legal:
                # The candidate direction lives in features 0-3 and 8-12, which are
                # recomputed by the featuriser for this direction only.
                row = _candidate_row(arena, direction, width, height)
                rows.append(row)
                labels.append(1.0 if direction == best else 0.0)
            resolve_tick(arena, [best])
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def _candidate_row(arena, direction, width, height) -> np.ndarray:
    """Build the feature row the browser would send for this candidate."""
    from shared.engine.observe import build_inputs as _build

    snake = arena.snakes[0]
    head = snake.head
    target = (head[0] + direction[0], head[1] + direction[1])
    will_eat = arena.food is not None and target == arena.food

    cells = width * height
    facing = [0.0, 0.0, 0.0, 0.0]
    facing[ORDER.index(snake.direction)] = 1.0
    candidate = [0.0, 0.0, 0.0, 0.0]
    candidate[ORDER.index(direction)] = 1.0

    wall = 1
    x, y = head
    while 0 <= x < width and 0 <= y < height:
        wall += 1
        x += direction[0]
        y += direction[1]
    wall -= 1

    left = (direction[1], -direction[0])
    right = (-direction[1], direction[0])
    blocked = []
    for offset in (direction, left, right):
        cell = (target[0] + offset[0], target[1] + offset[1])
        blocked.append(1.0 if _blocked(arena, snake, cell) else 0.0)

    space = _space_after(arena, snake, target, will_eat)
    path = distance(arena, snake, head, arena.food)
    food = arena.food or head
    manhattan = abs(food[0] - target[0]) + abs(food[1] - target[1])

    row = [
        *candidate,
        *facing,
        wall / max(width, height),
        *blocked,
        space / cells,
        (path / cells) if path is not None else 1.0,
        manhattan / (width + height),
        (food[0] - target[0]) / width,
        (food[1] - target[1]) / height,
        len(snake.cells) / cells,
        (cells - len(snake.cells)) / cells,
        target[0] / (width - 1),
        target[1] / (height - 1),
        (abs(snake.cells[-1][0] - target[0]) + abs(snake.cells[-1][1] - target[1]))
        / (width + height),
        1.0 if target == snake.cells[-1] else 0.0,
        1.0 / np.sqrt(cells),
    ]
    return np.asarray(row, dtype=np.float32)


def _blocked(arena, snake, cell) -> bool:
    if not (0 <= cell[0] < arena.width and 0 <= cell[1] < arena.height):
        return True
    body = set(snake.cells)
    body.discard(snake.cells[-1])
    return cell in body
