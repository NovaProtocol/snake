from __future__ import annotations

from typing import Any

from shared.engine.arena import Arena, Snake

FOOD = "food"


def build_inputs(
    arena: Arena,
    index: int,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> dict[str, Any]:
    """Tensors for one participant, built only from the pre-tick snapshot.

    When `frame_width`/`frame_height` are given they are the size the consuming model was
    compiled for. A larger frame pads the arena as walls so a 50x50 model can play a 20x20
    arena without being recompiled; omitting them uses the arena's own size.
    """
    from shared.engine.frame import Frame, fit, pad_plane

    width, height = arena.width, arena.height
    cells = width * height
    me = arena.snakes[index]
    enemy = arena.snakes[1 - index] if len(arena.snakes) > 1 else None

    own = [0.0] * cells
    for position, (x, y) in enumerate(me.cells):
        value = me.length - position
        own[y * width + x] = value / me.length

    foe = [0.0] * cells
    if enemy is not None and enemy.alive:
        for position, (x, y) in enumerate(enemy.cells):
            value = enemy.length - position
            foe[y * width + x] = value / enemy.length

    food = [0.0] * cells
    if arena.food is not None:
        fx, fy = arena.food
        food[fy * width + fx] = 1.0

    # 1.0 on the head only. The `own` plane fades from head to tail, so at short lengths the
    # head and neck are both positive and close in value; this makes the head unambiguous.
    head_plane = [0.0] * cells
    if me.cells:
        hx, hy = me.cells[0]
        head_plane[hy * width + hx] = 1.0

    # 1.0 on every wall cell, which is exactly the border a move cannot enter. Information
    # only: the engine still decides what is fatal, and a model that ignores this dies the
    # same way it did before.
    walls = [0.0] * cells
    for x in range(width):
        walls[x] = 1.0
        walls[(height - 1) * width + x] = 1.0
    for y in range(height):
        walls[y * width] = 1.0
        walls[y * width + width - 1] = 1.0

    facing = (
        1.0 if me.direction == (0, -1) else 0.0,
        1.0 if me.direction == (1, 0) else 0.0,
        1.0 if me.direction == (0, 1) else 0.0,
        1.0 if me.direction == (-1, 0) else 0.0,
    )
    enemy_ratio = (
        enemy.length / cells if enemy is not None and enemy.alive else 0.0
    )
    if arena.food is not None and me.cells:
        head_x, head_y = me.head
        dx = (arena.food[0] - head_x) / max(1, width - 1)
        dy = (arena.food[1] - head_y) / max(1, height - 1)
    else:
        dx = dy = 0.0

    extras = [
        *facing,
        me.length / cells,
        enemy_ratio,
        dx,
        dy,
        arena.ticks / max(1, arena.step_cap),
        max(0.0, me.score) / max(1, cells),
    ]

    if frame_width is None or frame_height is None:
        return {
            "board.self": (own, [1, height, width]),
            "board.enemy": (foe, [1, height, width]),
            "board.food": (food, [1, height, width]),
            "board.head": (head_plane, [1, height, width]),
            "board.walls": (walls, [1, height, width]),
            "extras": (extras, [10]),
        }

    frame: Frame = fit(arena, frame_width, frame_height)
    return {
        "board.self": (pad_plane(own, arena, frame), [1, frame.height, frame.width]),
        "board.enemy": (pad_plane(foe, arena, frame), [1, frame.height, frame.width]),
        "board.food": (pad_plane(food, arena, frame), [1, frame.height, frame.width]),
        "board.head": (pad_plane(head_plane, arena, frame), [1, frame.height, frame.width]),
        "board.walls": (pad_plane(walls, arena, frame), [1, frame.height, frame.width]),
        "extras": (extras, [10]),
    }


def score_direction(values: list[float]) -> tuple[float, tuple[int, int]]:
    """Pick the highest-scoring direction from the [up, down, left, right] output."""
    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    order = (UP, DOWN, LEFT, RIGHT)
    best_index = 0
    best_value = values[0]
    for index, value in enumerate(values):
        if value > best_value:
            best_value = value
            best_index = index
    return best_value, order[best_index]


def choose_direction(arena: Arena, index: int, scores: list[float]) -> tuple[int, int]:
    """Argmax over every non-reverse direction, fatal ones included.

    Fatal moves are offered on purpose. Filtering them out made an evaluated snake
    immortal - it circled forever because the killing move was never in the candidate
    set - while training had taught it to avoid bodies. See `choosable_directions`.
    """
    legal = arena.choosable_directions(index)
    if not legal:
        return arena.snakes[index].direction

    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    order = (UP, DOWN, LEFT, RIGHT)
    best = legal[0]
    best_value = float("-inf")
    for position, direction in enumerate(order):
        if direction not in legal:
            continue
        value = scores[position] if position < len(scores) else float("-inf")
        if value > best_value:
            best_value = value
            best = direction
    return best


def passive_snake(arena: Arena, index: int) -> tuple[int, int]:
    """Fallback used when a model cannot move: keep heading straight."""
    return arena.snakes[index].direction


__all__ = [
    "FOOD",
    "Snake",
    "build_inputs",
    "choose_direction",
    "passive_snake",
    "score_direction",
]
