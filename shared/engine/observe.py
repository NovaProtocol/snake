from __future__ import annotations

from typing import Any, Sequence

from shared.engine.arena import DOWN, LEFT, RIGHT, UP, Arena, Snake
from shared.extras import LEGACY_EXTRAS, order_fields

FOOD = "food"
DIRECTIONS = (UP, DOWN, LEFT, RIGHT)


def food_cells(arena: Arena) -> list[tuple[int, int]]:
    """Every food cell on the board, in a stable order.

    One today. It is a list so that the offset fields can be defined against "the nearest"
    rather than against "the food", and adding a second food later does not change what the
    numbers mean - only which cell wins.
    """
    return [arena.food] if arena.food is not None else []


def nearest_food(
    head: tuple[int, int], foods: Sequence[tuple[int, int]], width: int
) -> tuple[int, int] | None:
    """The food closest to `head` in Manhattan steps.

    Ties break by position, not by list order: with two foods the same distance away the same
    cell is chosen every tick and in every engine, so a model cannot be trained on one tie
    rule and play with the other.
    """
    best: tuple[int, int] | None = None
    best_key: tuple[int, int] | None = None
    for fx, fy in foods:
        key = (abs(fx - head[0]) + abs(fy - head[1]), fy * width + fx)
        if best_key is None or key < best_key:
            best_key, best = key, (fx, fy)
    return best


def build_inputs(
    arena: Arena,
    index: int,
    frame_width: int | None = None,
    frame_height: int | None = None,
    fields: Sequence[str] | None = None,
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

    # Where my own body has been, fading with age, for the frames the arena still remembers.
    # The body plane says where the snake is now; this says where it recently was, which is
    # the only way the input can distinguish a snake that is circling from one that has just
    # arrived. Cells the body occupies now are left at zero - they are already in `own`, and
    # keeping the two planes disjoint makes them additive instead of duplicated.
    trail = _trail_plane(arena, index, width, height)

    facing = (
        1.0 if me.direction == (0, -1) else 0.0,
        1.0 if me.direction == (1, 0) else 0.0,
        1.0 if me.direction == (0, 1) else 0.0,
        1.0 if me.direction == (-1, 0) else 0.0,
    )
    enemy_ratio = (
        enemy.length / cells if enemy is not None and enemy.alive else 0.0
    )
    if me.cells:
        head_x, head_y = me.head
        target = nearest_food(me.head, food_cells(arena), width)
        if target is not None:
            dx = (target[0] - head_x) / max(1, width - 1)
            dy = (target[1] - head_y) / max(1, height - 1)
        else:
            dx = dy = 0.0
    else:
        dx = dy = 0.0

    values = _extras_values(arena, index, me, enemy, dx, dy, facing, enemy_ratio, trail)
    selected = order_fields(fields)
    extras = [values.get(name, 0.0) for name in selected]

    if frame_width is None or frame_height is None:
        return {
            "board.self": (own, [1, height, width]),
            "board.enemy": (foe, [1, height, width]),
            "board.food": (food, [1, height, width]),
            "board.head": (head_plane, [1, height, width]),
            "board.walls": (walls, [1, height, width]),
            "board.trail": (trail, [1, height, width]),
            "extras": (extras, [len(extras)]),
        }

    frame: Frame = fit(arena, frame_width, frame_height)
    return {
        "board.self": (pad_plane(own, arena, frame), [1, frame.height, frame.width]),
        "board.enemy": (pad_plane(foe, arena, frame), [1, frame.height, frame.width]),
        "board.food": (pad_plane(food, arena, frame), [1, frame.height, frame.width]),
        "board.head": (pad_plane(head_plane, arena, frame), [1, frame.height, frame.width]),
        "board.walls": (pad_plane(walls, arena, frame), [1, frame.height, frame.width]),
        "board.trail": (pad_plane(trail, arena, frame), [1, frame.height, frame.width]),
        "extras": (extras, [len(extras)]),
    }


def _trail_plane(arena: Arena, index: int, width: int, height: int) -> list[float]:
    """How recently my own body was on each cell: newest frame 1.0, oldest near 0.0.

    Only the frames the arena keeps (`HISTORY`) are read, so this is a window of the last
    sixteen ticks, not the whole game. Cells my body occupies right now are zero: they are
    in `board.self`, and a plane that repeated them would only be a second copy.

    A frame holds every snake, so the trail is read from the same snapshot the rest of the
    input is built from - nothing here looks at the tick being decided.
    """
    from shared.engine.arena import HISTORY

    plane = [0.0] * (width * height)
    occupied = {y * width + x for x, y in arena.snakes[index].cells}

    depth = len(arena.history)
    for offset, frame in enumerate(reversed(arena.history)):
        # The newest frame is the board before the last move, so age = offset + 1.
        weight = 1.0 - offset / max(1, HISTORY)
        if weight <= 0.0:
            break
        for x, y in frame.cells[index]:
            at = y * width + x
            if at in occupied or plane[at] >= weight:
                continue
            plane[at] = weight
    return plane


def fatal_moves(arena: Arena, index: int) -> dict[str, bool]:
    """Which of the four moves would end the episode, judged from the pre-tick snapshot.

    Keys are `fatal_up`, `fatal_down`, `fatal_left`, `fatal_right`, matching the field ids.

    The rule is the engine's own, minus the two cases no observer can know: a head-on
    collision and a swap both depend on the *other* snake's choice this tick. What is left:

    - a reverse is always fatal, even though `choosable_directions` never offers it, because
      the policy is being taught the rule rather than the menu;
    - a cell outside the board is fatal;
    - my own body is fatal, except my own tail, which moves away on the same tick;
    - the enemy's body is fatal, tail included: the engine only lets their tail go if they
      survive the tick, and that is not knowable from here. Pessimistic on purpose - a
      feature that says "safe" where the engine kills is worse than one that says "fatal"
      where it would have lived.
    """
    me = arena.snakes[index]
    enemy = next(
        (snake for at, snake in enumerate(arena.snakes) if at != index and snake.alive), None
    )
    mine = set(me.cells[:-1]) if len(me.cells) > 1 else set(me.cells)
    other = set(enemy.cells) if enemy is not None else set()
    reverse = (-me.direction[0], -me.direction[1])

    out: dict[str, bool] = {}
    for name, direction in zip(("up", "down", "left", "right"), DIRECTIONS, strict=True):
        if direction == reverse:
            out[f"fatal_{name}"] = True
            continue
        target = (me.head[0] + direction[0], me.head[1] + direction[1])
        out[f"fatal_{name}"] = (
            not arena.in_bounds(target) or target in mine or target in other
        )
    return out


def _extras_values(
    arena: Arena,
    index: int,
    me: Snake,
    enemy: Snake | None,
    food_dx: float,
    food_dy: float,
    facing: tuple[float, float, float, float],
    enemy_ratio: float,
    trail: list[float],
) -> dict[str, float]:
    """Every catalogue field's value, by id. Order is `order_fields`' business, not this one."""
    cells = arena.width * arena.height
    span_x = max(1, arena.width - 1)
    span_y = max(1, arena.height - 1)
    fatal = fatal_moves(arena, index)
    # Three moves are offered; a reverse is reported fatal and is never one of them, so the
    # count of non-fatal directions is already a count out of three.
    free = len([name for name in ("up", "down", "left", "right") if not fatal[f"fatal_{name}"]])

    tail_x, tail_y = me.tail
    head_x, head_y = me.head
    enemy_head = enemy.head if enemy is not None and enemy.alive else None
    since_food = max(0, arena.ticks - arena.last_ate_at(index))

    # The four cells a move can enter, read off the trail plane: the same numbers the plane
    # draws, at the only four positions a policy can act on. Off the board reads 0 - that is
    # `fatal_*`'s business, and a cell outside the arena was never "visited".
    revisit = {}
    for name, direction in zip(("up", "down", "left", "right"), DIRECTIONS, strict=True):
        target = (head_x + direction[0], head_y + direction[1])
        inside = 0 <= target[0] < arena.width and 0 <= target[1] < arena.height
        revisit[f"revisit_{name}"] = trail[target[1] * arena.width + target[0]] if inside else 0.0

    values = {
        **fatal,
        **revisit,
        "free_neighbours": free / 3.0,
        "tail_dx": (tail_x - head_x) / span_x,
        "tail_dy": (tail_y - head_y) / span_y,
        "enemy_dx": ((enemy_head[0] - head_x) / span_x if enemy_head else 0.0),
        "enemy_dy": ((enemy_head[1] - head_y) / span_y if enemy_head else 0.0),
        "ticks_since_food": since_food / max(1, arena.step_cap),
        "facing_up": facing[0],
        "facing_right": facing[1],
        "facing_down": facing[2],
        "facing_left": facing[3],
        "self_length_ratio": me.length / cells,
        "enemy_length_ratio": enemy_ratio,
        "food_dx": food_dx,
        "food_dy": food_dy,
        "tick_ratio": arena.ticks / max(1, arena.step_cap),
        "score_ratio": max(0.0, me.score) / max(1, cells),
    }
    return values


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
