from __future__ import annotations

from shared.engine.arena import DOWN, LEFT, RIGHT, UP, INITIAL_LENGTH, Arena, Snake


def _rot180(cell: tuple[int, int], width: int, height: int) -> tuple[int, int]:
    return (width - 1 - cell[0], height - 1 - cell[1])


def spawn_layout(width: int, height: int) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    """Two spawn slots that are exact 180-degree rotations of one another.

    Slot 0 sits on the left facing up with its body trailing down; slot 1 is that same
    shape rotated about the board centre, facing down. Both start with open space ahead,
    and no tick-one collision is possible.
    """
    head = (max(1, width // 4), height // 2)
    return (
        (head, UP),
        (_rot180(head, width, height), DOWN),
    )


def _body(head: tuple[int, int], direction: tuple[int, int], width: int, height: int) -> list[tuple[int, int]]:
    """Trail the body behind the head, clamped so a small board still yields 3 distinct cells."""
    behind = (-direction[0], -direction[1])
    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for offset in range(INITIAL_LENGTH):
        x = max(0, min(width - 1, head[0] + behind[0] * offset))
        y = max(0, min(height - 1, head[1] + behind[1] * offset))
        # If clamping collapsed two segments, step sideways instead.
        while (x, y) in seen:
            y = max(0, min(height - 1, y + 1))
            if (x, y) in seen:
                x = max(0, min(width - 1, x + 1))
        seen.add((x, y))
        cells.append((x, y))
    return cells


def create_arena(
    width: int,
    height: int,
    seed: int,
    snakes: int,
    decay_every: int = 0,
    step_cap: int = 0,
    slots: tuple[int, ...] = (0, 1),
    foods: int = 1,
) -> Arena:
    """Build an arena. `slots` decides which spawn each participant occupies.

    `foods` seeds more than one food at a time. The engine refills back to that count whenever
    one is eaten, so the board never thins out mid-round.
    """
    arena = Arena(
        width=width,
        height=height,
        seed=seed,
        decay_every=decay_every,
        step_cap=step_cap,
    )
    layout = spawn_layout(width, height)
    for slot in slots[:snakes]:
        head, direction = layout[slot]
        arena.snakes.append(
            Snake(
                cells=_body(head, direction, width, height),
                direction=direction,
                score=float(INITIAL_LENGTH),
            )
        )
    arena.refill_food(max(1, foods))
    return arena


def create_solo(
    width: int, height: int, seed: int, step_cap: int = 0, foods: int = 1
) -> Arena:
    return create_arena(
        width, height, seed, snakes=1, step_cap=step_cap, slots=(0,), foods=foods
    )


def create_versus(
    width: int,
    height: int,
    seed: int,
    decay_every: int,
    step_cap: int = 0,
    swap: bool = False,
    foods: int = 1,
) -> Arena:
    slots = (1, 0) if swap else (0, 1)
    return create_arena(
        width,
        height,
        seed,
        snakes=2,
        decay_every=decay_every,
        step_cap=step_cap,
        slots=slots,
        foods=foods,
    )
