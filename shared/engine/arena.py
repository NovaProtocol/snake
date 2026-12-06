from __future__ import annotations

from dataclasses import dataclass, field

UP = (0, -1)
RIGHT = (1, 0)
DOWN = (0, 1)
LEFT = (-1, 0)

DIRECTIONS: tuple[tuple[int, int], ...] = (UP, RIGHT, DOWN, LEFT)
# Output order is [up, down, left, right]; keep these two lists distinct.
OUTPUT_ORDER: tuple[tuple[int, int], ...] = (UP, DOWN, LEFT, RIGHT)

INITIAL_LENGTH = 3
# How many past ticks a reward program can read. Sixteen is enough to look at the move before
# this one and a few plans before that; deeper buffers only cost memory in every arena.
HISTORY = 16


class Mulberry32:
    """Seeded generator; identical to the browser implementation."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def __call__(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        value = self.state
        value = ((value ^ (value >> 15)) * (value | 1)) & 0xFFFFFFFF
        mixed = (value + (((value ^ (value >> 7)) * (value | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        value = (value ^ mixed) & 0xFFFFFFFF
        return ((value ^ (value >> 14)) & 0xFFFFFFFF) / 4294967296.0


@dataclass
class Snake:
    cells: list[tuple[int, int]]
    direction: tuple[int, int] = RIGHT
    food_eaten: int = 0
    score: float = 0.0
    alive: bool = True
    eliminated: bool = False
    death_reason: str | None = None

    @property
    def head(self) -> tuple[int, int]:
        return self.cells[0]

    @property
    def tail(self) -> tuple[int, int]:
        return self.cells[-1]

    @property
    def length(self) -> int:
        return len(self.cells)

    def copy(self) -> "Snake":
        return Snake(
            cells=list(self.cells),
            direction=self.direction,
            food_eaten=self.food_eaten,
            score=self.score,
            alive=self.alive,
            eliminated=self.eliminated,
            death_reason=self.death_reason,
        )


@dataclass
class Frame:
    """The board as it stood before one tick resolved.

    Cells are tuples, not the live lists, so a recorded frame cannot change when the snake
    moves on. `scores` is the per-snake score at that moment.
    """

    cells: tuple[tuple[tuple[int, int], ...], ...]
    scores: tuple[float, ...]
    tick: int
    # The food as it stood, so a route can be judged against the target it was aiming at
    # rather than the one that respawned after the bite.
    food: tuple[int, int] | None = None


@dataclass
class Arena:
    width: int
    height: int
    seed: int
    decay_every: int = 0
    step_cap: int = 0
    snakes: list[Snake] = field(default_factory=list)
    # Every food on the board. A list because a versus-with-more-food round seeds several at
    # once; a single-food consumer reads `food`, which is the nearest one.
    foods: list[tuple[int, int]] = field(default_factory=list)
    ticks: int = 0
    done: bool = False
    result: str | None = None
    history: list[Frame] = field(default_factory=list)
    # The tick each snake last ate on, 0 for "not yet". Kept here rather than in the trainer
    # because three separate things want it - the critic, a reward program's `lastAteTick`,
    # and the `ticks_since_food` observation - and two of them are not the trainer.
    last_ate: list[int] = field(default_factory=list)
    _rng: Mulberry32 = field(default=None, repr=False)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._rng = Mulberry32(self.seed)
        if not self.step_cap:
            self.step_cap = 50 * self.width * self.height
        self.last_ate = [0] * len(self.snakes)

    def record_history(self) -> None:
        """Snapshot the board. Called before the tick commits, so `[-1]` is the last move's
        starting position and `[-2]` the one before that."""
        self.history.append(
            Frame(
                cells=tuple(tuple(snake.cells) for snake in self.snakes),
                scores=tuple(snake.score for snake in self.snakes),
                tick=self.ticks,
                food=self.food,
            )
        )
        if len(self.history) > HISTORY:
            del self.history[0]

    @property
    def food(self) -> tuple[int, int] | None:
        """The food a single-food consumer means: the nearest to the first snake.

        The program's `food` read, the critic and the legacy runner all ask for "the food".
        With one on the board this is that cell; with several, nearest is the only answer that
        keeps the old meaning. Ties break by position, the same rule `nearest_food` uses, so
        the trainer and the browser agree on which cell wins.
        """
        if not self.foods:
            return None
        if not self.snakes:
            return self.foods[0]
        head = self.snakes[0].head

        def rank(cell: tuple[int, int]) -> tuple[int, tuple[int, int]]:
            return (abs(cell[0] - head[0]) + abs(cell[1] - head[1]), cell)

        return min(self.foods, key=rank)

    @food.setter
    def food(self, cell: tuple[int, int] | None) -> None:
        """Setting "the food" means the board holds exactly that one cell.

        Kept so a caller with a single-food world - a test pinning the food under the snake's
        nose, the legacy runner - reads and writes the same attribute it always did. Multi-food
        callers use `foods` directly.
        """
        self.foods = [tuple(cell)] if cell is not None else []

    @property
    def cells(self) -> int:
        return self.width * self.height

    def last_ate_at(self, index: int) -> int:
        """The tick this snake last ate on, or 0.

        A method rather than a field read because snakes are appended after construction, so
        the list is resized by whoever adds them; an arena missing an entry must answer 0
        rather than raise."""
        if index < len(self.last_ate):
            return self.last_ate[index]
        return 0

    def in_bounds(self, cell: tuple[int, int]) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def occupied(self) -> dict[tuple[int, int], list[int]]:
        """Map cell -> indices of living snakes whose body covers it."""
        taken: dict[tuple[int, int], list[int]] = {}
        for index, snake in enumerate(self.snakes):
            if not snake.alive:
                continue
            for cell in snake.cells:
                taken.setdefault(cell, []).append(index)
        return taken

    def spawn_food(self) -> tuple[int, int] | None:
        """One free cell that is not already food."""
        taken = set(self.foods)
        for snake in self.snakes:
            if snake.alive:
                taken.update(snake.cells)
        free = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in taken
        ]
        if not free:
            return None
        return free[int(self._rng() * len(free)) % len(free)]

    def refill_food(self, count: int) -> None:
        """Top the board up to `count` foods, never landing on a snake or another food."""
        while len(self.foods) < count:
            cell = self.spawn_food()
            if cell is None:
                return
            self.foods.append(cell)

    def choosable_directions(self, index: int) -> list[tuple[int, int]]:
        """Every direction except the 180-degree reversal, fatal ones included.

        A wall or a body is a legal, fatal choice. Filtering them out here made an
        evaluated snake immortal: it circled forever because the move that would have
        killed it was never offered, while training had taught it that bodies are bad.
        The engine enforces death; the model is allowed to pick it.
        """
        snake = self.snakes[index]
        reverse = (-snake.direction[0], -snake.direction[1])
        return [direction for direction in OUTPUT_ORDER if direction != reverse]

    def legal_directions(self, index: int) -> list[tuple[int, int]]:
        """Never reverse; never step off the board or into a body that stays put.

        Used for spawning and for variants that must survive, not for a model's own move.
        """
        snake = self.snakes[index]
        taken = self.occupied()
        legal: list[tuple[int, int]] = []
        for direction in OUTPUT_ORDER:
            if direction == (-snake.direction[0], -snake.direction[1]):
                continue
            head = snake.head
            target = (head[0] + direction[0], head[1] + direction[1])
            if not self.in_bounds(target):
                continue
            holders = taken.get(target, [])
            # A cell is passable when every occupier is a tail about to vacate.
            blocking = False
            for holder in holders:
                other = self.snakes[holder]
                if target == other.tail and len(other.cells) > 1:
                    continue
                blocking = True
                break
            if not blocking:
                legal.append(direction)
        return legal

    # -- topology ------------------------------------------------------
    #
    # Both engines need these: the reward and the step budget depend on how much room a
    # snake has left and whether it can still reach its own tail.

    def _walls(self, index: int, extra_blocked=()) -> set[tuple[int, int]]:
        """Cells this snake cannot enter. Its own tail is excluded because it vacates."""
        snake = self.snakes[index]
        blocked: set[tuple[int, int]] = set()
        for other_index, other in enumerate(self.snakes):
            if not other.alive:
                continue
            if other_index == index:
                blocked.update(other.cells[:-1] if len(other.cells) > 1 else other.cells)
            else:
                blocked.update(other.cells)
        blocked.update(extra_blocked)
        return blocked

    def reachable_cells(self, index: int, start: tuple[int, int] | None = None) -> int:
        """Free cells this snake can still move through from `start`."""
        origin = start or self.snakes[index].head
        blocked = self._walls(index)
        blocked.discard(origin)
        seen = {origin}
        stack = [origin]
        while stack:
            x, y = stack.pop()
            for dx, dy in DIRECTIONS:
                cell = (x + dx, y + dy)
                if cell in seen or cell in blocked or not self.in_bounds(cell):
                    continue
                seen.add(cell)
                stack.append(cell)
        return len(seen)

    def tail_reachable(self, index: int) -> bool:
        """Can the head still reach the tail? Losing this is the enclosure warning."""
        snake = self.snakes[index]
        if len(snake.cells) < 2:
            return True
        target = snake.tail
        start = snake.head
        if start == target:
            return True
        blocked = self._walls(index)
        blocked.discard(start)
        blocked.discard(target)
        seen = {start}
        queue = [start]
        head_index = 0
        while head_index < len(queue):
            x, y = queue[head_index]
            head_index += 1
            for dx, dy in DIRECTIONS:
                cell = (x + dx, y + dy)
                if cell == target:
                    return True
                if cell in seen or cell in blocked or not self.in_bounds(cell):
                    continue
                seen.add(cell)
                queue.append(cell)
        return False

    def observation(self, index: int) -> dict:
        """Pre-tick snapshot; never includes another snake's pending direction."""
        me = self.snakes[index]
        enemy = self.snakes[1 - index] if len(self.snakes) > 1 else None
        return {
            "width": self.width,
            "height": self.height,
            "ticks": self.ticks,
            "step_cap": self.step_cap,
            "decay_every": self.decay_every,
            "food": self.food,
            "self": {
                "cells": list(me.cells),
                "direction": me.direction,
                "length": me.length,
                "score": me.score,
                "food_eaten": me.food_eaten,
            },
            "enemy": (
                {
                    "cells": list(enemy.cells),
                    "length": enemy.length,
                    "score": enemy.score,
                    "food_eaten": enemy.food_eaten,
                }
                if enemy is not None and enemy.alive
                else None
            ),
        }
