"""A fixed-size replay of *boards*, not of observations.

The reference implementation trains Double DQN from 100,000 stored transitions where a state
is 4x6x6 = 144 floats. That is 57 MB and it fits. The same count on a 20x20 board is five
planes of 400 floats: 8 KB a state, 800 MB for the buffer, before next-states. This box cannot
hold that, and shrinking the buffer to whatever fits would quietly throw away the mechanism -
replay is only worth having because each experience is sampled many times.

So a transition stores the board itself, compactly: the ordered cells (two bytes a cell, and
the order matters because the `board.self` plane fades from head to tail), the heading, the
food, the tick count, the score, and the frames the trail plane reads. A frame is the same
packing, so the sixteen of them cost sixteen times a short snake: roughly 700 bytes for a
median-seated snake against 400 before the trail existed, and about 140 MB for 100,000
transitions including the next state.

Expansion goes back through `shared.engine.observe.build_inputs` - the same function the live
trainer and the arena use. A second encoder here would let a model be trained on one encoding
and served another, which is the failure mode that makes a good-looking curve play badly.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from shared.engine.arena import DIRECTIONS, OUTPUT_ORDER, Arena, Snake

# Which entry of OUTPUT_ORDER a heading is, so the buffer stores one byte instead of a tuple.
_ORDER_INDEX = {direction: index for index, direction in enumerate(OUTPUT_ORDER)}


@dataclass(frozen=True, slots=True)
class Board:
    """One snake's position, small enough to keep a hundred thousand of them."""

    cells: bytes
    heading: int
    food: tuple[int, int] | None
    ticks: int
    step_cap: int
    score: float
    food_eaten: int
    # The frames the arena remembers, oldest first, each one this snake's cells packed exactly
    # like `cells`. Without them a rebuilt board has no trail, so the `board.trail` plane reads
    # zero in training and non-zero at play - the mismatch this file exists to prevent. Only
    # the cells are kept: no observation reads a frame's scores or food, and a reward program
    # is evaluated on the live arena, never on a rebuilt board.
    history: tuple[bytes, ...] = ()

    @staticmethod
    def _pack(cells) -> bytes:
        packed = bytearray()
        for x, y in cells:
            packed.append(x)
            packed.append(y)
        return bytes(packed)

    @staticmethod
    def _unpack(packed: bytes) -> tuple[tuple[int, int], ...]:
        return tuple((packed[i], packed[i + 1]) for i in range(0, len(packed), 2))

    @classmethod
    def capture(cls, arena: Arena, index: int = 0) -> Board:
        snake = arena.snakes[index]
        return cls(
            cells=cls._pack(snake.cells),
            heading=_ORDER_INDEX.get(snake.direction, 1),
            food=arena.food,
            ticks=arena.ticks,
            step_cap=arena.step_cap,
            score=float(snake.score),
            food_eaten=int(snake.food_eaten),
            history=tuple(
                cls._pack(frame.cells[index])
                for frame in arena.history
                if index < len(frame.cells)
            ),
        )

    def cells_of(self) -> list[tuple[int, int]]:
        return [
            (self.cells[i], self.cells[i + 1]) for i in range(0, len(self.cells), 2)
        ]

    def rebuild(self, width: int, height: int) -> Arena:
        """An arena carrying exactly the fields `build_inputs` reads, and nothing else.

        Not a `create_solo`: that reseeds a board, spawns food and appends to history. What is
        needed here is the observation inputs - cells in order, heading, food, tick, cap,
        score, and the frames the trail plane reads - and those are all of them.
        """
        from shared.engine.arena import Frame

        snake = Snake(
            cells=self.cells_of(),
            direction=OUTPUT_ORDER[self.heading],
            food_eaten=self.food_eaten,
            score=self.score,
            alive=True,
        )
        frames = [
            Frame(
                cells=(self._unpack(frame),),
                scores=(self.score,),
                tick=self.ticks,
                food=self.food,
            )
            for frame in self.history
        ]
        return Arena(
            width=width,
            height=height,
            seed=0,
            snakes=[snake],
            foods=[self.food] if self.food is not None else [],
            ticks=self.ticks,
            step_cap=self.step_cap,
            history=frames,
        )


@dataclass(slots=True)
class Transition:
    state: Board
    action: int
    reward: float
    next_state: Board
    done: bool


class Replay:
    """FIFO buffer over `Transition`, sized in transitions, not bytes."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = int(capacity)
        self._items: deque[Transition] = deque(maxlen=self.capacity)

    def push(self, transition: Transition) -> None:
        self._items.append(transition)

    def extend(self, transitions: Iterable[Transition]) -> None:
        for transition in transitions:
            self.push(transition)

    def sample(self, count: int, rng: random.Random) -> list[Transition]:
        if not self._items:
            return []
        # With a short buffer the sample would otherwise repeat transitions, which turns one
        # lucky death into many gradients.
        count = min(count, len(self._items))
        return rng.sample(self._items, count)

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()


def mask_reverse(scores: list[float] | Iterable[float], heading: int) -> list[float]:
    """The reference's three-action space, expressed against four scores.

    Its agent chooses left / straight / right, so a reversal is not representable. Here the
    graph contract is four scores in OUTPUT_ORDER, so the reversal is masked instead - before
    the choice and before the target, so it can never be selected and never adds value. The
    decision problem is the same one.
    """
    scores = list(scores)
    forward = OUTPUT_ORDER[heading]
    reverse = (-forward[0], -forward[1])
    for index, direction in enumerate(OUTPUT_ORDER):
        if direction == reverse:
            scores[index] = float("-inf")
    return scores


def reverse_index(heading: int) -> int:
    forward = OUTPUT_ORDER[heading]
    reverse = (-forward[0], -forward[1])
    for index, direction in enumerate(OUTPUT_ORDER):
        if direction == reverse:
            return index
    return 1


__all__ = ["DIRECTIONS", "Board", "Replay", "Transition", "mask_reverse", "reverse_index"]
