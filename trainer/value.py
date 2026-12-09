"""The critic: how much a board position is worth before a move is chosen.

`trainer/batched.py` scored each move against the mean reward of the other arenas on the same
tick. That is a valid baseline mathematically, and it was the reason training plateaued: the
shared part of a dense reward - route pay, space pay, the guide step, paid to almost every
arena - was subtracted away before it could teach anything. Measured with the Early-game
program over 300 ticks at 128 arenas, 72% of every reward was common and cancelled: the
optimiser only ever saw 0.112 of a 0.153 mean, and on the first tick of every life it saw
exactly zero, because every snake started identical.

A critic instead asks "what does this position pay on average, whatever I do next", so the
advantage is what the *move* added. The subtraction is a property of the state, not of the
other snakes, so it does not vanish when they all behave alike.

The features below are deliberately O(1) - no flood fill, no set of occupied cells. The reward
program already pays for the board analysis; a critic that repeated it would cost more per
tick than the policy it is scoring, at 1024 arenas every unit tick.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from shared.engine.arena import DOWN, LEFT, RIGHT, UP, Arena

# Order matters: `state_features` and `Critic` both read this length.
DIRECTIONS = (UP, DOWN, LEFT, RIGHT)

FEATURE_COUNT = 17


def state_features(arena: Arena, index: int, last_ate_tick: int) -> np.ndarray:
    """One board position as a fixed-size vector, in O(1).

    Scaled to roughly [-1, 1] so one learning rate suits every feature. The list is what a
    shallow critic needs to separate the positions a snake actually revisits: how long it is,
    where it is, where the food is, how far it is from a wall, and how long since it ate.
    """
    snake = arena.snakes[index]
    width, height = arena.width, arena.height
    cells = width * height
    head_x, head_y = snake.head
    food_x, food_y = (arena.food if arena.food is not None else (head_x, head_y))

    span_x = max(1, width - 1)
    span_y = max(1, height - 1)
    # Distance to the nearest wall, in board-relative units: the corner is a death sentence
    # and this is the cheapest way to say so.
    wall = min(head_x, width - 1 - head_x, head_y, height - 1 - head_y) / max(1, min(width, height) - 1)
    since_ate = max(0, arena.ticks - last_ate_tick)

    values = [
        snake.length / cells,
        1.0 - snake.length / cells,
        head_x / span_x,
        head_y / span_y,
        *(1.0 if snake.direction == direction else 0.0 for direction in DIRECTIONS),
        (food_x - head_x) / span_x,
        (food_y - head_y) / span_y,
        (abs(food_x - head_x) + abs(food_y - head_y)) / (width + height),
        wall,
        min(1.0, since_ate / 200.0),
        # Does the current heading point at the food at all? Turns "food is to the right"
        # into "food is to my right", which the policy immediately upstream of it needs.
        (_step(head_x, head_y, snake.direction)[0] == head_x + _sign(food_x - head_x))
        * (_step(head_x, head_y, snake.direction)[1] == head_y + _sign(food_y - head_y)),
        food_x / span_x,
        food_y / span_y,
        snake.food_eaten / cells,
    ]
    return np.asarray(values, dtype=np.float32)


def _step(x: int, y: int, direction: tuple[int, int]) -> tuple[int, int]:
    return (x + direction[0], y + direction[1])


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


class Critic(nn.Module):
    """A small MLP from `state_features` to the expected reward of that position.

    Two layers and 64 units: big enough to separate "open board with food nearby" from "tall
    snake in a corner", small enough that a tick of 1024 arenas spends more time in the policy
    than here.
    """

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(FEATURE_COUNT, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """`features` is (n, FEATURE_COUNT); the result is (n,)."""
        return self.body(features).squeeze(-1)
