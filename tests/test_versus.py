"""Versus: the far seat actually plays, and both seats are trained.

A versus arena holds two snakes and the trainer only learns from one. The engine hands a snake
straight on when it is given no direction, so before this the "opponent" walked into the first
wall and the learner never met a policy. These tests drive the real engine and the real PPO
batch - not helpers - because the defect was in the wiring, not in a formula.
"""

from __future__ import annotations

import json

import pytest
import torch

from shared.engine.arena import DOWN, OUTPUT_ORDER, RIGHT, UP
from shared.engine.observe import build_inputs
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_versus
from shared.states import decode_tensors, encode_tensors
from trainer.opponent import FrozenOpponent, SelfOpponent, from_state
from trainer.ppo import PPOTrainer
from trainer.to_torch import build

PROGRAM = {
    "ops": [
        {
            "out": "ate:ate",
            "kind": "read",
            "args": [],
            "config": {"subject": "game", "field": "ate", "nthTick": 0},
        },
        {"out": "one:value", "kind": "constant", "args": [], "config": {"value": 1}},
        {"out": "zero:value", "kind": "constant", "args": [], "config": {"value": 0}},
        {
            "out": "sum:value",
            "kind": "if",
            "args": ["ate:ate", "one:value", "zero:value"],
            "config": {},
        },
    ],
    "reward": "sum:value",
    "kills": [],
    "logs": [],
}


def definition(width: int = 6, height: int = 6) -> dict:
    return {
        "version": 1,
        "board_w": width,
        "board_h": height,
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self", "config": {}},
            {"id": "food", "kind": "input", "input": "board.food", "config": {}},
            {
                "id": "extras",
                "kind": "input",
                "input": "extras",
                "config": {"fields": ["fatal_up", "fatal_down", "fatal_left", "fatal_right"]},
            },
            {"id": "stack", "kind": "concat", "config": {"axis": 0}},
            {"id": "conv", "kind": "conv2d", "config": {"filters": 8, "kernel": 3, "stride": 1, "padding": 1}},
            {"id": "act", "kind": "leaky_relu", "config": {"negative_slope": 0.01}},
            {"id": "flat", "kind": "flatten", "config": {}},
            {"id": "dense", "kind": "linear", "config": {"units": 16}},
            {"id": "act2", "kind": "leaky_relu", "config": {"negative_slope": 0.01}},
            {"id": "fuse", "kind": "concat", "config": {"axis": -1}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "out", "kind": "output", "config": {}},
        ],
        "edges": [
            {"from": "self", "to": "stack", "slot": 0},
            {"from": "food", "to": "stack", "slot": 1},
            {"from": "stack", "to": "conv", "slot": 0},
            {"from": "conv", "to": "act", "slot": 0},
            {"from": "act", "to": "flat", "slot": 0},
            {"from": "flat", "to": "dense", "slot": 0},
            {"from": "dense", "to": "act2", "slot": 0},
            {"from": "act2", "to": "fuse", "slot": 0},
            {"from": "extras", "to": "fuse", "slot": 1},
            {"from": "fuse", "to": "head", "slot": 0},
            {"from": "head", "to": "out", "slot": 0},
        ],
    }


def module_and_graph(width: int = 6, height: int = 6):
    spec = definition(width, height)
    module, _ids, _names = build(spec, width, height)
    return module, spec


def prefer(direction: tuple[int, int]) -> FrozenOpponent:
    """An opponent with its scores pinned: the named direction wins whenever it is offered."""
    module, spec = module_and_graph()
    head = module.ops["head"]
    assert isinstance(head, torch.nn.Linear)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[OUTPUT_ORDER.index(direction)] = 100.0
    return FrozenOpponent(module, 6, 6, label="pinned")


# ---------------------------------------------------------------- the far seat plays


def test_the_opponent_turns_instead_of_walking_into_the_wall():
    """The decisive case: one cell from the wall, heading into it.

    With no direction the engine keeps the snake straight and it dies on the next tick. The
    opponent is pinned to prefer right, so at the right-hand wall it has to pick something
    else - and the arena stays alive.
    """
    opponent = prefer(RIGHT)

    dying = create_versus(6, 6, seed=5, decay_every=100, step_cap=200)
    snake = dying.snakes[1]
    snake.cells = [(5, 3), (4, 3), (3, 3)]
    snake.direction = RIGHT
    # The old versus seat: keep going. Right is off the board, so it dies.
    resolve_tick(dying, [dying.snakes[0].direction, dying.snakes[1].direction])
    assert not dying.snakes[1].alive, "a snake that is only told to keep going dies at the wall"

    living = create_versus(6, 6, seed=5, decay_every=100, step_cap=200)
    snake = living.snakes[1]
    snake.cells = [(5, 3), (4, 3), (3, 3)]
    snake.direction = RIGHT
    move = opponent.act(living, 1)
    assert move != RIGHT, "right is fatal here; the opponent must not choose it"
    assert move in living.legal_directions(1)
    resolve_tick(living, [living.snakes[0].direction, move])
    assert living.snakes[1].alive, "the opponent's move has to be the one the engine takes"


def test_the_opponent_never_reverses_into_itself():
    arena = create_versus(6, 6, seed=11, decay_every=100, step_cap=500)
    opponent = prefer(UP)
    for _ in range(40):
        if not arena.snakes[1].alive:
            break
        move = opponent.act(arena, 1)
        reverse = (-arena.snakes[1].direction[0], -arena.snakes[1].direction[1])
        assert move != reverse
        assert move in arena.legal_directions(1) or not arena.legal_directions(1)
        resolve_tick(arena, [arena.snakes[0].direction, move])


def test_a_real_versus_batch_calls_the_opponent_and_keeps_it_alive():
    """One real PPO batch, with the opponent seat driven by a network.

    Counts the calls (the trainer must hand the far seat a move every tick) and records the
    last tick the opponent acted on: a straight-line snake at this spawn dies by tick four.
    """
    module, spec = module_and_graph()
    pinned = prefer(RIGHT)

    class Counting:
        def __init__(self, inner):
            self.inner = inner
            self.calls = 0
            self.last_tick = 0
            self.label = inner.label

        def act(self, arena, index=1):
            self.calls += 1
            self.last_tick = max(self.last_tick, arena.ticks)
            return self.inner.act(arena, index)

    opponent = Counting(pinned)
    trainer = PPOTrainer(
        module,
        program=PROGRAM,
        width=6,
        height=6,
        batch=8,
        mode="versus",
        rollout_ticks=24,
        seed=3,
        opponent=opponent,
    )
    trainer.reset()
    trainer.train_batch()

    assert opponent.calls > 0, "the trainer never asked the opponent for a move"
    assert opponent.calls >= 8 * 10, f"only {opponent.calls} calls for 8 arenas x 24 ticks"
    assert opponent.last_tick >= 10, (
        f"the opponent's snake was gone by tick {opponent.last_tick}; a straight line dies by 4"
    )


def test_the_learner_plays_both_seats():
    """Alternating spawns, so both sides of the matchup are trained."""
    module, _spec = module_and_graph()
    trainer = PPOTrainer(
        module,
        program=PROGRAM,
        width=6,
        height=6,
        batch=4,
        mode="versus",
        rollout_ticks=2,
        seed=1,
        opponent=prefer(RIGHT),
    )
    trainer.reset()
    heads = [tuple(arena.snakes[0].head) for arena in trainer.arenas]
    # 6x6 spawns: slot 0 is (1, 3) facing up, slot 1 is (4, 2) facing down.
    assert heads == [(1, 3), (4, 2), (1, 3), (4, 2)], heads


def test_self_versus_trains_from_both_seats():
    """Against itself both sides learn.

    The learner takes the far seat on alternate arenas, and the batch is built from that seat's
    observation - so the same network is trained by the trajectory of both snakes. A frozen
    copy of another model gets one side only, which is the other test below.
    """
    module, _spec = module_and_graph()
    trainer = PPOTrainer(
        module,
        program=PROGRAM,
        width=6,
        height=6,
        batch=6,
        mode="versus",
        rollout_ticks=4,
        seed=2,
        opponent=SelfOpponent(module, 6, 6),
    )
    trainer.reset()
    assert trainer.seats == [0, 1, 0, 1, 0, 1], trainer.seats
    seen: list[int] = []
    observe = trainer._observe_arena

    def spy(arena, index=0):
        seen.append(index)
        return observe(arena, index)

    trainer._observe_arena = spy  # type: ignore[method-assign]
    trainer.train_batch()
    assert set(seen) == {0, 1}, "one seat never produced a training observation"


def test_another_model_is_trained_from_the_learner_seat_only():
    """`random` is one side: the other model is not this job's to change."""
    module, _spec = module_and_graph()
    trainer = PPOTrainer(
        module,
        program=PROGRAM,
        width=6,
        height=6,
        batch=6,
        mode="versus",
        rollout_ticks=2,
        seed=2,
        opponent=prefer(RIGHT),
    )
    trainer.reset()
    assert trainer.seats == [0] * 6, trainer.seats


def test_without_an_opponent_the_far_seat_is_told_nothing():
    """The old behaviour, pinned: no opponent means no direction for snake 1."""
    module, _spec = module_and_graph()
    trainer = PPOTrainer(
        module,
        program=PROGRAM,
        width=6,
        height=6,
        batch=4,
        mode="versus",
        rollout_ticks=2,
        seed=1,
        opponent=None,
    )
    trainer.reset()
    heads = [tuple(arena.snakes[0].head) for arena in trainer.arenas]
    assert heads == [(1, 3)] * 4, "solo-seat play keeps the learner in slot 0"


# ------------------------------------------------------- a published model as opponent


def test_a_stored_public_state_plays_the_same_moves():
    """The `random` opponent's path: encoded tensors in, a frozen module out.

    This is the exact round trip the worker does - `decode_tensors` of a stored state, fed to
    the same graph - so a mismatch here is a mismatch in the job.
    """
    module, spec = module_and_graph()
    torch.manual_seed(4)
    for parameter in module.parameters():
        parameter.data.uniform_(-0.5, 0.5)

    stored = encode_tensors({name: tensor.detach().numpy() for name, tensor in module.state_dict().items()})
    loaded = from_state(spec, 6, 6, decode_tensors(stored), label="model 99")
    assert loaded.label == "model 99"

    reference = FrozenOpponent(module, 6, 6, label="reference")
    arena = create_versus(6, 6, seed=8, decay_every=100, step_cap=400)
    for _ in range(12):
        if not arena.snakes[1].alive:
            break
        assert loaded.act(arena, 1) == reference.act(arena, 1)
        resolve_tick(arena, [arena.snakes[0].direction, reference.act(arena, 1)])


def test_a_self_opponent_takes_the_learner_s_weights_on_refresh():
    module, _spec = module_and_graph()
    opponent = SelfOpponent(module, 6, 6)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(0.25)
    opponent.refresh(module)
    for name, tensor in module.state_dict().items():
        assert torch.equal(opponent.module.state_dict()[name], tensor), name


# --------------------------------------------------------------- more than one food


def test_a_versus_round_can_hold_more_than_one_food():
    arena = create_versus(6, 6, seed=2, decay_every=100, step_cap=400, foods=3)
    assert len(arena.foods) == 3
    plane = build_inputs(arena, 0, 6, 6)["board.food"][0]
    assert sum(plane) == 3, "the food plane must show every food, not just one"

    # Eat one and the board is topped back up rather than thinning out.
    head = arena.snakes[0].head
    arena.food = (head[0], head[1] - 1)  # pin one under the nose
    arena.foods.append(arena.foods[0])
    before = len(arena.foods)
    resolve_tick(arena, [UP, arena.snakes[1].direction])
    assert arena.snakes[0].food_eaten == 1
    assert len(arena.foods) == before
