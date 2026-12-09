"""The DQN trainer's invariants, each one a way it could quietly learn nothing.

These are the four things that were wrong or nearly wrong while building it: an encoder that
disagrees with the one serving play, a reversal that can be chosen or maximised into, a
transition that carries value through a death, and a target network that moves as fast as the
online one (which makes the target chase itself).
"""

from __future__ import annotations

import random

import numpy as np
import torch

from shared.engine.arena import DOWN, LEFT, OUTPUT_ORDER, RIGHT, UP
from shared.engine.observe import build_inputs
from shared.engine.spawn import create_solo
from trainer.batched import BatchStats
from trainer.dqn import DQNTrainer
from trainer.replay import Board, Replay, Transition, mask_reverse, reverse_index
from trainer.to_torch import build

PROGRAM = {
    "version": 1,
    "ops": [
        {"out": "ate:ate", "kind": "read", "args": [], "config": {"subject": "game", "field": "ate"}},
        {"out": "one:value", "kind": "constant", "args": [], "config": {"value": 1}},
        {"out": "zero:value", "kind": "constant", "args": [], "config": {"value": 0}},
        {"out": "pay:value", "kind": "if", "args": ["ate:ate", "one:value", "zero:value"], "config": {}},
        {"out": "final:value", "kind": "clamp", "args": ["pay:value"], "config": {"min": -1, "max": 1}},
    ],
    "reward": "final:value",
    "kills": [],
    "logs": [],
    "name": "test",
}


def tiny_graph():
    """The smallest graph the schema accepts: one plane, flattened, four scores."""
    return {
        "nodes": [
            {"id": "self", "kind": "input", "input": "board.self", "config": {}},
            {"id": "flat", "kind": "flatten", "config": {}},
            {"id": "head", "kind": "linear", "config": {"units": 4}},
            {"id": "scores", "kind": "output", "config": {}},
        ],
        "edges": [
            {"to": "flat", "from": "self", "slot": 0},
            {"to": "head", "from": "flat", "slot": 0},
            {"to": "scores", "from": "head", "slot": 0},
        ],
    }


def test_the_compact_board_rebuilds_the_same_observation():
    """Training on one encoding and serving another is the failure that looks like success."""
    arena = create_solo(20, 20, 7, step_cap=4000)
    for _ in range(9):
        arena.record_history()
        from shared.engine.rules import resolve_tick

        resolve_tick(arena, [arena.snakes[0].direction])

    live = build_inputs(arena, 0, 20, 20)
    restored = build_inputs(Board.capture(arena, 0).rebuild(20, 20), 0, 20, 20)
    assert set(live) == set(restored)
    for name in live:
        assert np.array_equal(
            np.asarray(live[name][0], dtype=np.float32),
            np.asarray(restored[name][0], dtype=np.float32),
        ), name


def test_the_reversal_is_masked_and_never_the_argmax():
    assert OUTPUT_ORDER == (UP, DOWN, LEFT, RIGHT)
    left = OUTPUT_ORDER.index(LEFT)
    right = OUTPUT_ORDER.index(RIGHT)

    # Heading RIGHT makes LEFT the reversal, and LEFT scores highest here.
    masked = mask_reverse([0.1, 0.2, 9.0, 0.3], OUTPUT_ORDER.index(RIGHT))
    assert masked[left] == float("-inf")
    assert max(range(4), key=lambda i: masked[i]) == right
    assert reverse_index(OUTPUT_ORDER.index(RIGHT)) == left

    # And with the heading reversed, the mask moves with it.
    other = mask_reverse([0.1, 0.2, 9.0, 9.5], OUTPUT_ORDER.index(LEFT))
    assert other[right] == float("-inf")
    assert max(range(4), key=lambda i: other[i]) == left
    assert reverse_index(OUTPUT_ORDER.index(DOWN)) == OUTPUT_ORDER.index(UP)


def test_the_buffer_is_fifo_and_never_repeats_a_sample():
    buffer = Replay(3)
    for index in range(5):
        board = Board(b"", 1, None, index, 10, 0.0, 0)
        buffer.push(Transition(board, 0, float(index), board, False))
    assert len(buffer) == 3
    assert [item.reward for item in buffer._items] == [2.0, 3.0, 4.0]
    sample = buffer.sample(10, random.Random(0))
    assert len(sample) == 3
    assert len({id(item) for item in sample}) == 3


def test_a_terminal_transition_carries_no_future():
    torch.manual_seed(0)
    module, _inputs, _outputs = build(tiny_graph(), 6, 6)
    trainer = DQNTrainer(
        module, program=PROGRAM, width=6, height=6, batch=8, seed=1, capacity=512
    )
    trainer.reset()
    trainer.train_batch()
    terminal = [item for item in trainer.buffer._items if item.done]
    assert terminal, "a batch of eight snakes on a 6x6 board must produce deaths"
    for item in terminal:
        assert item.next_state is item.state


def test_the_target_network_moves_only_by_the_soft_update():
    torch.manual_seed(0)
    module, _inputs, _outputs = build(tiny_graph(), 6, 6)
    trainer = DQNTrainer(
        module, program=PROGRAM, width=6, height=6, batch=8, seed=1, capacity=512
    )
    before = [parameter.detach().clone() for parameter in trainer.target.parameters()]
    trainer.reset()
    trainer.train_batch()
    assert trainer.steps > 0, "the batch must have taken at least one gradient step"
    with torch.no_grad():
        moved = [
            float((now - previous).abs().sum())
            for previous, now in zip(before, trainer.target.parameters(), strict=False)
        ]
    with torch.no_grad():
        online = [
            float((now - previous).abs().sum())
            if (now - previous).shape == previous.shape
            else 0.0
            for previous, now in zip(before, trainer.module.parameters(), strict=False)
        ]
    assert sum(moved) > 0.0, "the soft update must have moved the target"
    assert sum(moved) < sum(online), "the target must lag the online network"


def test_a_batch_reports_the_fields_the_page_reads():
    torch.manual_seed(0)
    module, _inputs, _outputs = build(tiny_graph(), 6, 6)
    trainer = DQNTrainer(
        module, program=PROGRAM, width=6, height=6, batch=8, seed=1, capacity=512
    )
    trainer.reset()
    stats = trainer.train_batch()
    assert isinstance(stats, BatchStats)
    assert stats.episodes == 8
    assert len(stats.lengths) >= stats.episodes
    assert 0.0 <= trainer.epsilon <= 1.0
