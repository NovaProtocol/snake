"""The saved checkpoint must be the policy that earned the score.

Job 149 logged `batch 1: length avg 12.3` and exported an artifact beside it that played 3.5.
Both numbers were true: the batch's stats describe the policy *before* the optimiser step, and
the checkpoint was taken *after* it. So the run saved a network it had never measured, credited
it with a score it had not achieved, and a rollback or a publish would restore the wrong one.
"""

from __future__ import annotations

import torch

from trainer.batched import BatchedTrainer
from trainer.to_torch import build


def tiny_graph():
    """One plane, flattened, four scores: enough to take a real optimiser step."""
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


def _trainer(rate: float = 0.5) -> BatchedTrainer:
    module, _ids, _names = build(tiny_graph(), 8, 8)
    return BatchedTrainer(
        module, program={}, width=8, height=8, batch=4, learning_rate=rate, seed=3
    )


def test_the_reported_state_is_the_policy_that_played():
    trainer = _trainer()
    trainer.reset()
    before = {name: value.detach().clone() for name, value in trainer.module.state_dict().items()}

    stats = trainer.train_batch()

    assert stats.played_state is not None, "nothing was captured to checkpoint"
    assert set(stats.played_state) == set(before)
    for name, value in before.items():
        assert torch.equal(stats.played_state[name], value), f"{name} is not the played weights"


def test_the_module_has_moved_on_by_the_time_the_checkpoint_is_taken():
    """Without a move the test above would pass on a trainer that never updates."""
    trainer = _trainer()
    trainer.reset()
    before = {name: value.detach().clone() for name, value in trainer.module.state_dict().items()}

    trainer.train_batch()

    moved = [
        name
        for name, value in trainer.module.state_dict().items()
        if not torch.equal(value, before[name])
    ]
    assert moved, "the batch did not change any weight, so the checkpoint test proves nothing"
