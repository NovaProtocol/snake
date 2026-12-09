"""A policy must not be able to freeze itself.

Model 26 answered "right" to sixty different boards. Its logits were 88 apart, so the softmax
was a hard argmax and the gradient through it was zero - the entropy weight could be raised by
32x and still not move it. These checks pin the guard that stops that.
"""

from __future__ import annotations

import json
from typing import ClassVar

import pytest
import torch

from shared.extras import DEFAULT_EXTRAS
from trainer.batched import BatchedTrainer
from trainer.logits import bounded
from trainer.ppo import PPOTrainer
from trainer.to_torch import build

PROGRAM = {
    "version": 1,
    "ops": [
        {"out": "tick:value", "kind": "constant", "args": [], "config": {"value": 0.01}},
    ],
    "reward": "tick:value",
    "kills": [],
    "logs": [],
    "name": "alive",
}

DEFINITION = {
    "version": 1,
    "board_w": 8,
    "board_h": 8,
    "nodes": [
        {"id": "self", "kind": "input", "input": "board.self"},
        {"id": "flat", "kind": "flatten"},
        {"id": "hidden", "kind": "linear", "config": {"units": 16}},
        {"id": "act", "kind": "relu"},
        {"id": "extras", "kind": "input", "input": "extras", "config": {"fields": list(DEFAULT_EXTRAS)}},
        {"id": "ed", "kind": "linear", "config": {"units": 8}},
        {"id": "ea", "kind": "relu"},
        {"id": "merge", "kind": "concat", "config": {"axis": -1}},
        {"id": "out", "kind": "linear", "config": {"units": 4}},
        {"id": "scores", "kind": "output"},
    ],
    "edges": [
        {"from": "self", "to": "flat"},
        {"from": "flat", "to": "hidden"},
        {"from": "hidden", "to": "act"},
        {"from": "extras", "to": "ed"},
        {"from": "ed", "to": "ea"},
        {"from": "act", "to": "merge"},
        {"from": "ea", "to": "merge"},
        {"from": "merge", "to": "out"},
        {"from": "out", "to": "scores"},
    ],
}


def trainer() -> BatchedTrainer:
    module, _, _ = build(json.loads(json.dumps(DEFINITION)), 8, 8)
    made = BatchedTrainer(
        module, program=PROGRAM, width=8, height=8, batch=8, seed=3
    )
    made.reset()
    return made


def _saturate(made: BatchedTrainer, span: float = 80.0) -> None:
    """Drive the output layer until one move is certain, the way 26 got there."""
    with torch.no_grad():
        weights = dict(made.module.named_parameters())
        for parameter in made.module.parameters():
            parameter.zero_()
        last = weights["ops.out.weight"]
        last.zero_()
        with torch.no_grad():
            last[0, 0] = span  # up, always
            last[1, 0] = -span
        weights["ops.out.bias"].zero_()
        # A constant activation into the output layer, so the huge weight has something to
        # multiply: zero everything else and the module answers four equal scores.
        with torch.no_grad():
            weights["ops.hidden.bias"].fill_(1.0)


def test_the_bound_leaves_a_healthy_policy_untouched():
    made = trainer()
    logits = torch.tensor([[0.5, -0.2, 1.0, 0.1]])
    bounded = made._bounded_logits(logits)
    # Recentring moves every score by the same amount, which softmax cannot see.
    assert torch.allclose(torch.softmax(bounded, 1), torch.softmax(logits, 1), atol=1e-6)


def test_the_bound_survives_a_runaway_policy():
    made = trainer()
    logits = torch.tensor([[80.0, -80.0, 0.0, 0.0]])
    bounded = made._bounded_logits(logits)
    span = float(bounded.max() - bounded.min())
    assert span <= made.LOGIT_RANGE + 1e-4, span
    # Decisive but not dead: still a strong preference...
    probabilities = torch.softmax(bounded, dim=1)
    assert float(probabilities.max()) > 0.7
    # ...and the entropy is still far enough from zero for a gradient to exist.
    assert float(-(probabilities * probabilities.log()).sum()) > 0.1


def test_the_bound_keeps_the_argmax():
    made = trainer()
    logits = torch.tensor([[80.0, -80.0, 5.0, 0.0]])
    assert int(made._bounded_logits(logits).argmax()) == int(logits.argmax())


def test_the_bound_has_a_gradient_at_saturation():
    made = trainer()
    logits = torch.tensor([[80.0, -80.0, 0.0, 0.0]], requires_grad=True)
    bounded = made._bounded_logits(logits)
    entropy = -(torch.softmax(bounded, dim=1) * torch.log_softmax(bounded, dim=1)).sum()
    entropy.backward()
    assert logits.grad is not None
    assert float(logits.grad.abs().sum()) > 0.0, "a saturated policy must still have a gradient"


def test_a_frozen_module_is_still_learnable():
    """The end-to-end claim: a module that answers one move everywhere still gets trained."""
    made = trainer()
    _saturate(made)
    observations = [made._observe(0), made._observe(1)]
    stacked = [
        torch.from_numpy(__import__("numpy").stack([obs[i] for obs in observations]))
        for i in range(len(observations[0]))
    ]

    with torch.no_grad():
        raw = made.module(*stacked)
    raw_probabilities = torch.softmax(raw, 1)
    raw_entropy = float(-(raw_probabilities * torch.log_softmax(raw, 1)).sum(1).mean())
    assert raw_entropy < 0.01, f"the fixture is not saturated: {raw_entropy:.4f}"
    assert int(raw.argmax(dim=1).unique().numel()) == 1, "one move everywhere, as in model 26"

    with torch.no_grad():
        trained = made._forward(observations)
    trained_probabilities = torch.softmax(trained, 1)
    trained_entropy = float(
        -(trained_probabilities * torch.log_softmax(trained, 1)).sum(1).mean()
    )
    assert trained_entropy > 0.1, (
        f"the training path still hands over a dead softmax: {trained_entropy:.4f}"
    )

    before = {name: tensor.detach().clone() for name, tensor in made.module.named_parameters()}
    made.train_batch()
    moved = sum(
        float((tensor.detach() - before[name]).abs().sum())
        for name, tensor in made.module.named_parameters()
    )
    assert moved > 0.0, "a batch from a saturated policy moved no weights"


def test_ppo_scores_are_bounded_too():
    """Job 140's control arm saturated: entropy 0.178 with the weights still moving."""
    module, _, _ = build(json.loads(json.dumps(DEFINITION)), 8, 8)
    made = PPOTrainer(module, program=PROGRAM, width=8, height=8, batch=8, seed=3)
    made.reset()

    weights = dict(module.named_parameters())
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()
        weights["ops.out.weight"][0, 0] = 80.0
        weights["ops.hidden.bias"].fill_(1.0)

    observations = [made._observe_arena(made.arenas[0])]
    with torch.no_grad():
        raw = made.module(*made._stack(observations))
        scores = made._policy(observations)
    assert float(raw.max() - raw.min()) > 40.0, "the fixture did not saturate"
    assert float(scores.max() - scores.min()) <= PPOTrainer.LOGIT_RANGE + 1e-4
    probabilities = torch.softmax(scores, 1)
    entropy = float(-(probabilities * torch.log_softmax(scores, 1)).sum())
    assert entropy > 0.1, f"PPO hands the optimiser a dead softmax: entropy {entropy:.4f}"


def test_the_helper_keeps_a_gradient_at_the_limit():
    logits = torch.tensor([[80.0, -80.0, 0.0, 0.0]], requires_grad=True)
    out = bounded(logits)
    entropy = -(torch.softmax(out, 1) * torch.log_softmax(out, 1)).sum()
    entropy.backward()
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum()) > 0.0


def test_a_starved_ppo_rate_climbs_back():
    """Three live runs stalled with KL at 0 after rollbacks drove the rate to the floor."""
    module, _, _ = build(json.loads(json.dumps(DEFINITION)), 8, 8)
    made = PPOTrainer(module, program=PROGRAM, width=8, height=8, batch=8, seed=3)
    made.set_rate(1e-4)
    made.last_kl = 0.0
    made.adjust_rate_for_kl()
    assert made.learning_rate > 1e-4, made.learning_rate
    assert made.learning_rate <= PPOTrainer.MAX_RATE


def test_a_healthy_rate_is_left_alone():
    module, _, _ = build(json.loads(json.dumps(DEFINITION)), 8, 8)
    made = PPOTrainer(module, program=PROGRAM, width=8, height=8, batch=8, seed=3)
    made.set_rate(5e-4)
    made.last_kl = PPOTrainer.TARGET_KL  # dead centre of the band
    made.adjust_rate_for_kl()
    assert made.learning_rate == pytest.approx(5e-4)


def test_rollback_does_not_halve_a_rate_ppo_owns():
    """`apply_rollback` halved PPO's rate under its own controller, and it never recovered."""
    from trainer.jobs import apply_rollback

    module, _, _ = build(json.loads(json.dumps(DEFINITION)), 8, 8)
    made = PPOTrainer(module, program=PROGRAM, width=8, height=8, batch=8, seed=3)
    made.set_rate(1e-3)
    snapshot = {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}

    class Job:
        console: ClassVar[list] = []

    for _ in range(3):
        apply_rollback(
            Job(), made, module, snapshot,
            best_score=1.0, best_length=3.0, food_per_life=0.1, streak=0, rate=1e-3,
        )

    assert made.learning_rate == pytest.approx(1e-3), made.learning_rate
