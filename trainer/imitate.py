"""Imitation: teach the network the hand-written teacher's moves before any reinforcement.

The measured problem this exists for: on a 20x20 board, a randomly initialised policy dies in
about four ticks, so a reward that pays for food is almost never collected. Twenty batches of
PPO over 1024 arenas left a uniform policy at length 3.07 - there is nothing to reinforce,
because the policy has to survive for a hundred ticks before a bite is even likely. The same
run with a positive per-tick shaping term learned to circle for ever instead.

The teacher in `shared/bench/teacher.py` already solves it: flood fill to keep room, shortest
path to the food, measured at length 29.02 over 20 seeds. Supervised imitation is a much
easier problem than reinforcement - one forward pass per tick, a cross-entropy target, and no
credit assignment across time - so the policy starts from a network that plays, and the
reinforcement phase only has to improve it.

Cross-entropy is taken over the moves the engine offers, minus the reversal, with the same
mask the rollout uses. That matters: the teacher's move is always one of those, so the
network never learns to prefer a move it will never be allowed to make.

Fitting the teacher's own states is not enough on its own. Measured: 77% agreement on teacher
states, and the model still played 3.10 length with 0.1 food a life - it had learned the
teacher's moves in the teacher's positions and nothing about recovering once it drifted out
of them, which on a 20x20 board is immediately and permanently. So the later rounds drive the
board with the *student* (half the moves at first, then more of them) and label each state
with the teacher: DAgger. The states it trains on are then the states it actually reaches.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

import torch
from torch.nn import functional as F

from shared.bench.teacher import teacher_move
from shared.engine.arena import OUTPUT_ORDER
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo


def _policy_move(trainer: Any, arena: Any) -> tuple[int, int]:
    """The student's own greedy move, masked the way the benchmark masks it."""
    observation = trainer._observe_arena(arena)
    with torch.no_grad():
        logits = trainer._policy([observation])[0]
    legal = arena.choosable_directions(0)
    if not legal:
        return arena.snakes[0].direction
    return max(legal, key=lambda direction: float(logits[OUTPUT_ORDER.index(direction)]))


def _collect(
    trainer: Any,
    arenas: int,
    seed: int,
    max_ticks: int,
    mix: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[list, list, list]:
    """Play `arenas` boards and record the teacher's move at every state reached.

    `mix` is the chance a move is the teacher's own. 1.0 is pure teacher states; below that
    the student drives and the teacher only labels, which is what puts the student's own
    mistakes into the training set.
    """
    observations: list[list] = []
    actions: list[int] = []
    headings: list[int] = []
    chooser = rng or random.Random(seed)
    live = [
        create_solo(trainer.width, trainer.height, seed + index, step_cap=max_ticks)
        for index in range(arenas)
    ]
    for _ in range(max_ticks):
        for slot, arena in enumerate(live):
            if arena.done or not arena.snakes[0].alive:
                continue
            observations.append(trainer._observe_arena(arena))
            headings.append(OUTPUT_ORDER.index(arena.snakes[0].direction))
            best = teacher_move(arena, 0)
            actions.append(OUTPUT_ORDER.index(best))
            if mix < 1.0 and chooser.random() > mix:
                move = _policy_move(trainer, arena)
            else:
                move = best
            resolve_tick(arena, [move])
        if all(arena.done or not arena.snakes[0].alive for arena in live):
            break
    return observations, actions, headings


def _fit(
    trainer: Any,
    observations: list,
    actions: list[int],
    headings: list[int],
    epochs: int,
    minibatch: int = 256,
) -> float:
    """Cross-entropy on the teacher's move, over the legal (non-reversing) moves."""
    if not observations:
        return float("nan")
    count = len(observations)
    picked = torch.tensor(actions, dtype=torch.long)
    rows = torch.arange(count)
    last = float("nan")
    for _epoch in range(epochs):
        order = torch.randperm(count)
        for start in range(0, count, minibatch):
            index = order[start : start + minibatch]
            batch_rows = [observations[int(i)] for i in index]
            batch_headings = [headings[int(i)] for i in index]
            logits = trainer._masked_scores(trainer._policy(batch_rows), batch_headings)
            loss = F.cross_entropy(logits, picked[index])
            trainer.optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(trainer.module.parameters()), trainer.MAX_GRAD_NORM)
            trainer.optimiser.step()
            last = loss.item()
    del rows
    return last


def teacher_warm_start(
    trainer: Any,
    *,
    rounds: int = 30,
    arenas: int = 16,
    epochs: int = 4,
    seed: int = 1,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Supervised warm start. Returns what it fitted, for the job's console line.

    `rounds` rounds of "play sixteen boards, then fit what the teacher did". Each round is a
    fresh set of boards, so the network sees the whole range of positions it will meet rather
    than overfitting one opening.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    total = 0
    losses: list[float] = []
    for round_index in range(max(1, rounds)):
        # The first third is the teacher's own states, which is the fastest way to learn to
        # play at all. After that the student drives more and more of the board, so the
        # training set covers the positions it actually reaches once it starts choosing.
        progress = round_index / max(1, rounds - 1)
        mix = 1.0 if progress < 0.34 else (1.0 - (progress - 0.34) / 0.66 * 0.8)
        observations, actions, headings = _collect(
            trainer,
            arenas=arenas,
            seed=seed + round_index * 977 + rng.randrange(64),
            max_ticks=600,
            mix=mix,
            rng=rng,
        )
        loss = _fit(trainer, observations, actions, headings, epochs=epochs)
        total += len(observations)
        if math.isfinite(loss):
            losses.append(loss)
        if on_log is not None and (round_index % 5 == 0 or round_index == rounds - 1):
            on_log(
                f"imitation {round_index + 1} of {rounds}: {len(observations)} decisions, "
                f"loss {loss:.4f}, {mix:.0%} teacher moves"
            )
    return {
        "rounds": rounds,
        "decisions": total,
        "loss": losses[-1] if losses else None,
        "first_loss": losses[0] if losses else None,
    }
