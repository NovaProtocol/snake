"""Population training: many networks, one generation at a time, the losers replaced.

A single network trained on one batch after another can wander off and never come back. The
curve from job 88 shows it: five batches of progress, then a policy that spirals until it dies,
and the weights that produced the good batch are gone because every batch overwrites them.

A population keeps several of them. Each generation every network plays its own share of
arenas - the same arenas for all of them, so the only difference between two scores is the
policy - and the half that ate least is **replaced** by the half that ate most. Replaced means
copied: `load_state_dict`, weight for weight. There is no averaging here on purpose. Averaging
two policies produces a third policy that is worse than either, because the behaviour is in the
combination of weights, not in their mean.

What is selected on is **food**, not length. Length pays for circling in a small box, which is
exactly the failure it would reinforce.

The winner's optimiser state is kept and the loser's is reset: Adam's running moments describe
the trajectory of the weights they belong to, so carrying them across a copied network would
immediately push the copy back towards the loser's direction.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from trainer.batched import BatchStats, BatchedTrainer, GraphModule


@dataclass
class GenerationStats:
    """One generation: what every network scored, and who replaced whom."""

    generation: int = 0
    # Food eaten by each network, in slot order. The whole basis of the cull.
    food: list[int] = field(default_factory=list)
    # Mean life length per network, for the log line. Not used to select.
    length: list[float] = field(default_factory=list)
    # Slot indices that were copied into another slot this generation.
    replaced: list[tuple[int, int]] = field(default_factory=list)


class PopulationTrainer:
    """Wraps `population` independent `BatchedTrainer`s and culls between generations.

    It presents the same surface as `BatchedTrainer` - `train_batch`, `reset`, `episode`,
    `steps`, `module` - so the job runner does not branch on which one it is holding. `module`
    is always the best network seen, never a blend of them.
    """

    def __init__(
        self,
        module: GraphModule,
        *,
        program: dict[str, Any],
        width: int,
        height: int,
        batch: int,
        population: int,
        learning_rate: float = BatchedTrainer.DEFAULT_LEARNING_RATE,
        seed: int = 42,
        cull_every: int = 4,
        **kwargs: Any,
    ) -> None:
        self.size = max(1, min(int(population), max(1, batch)))
        # Batches per generation. Culling after every batch was measured and is too often: a
        # batch is only ~68 unit ticks at 128 arenas per network, so selection ran on a
        # difference that was mostly noise and the pool was replaced before any of it learned.
        # Four batches gives each network a few hundred steps to show what it can do.
        self.cull_every = max(1, int(cull_every))
        # Each network gets an equal share of the arenas. Total arenas stay at `batch`, so a
        # population costs the same memory and the same wall clock per tick as a single run.
        self.share = max(1, batch // self.size)
        self.batch = self.share * self.size
        self.seed = seed
        self.learning_rate = learning_rate
        self.rng = random.Random(seed)

        self.modules: list[GraphModule] = [copy.deepcopy(module) for _ in range(self.size)]
        self.trainers: list[BatchedTrainer] = [
            BatchedTrainer(
                own,
                program=program,
                width=width,
                height=height,
                batch=self.share,
                learning_rate=learning_rate,
                seed=seed + index * 7919,
                **kwargs,
            )
            for index, own in enumerate(self.modules)
        ]

        # Mean food per generation, per slot. The best mean is what `module` returns.
        self.scores: list[list[int]] = [[] for _ in range(self.size)]
        self.generations = 0
        # The last generation's food per network, which is what the cull scores on.
        self._generation_food: list[list[int]] = [[] for _ in range(self.size)]
        # The batch stats of the generation just played, kept so the cull and the log line
        # read the same numbers.
        self._last_network_stats: list[BatchStats] = []
        self._last = GenerationStats()
        # The seeds of the boards the current generation started on, so a caller can see that
        # every network played the same ones.
        self.last_seeds: list[int] = []
        # Counted here because the trainers' own counters are bypassed when they are reset
        # with explicit seeds for a fair generation.
        self.episode = 0

    # -- the surface the job runner uses ---------------------------------------------

    @property
    def module(self) -> GraphModule:
        """The network with the best mean food so far. Never an average."""
        if self.generations == 0:
            return self.modules[0]
        means = [sum(row) / len(row) if row else 0.0 for row in self.scores]
        return self.modules[max(range(self.size), key=lambda index: means[index])]

    @property
    def step_rate(self) -> float:
        return self.trainers[0].learning_rate

    def set_rate(self, rate: float) -> None:
        """The whole population moves together: the same rate is one of the things that makes
        the networks comparable."""
        for trainer in self.trainers:
            trainer.set_rate(rate)

    def restore(self, state: dict) -> None:
        """Put every network back to a saved state, and reset their optimisers.

        A population cannot be restored one network at a time: the copies exist to be compared,
        and leaving three of them in a collapsed state while one holds the best weights would
        have the cull compare a good policy against three broken ones, and it only keeps the
        half with the better food - so the broken ones would be replaced by the good one
        eventually but the generation in between would train four different policies at once.
        Everyone goes back, and Adam's moments go with them (they describe the weights they
        were built on).
        """
        for index, own in enumerate(self.modules):
            own.load_state_dict(state)
            self.trainers[index].optimiser = torch.optim.Adam(
                own.parameters(), lr=self.trainers[index].learning_rate
            )

    def set_progress(self, progress: float) -> None:
        """The entropy anneal is a schedule, so it is a property of the run, not of a network."""
        for trainer in self.trainers:
            trainer.set_progress(progress)

    @property
    def steps(self) -> int:
        return sum(trainer.steps for trainer in self.trainers)

    def reset(self, seeds: list[int] | None = None) -> None:
        for trainer in self.trainers:
            trainer.reset(seeds)

    def train_batch(self, max_ticks: int = 20_000) -> BatchStats:
        """One generation: every network plays the same boards, then the cull."""
        # Identical boards for every network, or the comparison is between luck and luck.
        seeds = [self.rng.getrandbits(32) for _ in range(self.share)]
        self.last_seeds = seeds
        for trainer in self.trainers:
            trainer.reset(seeds)

        per_network = [trainer.train_batch(max_ticks=max_ticks) for trainer in self.trainers]
        self._last_network_stats = per_network
        for index, stats in enumerate(per_network):
            self.scores[index].append(stats.food)
        self.episode += self.share * self.size
        self.generations += 1

        # Score the whole generation, not the batch that just ended, and only replace when
        # the generation is over.
        self._generation_food = [row[-self.cull_every:] for row in self.scores]
        replaced = (
            self._cull()
            if self.generations % self.cull_every == 0 and self.generations >= self.cull_every
            else []
        )
        self._last = GenerationStats(
            generation=self.generations,
            food=[stats.food for stats in per_network],
            length=[stats.mean_length for stats in per_network],
            replaced=replaced,
        )

        combined = BatchStats()
        for stats in per_network:
            combined.episodes += stats.episodes
            combined.ticks += stats.ticks
            combined.food += stats.food
            combined.rewards += stats.rewards
            combined.lengths.extend(stats.lengths)
            combined.steps += stats.steps
            # One rate for the population, so the largest displacement is the one that moved
            # furthest; summing them would double-count the same schedule.
            combined.displacement = max(combined.displacement, stats.displacement)
            combined.weight_delta = max(combined.weight_delta, stats.weight_delta)
            combined.grad_norm = max(combined.grad_norm, stats.grad_norm)
            combined.entropy_boost = max(combined.entropy_boost, stats.entropy_boost)
            combined.entropy_beta = max(combined.entropy_beta, stats.entropy_beta)
        if per_network:
            count = len(per_network)
            combined.adv_std = sum(stats.adv_std for stats in per_network) / count
            combined.entropy = sum(stats.entropy for stats in per_network) / count
            combined.value_loss = sum(stats.value_loss for stats in per_network) / count
        combined.complete = all(stats.complete for stats in per_network)
        return combined

    def last_generation(self) -> GenerationStats:
        return self._last

    # -- selection -------------------------------------------------------------------

    def _cull(self) -> list[tuple[int, int]]:
        """Copy the better half over the worse half, then reset the copies' optimiser."""
        scored = [sum(row) / max(1, len(row)) for row in self._generation_food]
        order = sorted(range(self.size), key=lambda index: scored[index], reverse=True)
        winners = order[: max(1, self.size // 2)]
        losers = order[len(winners):]

        replaced: list[tuple[int, int]] = []
        for position, loser in enumerate(losers):
            donor = winners[position % len(winners)]
            # A copy, weight for weight. Not an average, not a blend, not a partial update.
            self.modules[loser].load_state_dict(self.modules[donor].state_dict())
            trainer = self.trainers[loser]
            trainer.optimiser = torch.optim.Adam(
                trainer.module.parameters(), lr=trainer.learning_rate
            )
            replaced.append((donor, loser))
        return replaced

    def describe(self) -> str:
        rows = self.scores
        means = [sum(row) / len(row) if row else 0.0 for row in rows]
        best = max(range(self.size), key=lambda index: means[index])
        parts = " ".join(f"{index}:{means[index]:.0f}" for index in range(self.size))
        return f"generation {self.generations}, mean food {parts}, best slot {best}"
