"""The learning-rate controller: raise it while it is working, cut it when it is not.

`BatchedTrainer.rate_for_run` divides a fixed displacement budget by the number of steps the
run was *planned* to take. That works for a run with an end date and cannot work for one
without: there is no length to divide by, and a rate that is right at batch 20 is far too high
at batch 200 once the weights are trained.

So an open-ended run needs a closed loop. The measurement is food eaten per life, which is the
one number that means the same thing at every stage of a policy - it is what the population
already selects on, for the same reason: length pays for circling.

The loop is deliberately the crudest thing that can work:

- Score each batch, keep an exponential average of it and of its own batch-to-batch noise.
- Improving past the noise: the rate is doing something. Hold it, and let the budget's usual
  decay handle refinement.
- Flat for `patience` batches: the step is too small to move the policy, so raise it by half.
- Worse than the best by more than the noise: the step was too big. Halve it. Two of those in a
  row means the policy itself is gone rather than noisy, so restore the best weights as well.

Every decision returns the number that caused it. A controller that cannot say why it moved is
indistinguishable from a schedule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Decision:
    """What the controller did with one batch, and why."""

    rate: float
    action: str
    why: str
    # Set when the caller should reload the best weights it has kept.
    restore: bool = False


@dataclass
class RateController:
    """A rate that follows the curve instead of a clock."""

    min_rate: float = 1e-5
    max_rate: float = 1e-3
    # How far a batch must beat the best before it counts as progress. In units of the score's
    # own batch-to-batch noise: 1.0 means "outside the jitter".
    noise_multiple: float = 1.0
    # Batches without progress before the rate is raised. Three is short enough to react and
    # long enough that one unlucky batch does not move it.
    patience: int = 3
    raise_by: float = 1.5
    cut_by: float = 0.5
    smooth: float = 0.3

    best: float = -math.inf
    smoothed: float = 0.0
    noise: float = 0.0
    since_progress: int = 0
    falls: int = 0
    batches: int = 0
    rate: float = 0.0
    # Every decision, for the model log. Bounded so a long run cannot grow it.
    trail: list[str] = field(default_factory=list)

    def start(self, rate: float) -> float:
        """The rate for the first batch, and the baseline the loop compares against."""
        self.rate = min(self.max_rate, max(self.min_rate, rate))
        self.best = -math.inf
        return self.rate

    def observe(self, food_per_life: float) -> Decision:
        """One batch's score in, one decision out."""
        self.batches += 1
        score = float(food_per_life)

        if self.batches == 1:
            self.smoothed = score
            self.noise = 0.0
            self.best = score
            return self._decide("start", f"first batch scored {score:.2f} food a life")

        # Track the smoothed curve and its own jitter, so "better" is measured against what
        # this run's batches do to each other rather than against a guess.
        gap = abs(score - self.smoothed)
        self.noise = (1.0 - self.smooth) * self.noise + self.smooth * gap
        self.smoothed = (1.0 - self.smooth) * self.smoothed + self.smooth * score
        band = max(self.noise, 1e-9) * self.noise_multiple

        if score > self.best + band:
            gain = score - self.best
            self.best = score
            self.since_progress = 0
            self.falls = 0
            # Hold the rate. Refinement is the budget's job; this loop only decides when the
            # step is no longer able to move the policy.
            return self._decide("hold", f"new best {score:.2f} (+{gain:.2f} over {band:.2f} band)")

        self.since_progress += 1

        # A drop past the band means the last step undid work, not that the batch was noisy.
        if score < self.best - band:
            self.falls += 1
            self.rate = max(self.min_rate, self.rate * self.cut_by)
            if self.falls >= 2:
                self.falls = 0
                self.since_progress = 0
                return self._decide(
                    "restore",
                    f"{score:.2f} against best {self.best:.2f}, {(1 - self.cut_by) * 100:.0f}% cut "
                    f"twice; reloading the best weights",
                    restore=True,
                )
            return self._decide(
                "cut",
                f"{score:.2f} is {self.best - score:.2f} under best {self.best:.2f} "
                f"(band {band:.2f}); rate halved",
            )

        self.falls = 0

        if self.since_progress >= self.patience:
            self.since_progress = 0
            raised = min(self.max_rate, self.rate * self.raise_by)
            grew = raised > self.rate
            self.rate = raised
            return self._decide(
                "raise" if grew else "cap",
                f"{self.patience} batches inside the {band:.2f} band around {self.best:.2f}; "
                + ("rate raised" if grew else "rate already at its ceiling"),
            )

        return self._decide(
            "hold",
            f"{score:.2f} inside the {band:.2f} band around best {self.best:.2f}",
        )

    def _decide(self, action: str, why: str, *, restore: bool = False) -> Decision:
        decision = Decision(rate=self.rate, action=action, why=why, restore=restore)
        self.trail.append(f"rate {self.rate:.2e} {action}: {why}")
        self.trail = self.trail[-40:]
        return decision


# Alias kept short for imports that read better as `Controller`.
Controller = RateController
