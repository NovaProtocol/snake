"""The learning-rate controller: raise it while it is working, cut it when it is not.

`BatchedTrainer.rate_for_run` divides a fixed displacement budget by the number of steps the
run was *planned* to take. That works for a run with an end date and cannot work for one
without: there is no length to divide by, and a rate that is right at batch 20 is far too high
at batch 200 once the weights are trained.

So an open-ended run needs a closed loop. The measurement is food eaten per life, which is the
one number that means the same thing at every stage of a policy - it is what the population
already selects on, for the same reason: length pays for circling.

Three rules, and each one exists because the obvious version failed on a live run (job 98):

1. **Decide on the smoothed score, not the batch.** A single batch of 64 lives jumps by 10-25%
   on nothing but spawn luck and a cull. Judging each batch against the best cut the rate on
   every dip: fourteen cuts against five raises, down to the floor at 1e-5, where the weights
   moved by 0.04 a batch and learning stopped. The smoothed line moves a fraction of a dip, so
   a bump stays a bump.
2. **A cut needs two batches, not one.** One batch below the noise band is what noise is.
3. **A restore puts the rate back too.** Reloading the best weights at the rate that just
   failed is a loop that can only lose; the rate that *produced* the best is the one worth
   retrying.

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
    # How far the smoothed score must beat the best before it counts as progress, in units of
    # the score's own batch-to-batch noise. 1.0 means "outside the jitter".
    noise_multiple: float = 1.0
    # And never less than this fraction of the best, so a nearly flat run cannot call a
    # rounding difference progress. Measured on job 98: the jitter was 10-25% of the score.
    band_floor: float = 0.12
    # Batches without progress before the rate is raised. Three is short enough to react and
    # long enough that one unlucky batch does not move it.
    patience: int = 3
    raise_by: float = 1.5
    cut_by: float = 0.5
    # How far the smoothing leans on the newest batch. Low on purpose: this line is a trend,
    # and the point is that it does not inherit one batch's luck.
    smooth: float = 0.2

    best: float = -math.inf
    best_rate: float = 0.0
    smoothed: float = 0.0
    noise: float = 0.0
    since_progress: int = 0
    below: int = 0
    batches: int = 0
    rate: float = 0.0
    trail: list[str] = field(default_factory=list)

    def start(self, rate: float) -> float:
        """The rate for the first batch, and the baseline the loop compares against."""
        self.rate = min(self.max_rate, max(self.min_rate, rate))
        self.best_rate = self.rate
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
            self.best_rate = self.rate
            return self._decide("start", f"first batch scored {score:.2f} food a life")

        # Track the trend and how far one batch strays from it. Both on the raw score, so the
        # band describes the jitter this run actually has.
        self.noise = (1.0 - self.smooth) * self.noise + self.smooth * abs(score - self.smoothed)
        self.smoothed = (1.0 - self.smooth) * self.smoothed + self.smooth * score
        band = max(
            self.noise * self.noise_multiple,
            self.band_floor * max(1.0, abs(self.best)),
        )

        if self.smoothed > self.best + band:
            gain = self.smoothed - self.best
            self.best = self.smoothed
            # The rate that earns a new best is the rate worth returning to after a fall.
            self.best_rate = self.rate
            self.since_progress = 0
            self.below = 0
            return self._decide(
                "hold",
                f"trend {self.smoothed:.2f} is a new best (+{gain:.2f} over the {band:.2f} band)",
            )

        if self.smoothed < self.best - band:
            self.below += 1
            if self.below == 1:
                # One batch under the band is what noise looks like. Wait for the second.
                return self._decide(
                    "hold",
                    f"trend {self.smoothed:.2f} under best {self.best:.2f} by "
                    f"{self.best - self.smoothed:.2f} (band {band:.2f}); one batch is not a fall",
                )
            self.rate = max(self.min_rate, self.rate * self.cut_by)
            if self.below >= 3:
                # Two cuts deep and still under the band: the policy went somewhere worse, so
                # go back to the weights that scored the best, at the rate that made them.
                self.below = 0
                self.since_progress = 0
                previous = self.rate
                self.rate = min(self.max_rate, max(self.min_rate, self.best_rate))
                return self._decide(
                    "restore",
                    f"trend {self.smoothed:.2f} still {self.best - self.smoothed:.2f} under best "
                    f"{self.best:.2f} after a cut ({previous:.1e}); reloading the best weights at "
                    f"{self.rate:.1e}",
                    restore=True,
                )
            return self._decide(
                "cut",
                f"trend {self.smoothed:.2f} is {self.best - self.smoothed:.2f} under best "
                f"{self.best:.2f} (band {band:.2f}) twice; rate halved",
            )

        self.below = 0
        self.since_progress += 1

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
            f"trend {self.smoothed:.2f} inside the {band:.2f} band around best {self.best:.2f}",
        )

    def _decide(self, action: str, why: str, *, restore: bool = False) -> Decision:
        decision = Decision(rate=self.rate, action=action, why=why, restore=restore)
        self.trail.append(f"rate {self.rate:.2e} {action}: {why}")
        self.trail = self.trail[-40:]
        return decision


# Alias kept short for imports that read better as `Controller`.
Controller = RateController
