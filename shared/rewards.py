from __future__ import annotations

from dataclasses import dataclass

from shared.models import RewardConfig

# Balance matters more than magnitude here. `space` is paid every tick, so a value near
# the step penalty turns survival into the dominant strategy: a snake that circles in the
# open would out-earn one that eats. Food must stay worth far more than a few hundred
# ticks of coasting, and the step penalty must be a real cost so dawdling loses.
DEFAULTS = {
    "food": 10.0,
    "death": -10.0,
    "step": -0.05,
    "space": 0.01,
    "win": 50.0,
    "max_steps_without_food": 200,
}


@dataclass(frozen=True)
class Rewards:
    food: float = DEFAULTS["food"]
    death: float = DEFAULTS["death"]
    step: float = DEFAULTS["step"]
    space: float = DEFAULTS["space"]
    win: float = DEFAULTS["win"]
    max_steps_without_food: int = DEFAULTS["max_steps_without_food"]

    @classmethod
    def from_row(cls, row: RewardConfig | None) -> "Rewards":
        if row is None:
            return cls()
        return cls(
            food=float(row.food),
            death=float(row.death),
            step=float(row.step),
            space=float(row.space),
            win=float(row.win),
            max_steps_without_food=int(row.max_steps_without_food),
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "food": self.food,
            "death": self.death,
            "step": self.step,
            "space": self.space,
            "win": self.win,
            "max_steps_without_food": self.max_steps_without_food,
        }


def step_reward(
    rewards: Rewards,
    *,
    ate: bool,
    died: bool,
    won: bool,
    reachable_ratio: float,
) -> float:
    """Solo reward: sparse events plus a small dense term for keeping space open."""
    total = rewards.step
    if ate:
        total += rewards.food
    if died:
        total += rewards.death
    if won:
        total += rewards.win
    total += rewards.space * reachable_ratio
    return total


def versus_reward(
    rewards: Rewards,
    *,
    ate: bool,
    died: bool,
    opponent_died: bool,
    tick: int,
    decay_every: int,
) -> float:
    """Versus reward: every tick costs a fraction of a food, so stalling loses."""
    total = 0.0
    if ate:
        total += rewards.food
    if died:
        total += rewards.death
    if opponent_died:
        total += rewards.win
    if decay_every > 0:
        total -= rewards.food / decay_every
    return total
