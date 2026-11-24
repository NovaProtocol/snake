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
    # Charged every tick the head can no longer reach its own tail. Losing the tail path
    # is the enclosure signal: the snake has started building a cavity it cannot escape.
    "tail": -0.5,
    # Retained for versus, where a hard food deadline keeps matches finite. Solo uses the
    # free-space budget instead, which scales with how much room is actually left.
    "max_steps_without_food": 0,
}


@dataclass(frozen=True)
class Rewards:
    food: float = DEFAULTS["food"]
    death: float = DEFAULTS["death"]
    step: float = DEFAULTS["step"]
    space: float = DEFAULTS["space"]
    win: float = DEFAULTS["win"]
    tail: float = DEFAULTS["tail"]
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
            "tail": self.tail,
            "max_steps_without_food": self.max_steps_without_food,
        }


def step_reward(
    rewards: Rewards,
    *,
    ate: bool,
    died: bool,
    won: bool,
    reachable_ratio: float,
    tail_open: bool = True,
) -> float:
    """Solo reward: sparse events plus dense terms for keeping the board open.

    `tail_open` is whether the head can still reach the snake's own tail. Charging for a
    closed tail is what pushes the policy out of cavities: it is the same idea as the
    flood-fill rule a hand-written safe snake uses, expressed as a reward instead of a
    filter, so the learner can trade it against food when it genuinely must.
    """
    total = rewards.step
    if ate:
        total += rewards.food
    if died:
        total += rewards.death
    if won:
        total += rewards.win
    total += rewards.space * reachable_ratio
    if not tail_open:
        total += rewards.tail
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
