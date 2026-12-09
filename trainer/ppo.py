"""PPO with GAE over the user's graph and the user's reward program.

Why this exists. The per-tick trainer (`trainer/batched.py`) learns from `r_t - V(s_t)`: the
advantage of a move against the value of *that* position for *that* tick. Nothing that pays off
twenty ticks later carries a gradient through it, and on a 400-cell board almost everything that
matters is twenty ticks away. Measured consequence: a policy climbs to 10-14 length in forty
batches and sits there for two hundred more.

So this trainer keeps the same two user-owned inputs - the graph is the policy, the compiled
program is the reward - and changes only the estimator: a 128-tick rollout per arena, GAE with
lambda 0.95, and clipped policy updates over four epochs. Returns reach backwards, so a death
fifty ticks later now charges the opening that caused it.

Deliberate differences from the legacy trainer, each with a reason:

* **The reversal is masked.** Four scores exist because the graph contract says so, but the
  180-degree move is illegal. Masking it to -inf before the softmax means no probability mass is
  spent on an impossible action and entropy is measured over `ln 3`, not `ln 4` - every entropy
  target in nats was 26% wrong without this.
* **The critic is trainer-owned.** It reads the observation planes and the extras directly, with
  a small convolution, instead of 17 hand-built features. A user cannot edit it, so a weak graph
  degrades the policy and not the baseline. Explained variance is logged; if it stays near zero
  the critic is the bug, not the policy.
* **Entropy is a target with a controller**, not an annealed weight times a capped boost. The
  coefficient moves on the gap to the target, in both directions, with a ceiling.
* **The rate follows KL**, not a displacement budget. KL is what clip ratio actually measures, so
  it adapts to any model size without a hand-tuned constant.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from shared.engine.arena import OUTPUT_ORDER, Arena
from shared.engine.observe import build_inputs
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo, create_versus
from trainer.batched import BatchStats
from trainer.logits import bounded
from trainer.program import ProgramRunner
from trainer.replay import reverse_index
from trainer.to_torch import GraphModule


class ObservationCritic(torch.nn.Module):
    """V(s) from the observation itself.

    The legacy critic used `state_features`: length, head position, wall distance, food delta.
    That vector cannot see the shape of the body, so it cannot tell an open board from the same
    board with a wall of snake across it - and telling those apart is the whole job of predicting
    the value of a position in snake. This one looks at the planes.
    """

    def __init__(self, channels: int, height: int, width: int, extra: int) -> None:
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(channels, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
        )
        flat = 64 * height * width
        self.body = torch.nn.Sequential(
            torch.nn.Linear(flat + extra, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 1),
        )

    def forward(self, planes: torch.Tensor, extras: torch.Tensor) -> torch.Tensor:
        return self.body(torch.cat((self.conv(planes), extras), dim=1)).squeeze(-1)


@dataclass
class Rollout:
    """One batch of experience, flattened and ready to be cut into minibatches."""

    actions: torch.Tensor
    logprobs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    headings: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    observations: list[list[np.ndarray]]
    lengths: list[int]
    food: int
    episodes: int
    ticks: int


class PPOTrainer:
    # Rollout length per arena. 128 measured better per tick on 6x6 in the long run, but a
    # 512-arena 128-tick batch did not finish in 25 minutes on the training host, and a run that
    # cannot produce a batch produces no curve. At 64 ticks and 256 arenas a batch is 16,384
    # samples, four times cheaper, and 6x6 reached 4.75 length at 491k ticks against 3.9 for the
    # 128-tick version at the same tick count. More batches beats longer rollouts at this budget.
    ROLLOUT_TICKS = 64
    GAMMA = 0.99
    LAMBDA = 0.95
    # Two passes, not four. The update passes are the dominant cost of a batch - measured at
    # 137 s per 256-arena batch on 20x20 with four - and halving them halves the wall clock of
    # a run whose verdict depends on reaching 200 batches before the day ends. The 6x6 curve at
    # two epochs is measured alongside the change, not assumed.
    EPOCHS = 2
    # Minibatches are sized, not counted. A fixed count of four made the minibatch grow with the
    # rollout, and the activation of one update pass is what owns the memory: at 20x20 and 512
    # arenas, four minibatches peaked at 3.5 GB - more than the 3 GB the container has - while
    # 512-sample minibatches peaked at 1.0 GB. It also learns faster, measured on both boards.
    MINIBATCH_SIZE = 512
    MINIBATCHES_MIN = 4
    MINIBATCHES_MAX = 32
    CLIP = 0.2
    # Approximate KL per update that the rate controller aims at, and the band it tolerates.
    TARGET_KL = 0.015
    KL_HIGH = 2.0
    KL_LOW = 0.5
    # Below this the update has effectively stopped: nothing is being learned and the policy
    # only drifts with the minibatch noise.
    KL_STARVED = 0.1
    KL_ABORT = 3.0
    RATE_DOWN = 1.5
    # Slow up, fast down. KL per batch is noisy, so raising on a single quiet batch ratchets:
    # at x1.1 a run reached 2.4e-3 in thirty batches and its food collapsed from 287 to 5. The
    # ceiling is the one this project measured elsewhere - 3e-3 destroyed a policy outright.
    RATE_UP = 1.02
    MIN_RATE = 1e-5
    LOGIT_RANGE = 4.0
    # The KL controller owns this rate; `apply_rollback` must not halve underneath it.
    steers_own_rate = True
    MAX_RATE = 1e-3
    DEFAULT_LEARNING_RATE = 3e-4
    MAX_GRAD_NORM = 0.5
    # The critic's own output is part of its next target, through the bootstrap. Unbounded, that
    # is positive feedback: job 108 ran 120 batches with the value loss at 1e2 to 1e20 and the
    # advantage spread at 5.9e9, and the score sat at 12 the whole time. Advantages are
    # normalised, so the scale was invisible in the policy but the direction was noise.
    VALUE_CLIP = 50.0
    # Entropy target as a fraction of ln(3): a third of a uniform choice early, less later.
    ENTROPY_START_FRACTION = 0.6
    ENTROPY_END_FRACTION = 0.25
    ALPHA_START = 0.01
    ALPHA_MAX = 0.1
    # Never zero: alpha is the only force that can pull a committed policy back, and a run
    # that reached entropy 0.49 with alpha at 0.0000 had nothing left to pull with.
    ALPHA_MIN = 5e-4
    ALPHA_STEP = 1.5
    # Inside a 128-tick rollout, so the page sees movement within a batch that takes minutes.
    PROGRESS_EVERY = 16

    def __init__(
        self,
        module: GraphModule,
        *,
        program: dict[str, Any],
        width: int,
        height: int,
        batch: int,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        seed: int = 42,
        mode: str = "solo",
        decay_every: int = 50,
        step_cap: int = 4000,
        rollout_ticks: int | None = None,
        on_progress: Callable[[dict], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        opponent: Any = None,
        foods: int = 1,
    ) -> None:
        self.module = module
        self.width = width
        self.height = height
        self.batch = batch
        self.learning_rate = learning_rate
        self.seed = seed
        self.mode = mode
        # The other snake in a versus round, or None for solo. Issue: a versus arena with no
        # opponent leaves snake 1 going straight - it walks into the first wall and the
        # learner never meets a policy. `trainer.opponent` plays that seat.
        self.opponent = opponent
        # Against itself both snakes are the same policy, so the learner takes the far seat on
        # alternate arenas and both sides of the matchup produce gradients. A frozen copy of
        # another model is not the learner's to train, so only slot 0 learns there.
        self.opponent_bilateral = bool(
            opponent is not None and getattr(opponent, "bilateral", False)
        )
        # How many foods a board holds. 1 for every pre-existing mode; a versus-with-more-food
        # round asks for more and the engine refills to that count on every bite.
        self.foods = max(1, int(foods))
        self.decay_every = decay_every
        self.step_cap = step_cap
        self.rollout_ticks = rollout_ticks or self.ROLLOUT_TICKS
        self.on_progress = on_progress
        self.on_log = on_log
        self.should_stop = should_stop or (lambda: False)

        self.program = ProgramRunner(program)
        self.rng = random.Random(seed)

        # Which of the graph's inputs are grids and which are vectors, taken from the module's
        # own shape table so a user graph with any number of planes works unchanged.
        order = module.order or list(module.input_nodes)
        by_name = dict(module.input_nodes)
        self._board_nodes: list[str] = []
        self._extra_nodes: list[str] = []
        channels = 0
        extras = 0
        for node_id in order:
            shape = module.shapes[node_id]
            if shape.rank == 3:
                self._board_nodes.append(node_id)
                channels += int(shape.dims[0] or 1)
            else:
                self._extra_nodes.append(node_id)
                extras += int(shape.dims[0] or 1)
        self._node_order = order
        self._by_name = by_name
        self._channels = max(1, channels)
        self._extra_dim = extras

        self.critic = ObservationCritic(self._channels, height, width, self._extra_dim)
        # Two optimisers, not one. The critic regresses a return that can be -100, so its loss
        # is O(10^4) while the policy's is O(1); sharing one optimiser and one gradient clip of
        # 0.5 meant the critic's gradient ate the clip and the policy barely moved. Measured:
        # a run sat at length 3.4 with the point changes coming from the value term alone.
        self.optimiser = torch.optim.Adam(module.parameters(), lr=learning_rate)
        self.critic_optimiser = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        self.value_clip = 5.0
        # Rewards are divided by a running std before the return is computed. A constant scale
        # cancels out of the policy gradient (advantages are normalised anyway) and only fixes
        # the critic's conditioning, which is what -100 deaths wreck.
        self.reward_scale = 1.0
        # Set once, from the first batch, then held. An EMA that keeps tracking makes the
        # critic chase a target whose units change as the policy improves: at 6x6 the scale
        # drifted 1.00 -> 0.83 in twenty batches, and every step of it rescales a value the
        # critic has already fitted. One measurement, then a constant.
        self.reward_scale_fixed = False
        self.alpha = self.ALPHA_START
        self._progress = 0.0
        self.arenas: list[Arena] = []
        self.last_ate: list[int] = []
        self.episode = 0
        self.steps = 0
        self.explained = 0.0
        self.last_kl = 0.0
        self.last_clip = 0.0
        self.last_entropy = 0.0
        self.last_value_loss = 0.0
        self.last_adv_std = 0.0
        self._grad_max = 0.0

    # -- lifecycle -------------------------------------------------------------------

    def reset(self, seeds: list[int] | None = None) -> None:
        self.arenas = []
        self.last_ate = []
        # Which snake in each arena is the one being trained. Against itself the learner takes
        # the far seat on alternate arenas, so a batch contains its own play from both sides:
        # the opponent's decisions are `opponent.act`, and its outcomes never reach the loss.
        # Against another model only slot 0 learns, which is what "one side" means.
        self.seats = [
            1 if (self.mode == "versus" and self.opponent_bilateral and slot % 2) else 0
            for slot in range(self.batch)
        ]
        for slot in range(self.batch):
            self.arenas.append(self._spawn(slot, seeds[slot] if seeds else None))
            self.last_ate.append(0)

    def _spawn(self, slot: int, seed: int | None = None) -> Arena:
        if seed is None:
            seed = (self.seed + self.episode * 104_729 + slot * 7_919) & 0xFFFFFFFF
            self.episode += 1
        if self.mode == "versus":
            # Alternating spawns: the learner starts on slot 0 on even arenas and slot 1 on
            # odd ones, so a batch covers both starting corners as well as both seats.
            return create_versus(
                self.width, self.height, seed,
                decay_every=self.decay_every, step_cap=self.step_cap,
                swap=bool(slot % 2) and self.opponent is not None,
                foods=self.foods,
            )
        return create_solo(
            self.width, self.height, seed, step_cap=self.step_cap, foods=self.foods
        )

    def set_rate(self, rate: float) -> None:
        self.learning_rate = max(self.MIN_RATE, min(self.MAX_RATE, rate))
        for group in self.optimiser.param_groups:
            group["lr"] = self.learning_rate

    def set_progress(self, progress: float) -> None:
        self._progress = min(1.0, max(0.0, progress))

    def observe_entropy(self, mean_entropy: float) -> None:
        """Move alpha towards the entropy target for this point in the run."""
        target = self.entropy_target()
        if mean_entropy < target:
            self.alpha = min(self.ALPHA_MAX, self.alpha * self.ALPHA_STEP)
        else:
            self.alpha = max(self.ALPHA_MIN, self.alpha / self.ALPHA_STEP)

    def entropy_target(self) -> float:
        max_entropy = math.log(len(OUTPUT_ORDER) - 1)  # three legal actions
        fraction = self.ENTROPY_START_FRACTION + (
            self.ENTROPY_END_FRACTION - self.ENTROPY_START_FRACTION
        ) * self._progress
        return max_entropy * fraction

    def max_entropy(self) -> float:
        return math.log(len(OUTPUT_ORDER) - 1)

    # -- tensors ---------------------------------------------------------------------

    def _arrays(self, built: dict[str, Any]) -> list[np.ndarray]:
        arrays: list[np.ndarray] = []
        for node_id in self._node_order:
            name = self._by_name.get(node_id, "")
            data, shape = built.get(name, (np.zeros(1), (1,)))
            arrays.append(np.asarray(data, dtype=np.float32).reshape(shape))
        return arrays

    def _observe_arena(self, arena: Arena, index: int = 0) -> list[np.ndarray]:
        return self._arrays(
            build_inputs(
                arena, index, self.width, self.height, fields=self.module.extras_fields
            )
        )

    def _split(self, observations: list[list[np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack a batch of observations into (planes, extras) for the critic."""
        boards = []
        extras = []
        for position, node_id in enumerate(self._node_order):
            column = np.stack([obs[position] for obs in observations])
            if node_id in self._board_nodes:
                boards.append(column)
            else:
                extras.append(column.reshape(column.shape[0], -1))
        planes = torch.from_numpy(np.concatenate(boards, axis=1)) if boards else torch.zeros((len(observations), 1, self.height, self.width))
        extra = torch.from_numpy(np.concatenate(extras, axis=1)) if extras else torch.zeros((len(observations), 0))
        return planes, extra

    def _stack(self, observations: list[list[np.ndarray]]) -> list[torch.Tensor]:
        count = len(observations[0]) if observations else 0
        return [
            torch.from_numpy(np.stack([obs[i] for obs in observations])) for i in range(count)
        ]

    def _policy(self, observations: list[list[np.ndarray]]) -> torch.Tensor:
        """Scores for one batch of positions, kept inside the range the softmax can learn in.

        Job 140's control arm died at six ticks a life with the entropy at 0.178: the scores had
        been pushed far enough apart that the update could not express a preference any more.
        The same bound the legacy learner uses applies here, for the same reason.
        """
        return bounded(self.module(*self._stack(observations)), self.LOGIT_RANGE)

    def _values(self, observations: list[list[np.ndarray]]) -> torch.Tensor:
        planes, extras = self._split(observations)
        return self.critic(planes, extras)

    def _masked_scores(self, scores: torch.Tensor, headings: list[int]) -> torch.Tensor:
        mask = torch.ones_like(scores, dtype=torch.bool)
        for row, heading in enumerate(headings):
            mask[row, reverse_index(heading)] = False
        return scores.masked_fill(~mask, float("-inf"))

    # -- one batch -------------------------------------------------------------------

    def train_batch(self, max_ticks: int | None = None) -> BatchStats:
        if not self.arenas:
            self.reset()
        # `max_ticks` is a guard, not a length. The job passes 20,000 ("a batch runs until the
        # snakes die", which is true of the per-tick trainer), and honouring it here made the
        # rollout 20,000 ticks: the live snapshot read tick 208 and the memory grew 2.5 MB a
        # tick towards the 3 GB limit. A rollout is the configured length; the guard can only
        # shorten it.
        ticks = self.rollout_ticks if not max_ticks else min(self.rollout_ticks, max_ticks)
        self.optimiser.param_groups[0]["lr"] = self.learning_rate
        self.critic_optimiser.param_groups[0]["lr"] = self.learning_rate

        stats = BatchStats()
        obs_ticks: list[list[list[np.ndarray]]] = []
        heading_ticks: list[list[int]] = []
        actions: list[list[int]] = []
        logprobs: list[list[float]] = []
        values: list[list[float]] = []
        rewards: list[list[float]] = []
        dones: list[list[float]] = []

        weights_before = {
            name: tensor.detach().clone() for name, tensor in self.module.state_dict().items()
        }
        stats.played_state = weights_before
        steps_before = self.steps

        for _step in range(ticks):
            if self.should_stop():
                break
            observations = [
                self._observe_arena(arena, self.seats[slot])
                for slot, arena in enumerate(self.arenas)
            ]
            headings = [
                OUTPUT_ORDER.index(arena.snakes[self.seats[slot]].direction)
                for slot, arena in enumerate(self.arenas)
            ]

            with torch.no_grad():
                scores = self._masked_scores(self._policy(observations), headings)
                distribution = torch.distributions.Categorical(logits=scores)
                chosen = distribution.sample()
                taken = distribution.log_prob(chosen)
                baseline = self._values(observations)

            row_rewards = [0.0] * self.batch
            row_dones = [0.0] * self.batch
            for slot, arena in enumerate(self.arenas):
                seat = self.seats[slot]
                before_food = arena.snakes[seat].food_eaten
                before_alive = arena.snakes[seat].alive
                directions = [snake.direction for snake in arena.snakes]
                directions[seat] = OUTPUT_ORDER[int(chosen[slot])]
                if len(arena.snakes) > 1:
                    # `resolve_tick` wants one direction per living snake, so the far seat
                    # must always be answered. With no opponent it keeps going straight,
                    # which is exactly what the old versus path did - by accident.
                    other = 1 - seat
                    directions[other] = (
                        self.opponent.act(arena, other)
                        if self.opponent is not None
                        else arena.snakes[other].direction
                    )
                resolve_tick(arena, directions)
                stats.ticks += 1
                snake = arena.snakes[seat]
                ate = snake.food_eaten > before_food
                died = before_alive and not snake.alive
                won = snake.length >= arena.width * arena.height
                reward, kill, logs = self.program.reward(
                    arena, seat,
                    last_ate_tick=self.last_ate[slot],
                    ate=ate, died=died, won=won,
                )
                for message in logs:
                    if self.on_log is not None:
                        self.on_log(message)
                row_rewards[slot] = float(reward)
                stats.rewards += reward
                if ate:
                    self.last_ate[slot] = arena.ticks
                ended = bool(kill or arena.done or died)
                row_dones[slot] = 1.0 if ended else 0.0
                if ended:
                    stats.episodes += 1
                    stats.food += snake.food_eaten
                    stats.lengths.append(snake.length)
                    self.arenas[slot] = self._spawn(slot)
                    self.last_ate[slot] = 0
                elif arena.ticks >= arena.step_cap:
                    # Truncation is not a death: the life continues in value terms, so the
                    # bootstrap stays. Only a real death zeroes it.
                    row_dones[slot] = 0.0
                    stats.episodes += 1
                    stats.food += snake.food_eaten
                    stats.lengths.append(snake.length)
                    self.arenas[slot] = self._spawn(slot)
                    self.last_ate[slot] = 0

            if self.on_progress is not None and _step % self.PROGRESS_EVERY == 0:
                self.on_progress(
                    {
                        "tick": _step,
                        "rollout": ticks,
                        "finished": stats.episodes,
                        "alive": sum(
                            1
                            for slot, arena in enumerate(self.arenas)
                            if arena.snakes[self.seats[slot]].alive
                        ),
                        "lengths": [
                            arena.snakes[self.seats[slot]].length
                            for slot, arena in enumerate(self.arenas)
                            if arena.snakes[self.seats[slot]].alive
                        ],
                    }
                )
            obs_ticks.append(observations)
            heading_ticks.append(headings)
            actions.append([int(value) for value in chosen])
            logprobs.append([float(value) for value in taken])
            values.append([float(value) for value in baseline])
            rewards.append(row_rewards)
            dones.append(row_dones)

        if not obs_ticks:
            stats.steps = 0
            stats.complete = False
            return stats

        # One more value pass for the state the last move led to, so the final tick of the
        # rollout bootstraps from what actually followed instead of from its own predecessor.
        with torch.no_grad():
            tail_value = [float(value) for value in self._values(
                [
                    self._observe_arena(arena, self.seats[slot])
                    for slot, arena in enumerate(self.arenas)
                ]
            )]
        flat_rewards = torch.tensor([value for row in rewards for value in row], dtype=torch.float32)
        # Hold the critic inside a range it can be fitted in. In scaled units 50 is fifty
        # standard deviations of the reward, far outside anything a life can produce.
        clip = self.VALUE_CLIP
        if flat_rewards.numel() > 1:
            spread = float(flat_rewards.std())
            if math.isfinite(spread) and spread > 0 and not self.reward_scale_fixed:
                self.reward_scale = max(spread, 0.05)
                self.reward_scale_fixed = True
        rewards = [[value / self.reward_scale for value in row] for row in rewards]
        tail_value = [value / self.reward_scale for value in tail_value]
        values = [
            [max(-clip, min(clip, value / self.reward_scale)) for value in row]
            for row in values
        ]
        rollout = self._rollout(
            obs_ticks, heading_ticks, actions, logprobs, values, rewards, dones, tail_value
        )
        rollout.lengths = list(stats.lengths)
        rollout.food = stats.food
        rollout.episodes = stats.episodes
        rollout.ticks = stats.ticks
        self._optimise(rollout)

        stats.steps = self.steps - steps_before
        stats.displacement = stats.steps * self.learning_rate
        stats.grad_norm = self._grad_max
        stats.entropy = self.last_entropy
        stats.entropy_beta = self.alpha
        stats.entropy_boost = 1.0
        stats.value_loss = self.last_value_loss
        stats.adv_std = self.last_adv_std
        # Lengths of whoever survived the rollout. Without this the curve only counts lives
        # that ended, so a policy that stops dying inside 128 ticks reports fewer lives, less
        # food and a *lower* mean length - the best possible result looks like a collapse.
        for _slot, arena in enumerate(self.arenas):
            if arena.snakes[0].alive:
                stats.lengths.append(arena.snakes[0].length)
        stats.complete = True
        with torch.no_grad():
            moved = 0.0
            for name, tensor in self.module.state_dict().items():
                before = weights_before.get(name)
                if before is not None and before.shape == tensor.shape:
                    moved += float((tensor.detach() - before).pow(2).sum())
            stats.weight_delta = math.sqrt(moved)
        self.observe_entropy(self.last_entropy)
        return stats

    # -- estimator -------------------------------------------------------------------


    # -- optimisation ----------------------------------------------------------------

    def _minibatch_size(self, count: int) -> int:
        wanted = max(self.MINIBATCHES_MIN, min(self.MINIBATCHES_MAX, count // self.MINIBATCH_SIZE))
        return max(1, count // max(1, wanted))

    def _optimise(self, rollout: Rollout) -> None:
        """Clipped policy updates over the rollout, then the two controllers.

        Four epochs over four minibatches, as PPO prescribes: the rollout is re-used, which is
        the whole point - one tick of experience buys several gradient steps, and the clip is
        what keeps those steps from walking the policy off the cliff the rollout measured.
        """
        count = int(rollout.actions.shape[0])
        if count == 0:
            return
        size = self._minibatch_size(count)
        approximate_kl: list[float] = []
        clipped: list[float] = []
        entropy_total = 0.0
        value_total = 0.0
        updates = 0
        self._grad_max = 0.0

        for _epoch in range(self.EPOCHS):
            order = torch.randperm(count)
            for start in range(0, count, size):
                index = order[start : start + size]
                rows = [rollout.observations[int(i)] for i in index]
                headings = [int(rollout.headings[int(i)]) for i in index]
                picked = rollout.actions[index]
                old_logp = rollout.logprobs[index]

                scores = self._masked_scores(self._policy(rows), headings)
                distribution = torch.distributions.Categorical(logits=scores)
                logp = distribution.log_prob(picked)
                ratio = (logp - old_logp).exp()

                advantages = rollout.advantages[index]
                if advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                unclipped = ratio * advantages
                clipped_ratio = torch.clamp(ratio, 1.0 - self.CLIP, 1.0 + self.CLIP) * advantages
                policy_loss = -torch.min(unclipped, clipped_ratio).mean()

                entropy = distribution.entropy().mean()
                planes, extras = self._split(rows)
                values = self.critic(planes, extras)
                target = torch.clamp(rollout.returns[index], -self.VALUE_CLIP, self.VALUE_CLIP)
                value_loss = F.mse_loss(values, target)

                # Policy and critic step separately, each with its own clip, so a large return
                # error cannot silence the policy gradient.
                loss = policy_loss - self.alpha * entropy
                self.optimiser.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    list(self.module.parameters()), self.MAX_GRAD_NORM
                )
                self.optimiser.step()

                self.critic_optimiser.zero_grad(set_to_none=True)
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.critic.parameters()), self.value_clip
                )
                self.critic_optimiser.step()

                self.steps += 1
                self._grad_max = max(self._grad_max, float(norm))

                with torch.no_grad():
                    # k3 estimator: always positive, low variance near the policy that made
                    # the rollout.
                    approximate_kl.append(float(((ratio - 1.0) - (logp - old_logp)).mean()))
                    clipped.append(float((ratio - 1.0).abs().gt(self.CLIP).float().mean()))
                    entropy_total += float(entropy)
                    value_total += float(value_loss)
                updates += 1

                # Stop an epoch early if the policy has already moved this far. Four epochs
                # through a diverged minibatch is damage, not learning.
                if approximate_kl[-1] > self.KL_ABORT * self.TARGET_KL:
                    break
            if approximate_kl and approximate_kl[-1] > self.KL_ABORT * self.TARGET_KL:
                break

        if not updates:
            return
        self.last_kl = float(np.mean(approximate_kl))
        self.last_clip = float(np.mean(clipped))
        self.last_entropy = entropy_total / updates
        self.last_value_loss = value_total / updates
        self.last_adv_std = float(rollout.advantages.std()) if count > 1 else 0.0

        with torch.no_grad():
            variance = float(rollout.returns.var())
            residual = float((rollout.returns - rollout.values).var())
            # Explained variance: how much better than "assume the mean" the critic is. Near
            # zero means the baseline is noise, and the advantage is the raw return.
            self.explained = 1.0 - (residual / variance) if variance > 1e-9 else 0.0

        self.adjust_rate_for_kl()

    def adjust_rate_for_kl(self) -> None:
        """Steer the rate by KL, which is the quantity the clip actually constrains.

        Recovering is slower than falling on purpose, but not this slow: at 1.02 a batch a run
        whose rate had been rolled back several times needed seventy batches to get back, and by
        then three live runs had stopped learning entirely - KL 0 to 2e-5 for a dozen batches,
        length flat at 3.2 (jobs 140, 142, 144). Below a tenth of the target the controller is
        not guiding anything, so it climbs at the same speed it falls.
        """
        if self.last_kl > self.KL_HIGH * self.TARGET_KL:
            self.set_rate(self.learning_rate / self.RATE_DOWN)
        elif self.last_kl < self.KL_STARVED * self.TARGET_KL:
            self.set_rate(self.learning_rate * self.RATE_DOWN)
        elif self.last_kl < self.KL_LOW * self.TARGET_KL:
            self.set_rate(self.learning_rate * self.RATE_UP)

    def _rollout(
        self, obs_ticks, heading_ticks, actions, logprobs, values, rewards, dones, tail_value
    ) -> Rollout:
        ticks = len(obs_ticks)
        slots = self.batch

        # GAE per arena column, from the last tick backwards.
        advantages = [[0.0] * slots for _ in range(ticks)]
        next_adv = [0.0] * slots
        next_value = tail_value
        for t in range(ticks - 1, -1, -1):
            for slot in range(slots):
                done = dones[t][slot]
                later_value = values[t + 1][slot] if t + 1 < ticks else next_value[slot]
                delta = rewards[t][slot] + self.GAMMA * later_value * (1.0 - done) - values[t][slot]
                next_adv[slot] = delta + self.GAMMA * self.LAMBDA * (1.0 - done) * next_adv[slot]
                advantages[t][slot] = next_adv[slot]

        # Flatten tick-major, which is the order the observations were collected in.
        flat_obs: list[list[np.ndarray]] = []
        flat_actions: list[int] = []
        flat_logprobs: list[float] = []
        flat_advantages: list[float] = []
        flat_returns: list[float] = []
        flat_headings: list[int] = []
        for t in range(ticks):
            for slot in range(slots):
                flat_obs.append(obs_ticks[t][slot])
                flat_headings.append(heading_ticks[t][slot])
                flat_actions.append(actions[t][slot])
                flat_logprobs.append(logprobs[t][slot])
                flat_advantages.append(advantages[t][slot])
                flat_returns.append(advantages[t][slot] + values[t][slot])

        # No stacked planes here: the observations stay as arrays and each minibatch stacks only
        # what it needs. Stacking the whole rollout up front allocated roughly 300 MB a batch at
        # 512 arenas and then ignored it, because `_optimise` stacks its own rows.
        return Rollout(
            actions=torch.tensor(flat_actions, dtype=torch.long),
            logprobs=torch.tensor(flat_logprobs, dtype=torch.float32),
            values=torch.tensor([value for row in values for value in row], dtype=torch.float32),
            rewards=torch.tensor([value for row in rewards for value in row], dtype=torch.float32),
            dones=torch.tensor([value for row in dones for value in row], dtype=torch.float32),
            lengths=[],
            food=0,
            episodes=0,
            ticks=ticks,
            headings=torch.tensor(flat_headings, dtype=torch.long),
            advantages=torch.tensor(flat_advantages, dtype=torch.float32),
            returns=torch.tensor(flat_returns, dtype=torch.float32),
            observations=flat_obs,
        )
