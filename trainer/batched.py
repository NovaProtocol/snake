"""Batched policy-gradient training over many arenas at once.

The per-episode runner in `runner.py` steps one arena and builds tensors one at a time, which
on this CPU leaves most of the machine idle: the network is small enough that a batch of one
spends its time in overhead rather than arithmetic. This runs BATCH arenas in lockstep, so one
forward and one backward cover every environment.

Measured on the target hardware at batch 1024, an environment step costs ~0.45 ms against
~130 ms for a single-arena step - a large multiple, and the reason server training exists at
all.

Rewards come from a compiled program (see `trainer/program.py`), so the objective is whatever
the user's block graph says, not a fixed formula.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from shared.engine.arena import Arena
from shared.engine.observe import build_inputs
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo, create_versus
from trainer.logits import bounded
from trainer.program import ProgramRunner
from trainer.to_torch import GraphModule
from trainer.value import Critic, state_features


@dataclass
class BatchStats:
    """What one batch produced, for the live view and the history graph."""

    episodes: int = 0
    ticks: int = 0
    food: int = 0
    lengths: list[int] = field(default_factory=list)
    rewards: float = 0.0
    # True when every arena finished its life, rather than the slice running out.
    complete: bool = False

    # What the optimiser actually did, which the curve alone cannot show.
    #
    # `length` says whether the policy improved; these say whether it was ever able to. A
    # flat curve means one of: the advantage carried no signal (`adv_std` near zero), the
    # entropy term was the only live force (`entropy` climbing), the step was too small to
    # move the weights (`weight_delta`, `displacement`), or the gradient was clipped flat
    # (`grad_norm` pinned at the clip).
    adv_std: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    grad_norm: float = 0.0
    weight_delta: float = 0.0
    steps: int = 0
    displacement: float = 0.0
    # How much the entropy weight was multiplied this batch (1.0 = no correction), and the
    # annealed weight it multiplied - their product is the coefficient on the entropy term.
    entropy_boost: float = 1.0
    entropy_beta: float = 0.0
    # The weights this batch actually played, captured before the optimiser moved them.
    #
    # `length`, `food` and everything else here describe the policy that played, not the one
    # the batch produced. The checkpoint has to be taken from this, or a run saves the policy
    # *after* the update while crediting it with the score from *before* it. Job 149 showed what
    # that costs: batch 1 logged avg 12.3, the artifact exported beside it played 3.5.
    played_state: dict[str, torch.Tensor] | None = None

    @property
    def mean_length(self) -> float:
        return sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

    @property
    def min_length(self) -> int:
        return min(self.lengths) if self.lengths else 0

    @property
    def max_length(self) -> int:
        return max(self.lengths) if self.lengths else 0

    @property
    def mean_reward(self) -> float:
        return self.rewards / max(1, self.episodes + (1 if self.lengths else 0))


class BatchedTrainer:
    """Policy gradient over `batch` arenas, updated every `batch_size` ticks."""

    # Observations per backward pass. 2048 keeps a chunk's activations in tens of megabytes;
    # larger trades memory for nothing, since the gradient is accumulated either way.
    LEARN_CHUNK = 2048

    # Ticks between progress reports. Twenty is a second or two at the measured rate - often
    # enough that the page feels live, rare enough that the snapshot is free.
    PROGRESS_EVERY = 20

    # Ticks of one arena's trajectory held before it is learned and released. This is what
    # bounds memory: without it, a batch holding every arena's history to the end of its life
    # peaked at 4 GB at batch 1024, against a 3 GB container.
    #
    # 128 is a compromise. A window costs the credit that would have crossed its boundary, and
    # with gamma 0.99 a reward 128 ticks away is worth 0.28 of itself - small, but the window
    # cannot go much lower without losing the horizon entirely. At 1024 arenas it holds
    # roughly 630 MB of trajectories, which leaves room for torch inside 3 GB.
    # The default learning rate for server training.
    #
    # 3e-4 was chosen for the old objective, which standardised returns within each life and
    # therefore produced near-zero gradient signal - a low rate hid the problem. With the
    # advantage fixed, 3e-4 is simply too slow: measured over 20 batches at batch 128 on
    # Sprint, food intake went 13 -> 24 at 1e-3, 14 -> 46 at 2e-3, and 15 -> 70 at 3e-3.
    # The rate that wins with one step per unit tick. Measured at batch 128, ten batches, same
    # seed, on Sprint with Early game: 1e-3 reached length 7.01 and 513 food in 71s with the
    # weight norm at 2.2x; 3e-4 reached 5.14 and 274 in 97s; 3e-3 with a 32-tick window reached
    # 6.02 and 386 in 119s. 1e-3 is faster than the old 3e-3 *and* slower to move the weights.
    DEFAULT_LEARNING_RATE = 1e-3

    # Adam moves every weight by about the rate per step, whatever the gradient's size, so
    # what a run does to its weights is (steps) x (rate) - not (batches) x (rate). Steps per
    # batch is the number of unit ticks the batch ran, and that grows with the arena count
    # because a batch ends when its slowest arena dies: ~200 at 128 arenas, ~500 at 1024.
    #
    # Measured: 2,000 steps at 1e-3 took the L1 norm 3112 -> 6725 and the curve was still
    # climbing; 6,500 steps at 1e-3 took it to 64,071 and the curve fell apart after batch 5.
    # Two units of displacement is therefore about all a run can absorb. `rate_for_run` turns
    # that into a rate for the run that was actually queued.
    DISPLACEMENT_BUDGET = 2.0
    # Bounds. A rate outside these either cannot move the weights or re-randomises them.
    #
    # The ceiling is 1e-3 because that is the largest rate measured to be safe for a whole
    # run: 3e-3 was tried on Sprint (job 85) and the curve peaked at batch 12 and collapsed to
    # length 3.6 with the weight norm at 7x. A short run with little learning time asks the
    # budget formula for more than that - 700 steps would allow 2.8e-3 - and the ceiling has
    # to win, because a short run is exactly the case where there is no time to recover from
    # an overshoot.
    MIN_RATE = 1e-5
    MAX_RATE = 1e-3

    # A run that starts from trained weights gets a quarter of that.
    #
    # The rate that shapes a policy from nothing is not the rate that refines one. Job 93
    # finished at length 11.3 and its weights were restored into job 94, which continued at
    # 1e-3 - almost exactly the rate that got it there - and lost the policy in one batch:
    # 10.5, 7.9, 7.4 and falling. A confident policy has far more to lose per step than a
    # uniform one has to gain, so a resume starts cautious and lets the schedule decide.
    RESUME_MAX_RATE = 2.5e-4

    # The critic's own rate. It regresses a scalar, so it can be quick without destabilising
    # the policy: a wrong baseline costs variance, never a wrong step direction.
    CRITIC_RATE = 1e-3

    # The advantage is scaled to unit spread before it reaches the loss, because otherwise the
    # step size depends on how alike the arenas are: the peer baseline only ever saw the
    # difference between snakes on one tick, which shrinks as the policy improves. That is the
    # measured plateau - 72% of the reward was common and cancelled.
    #
    # A floor and a cap keep it honest. Without the floor a converged policy divides its own
    # noise back up to full scale; without the cap a quiet tick multiplies a meaningless
    # difference. Adam's step is ~rate whatever the gradient's size, so this changes the
    # direction the advantage points, not how far the weights travel.
    ADV_STD_FLOOR = 0.02
    # How far apart the four scores may be while training. At 80 the softmax is one-hot and
    # has no gradient left, which is how model 26 froze on "always right".
    LOGIT_RANGE = 4.0
    ADV_SCALE_MIN = 0.5
    ADV_SCALE_MAX = 10.0

    # The entropy bonus is a curriculum of its own: early it keeps the policy from committing
    # to a direction that looked good by luck, late it is noise. Held at 0.01 it becomes the
    # only term with any gradient once the advantage shrinks, which pushes the policy back
    # towards uniform - the opposite of learning.
    #
    # The anneal has a floor, because annealing to 0.001 made the term arithmetically
    # irrelevant exactly when it was needed: at 92% progress the weight was 0.0017, a live
    # boost was x5, and the term came to 1.7e-4 against an advantage of order 1. A policy that
    # had collapsed to entropy 0.018 by batch 1 could not be recovered by it. The weight still
    # leaves the way early, but the floor keeps the boosted term able to act.
    ENTROPY_START = 0.01
    ENTROPY_MIN_BETA = 0.004

    # The policy's own entropy, below which it has committed to one action per state.
    #
    # A run stopped at 0.00 on a live job: the policy was a hard argmax, every batch moved the
    # weights by 5-20, and the score sat at 0.2 food a life for two thousand batches with no
    # way back - a deterministic policy cannot try the thing that would fix it. The weight
    # below is multiplied up to `ENTROPY_BOOST_MAX` while the policy is this committed, and
    # decays back to one as soon as it explores again.
    ENTROPY_FLOOR = 0.15
    ENTROPY_BOOST_MAX = 32.0

    # The entropy the policy is steered towards, in nats. ln(4) = 1.386 is a uniform choice of
    # four actions; a third of that leaves the policy free to prefer a direction while still
    # able to try another. The weight is adjusted towards this target every batch, which is the
    # part a fixed bonus cannot do: 0.01 held the policy at 0.07 nats for two thousand batches.
    # Doubling per batch below the target rather than 1.15: the cap is reached in five batches
    # instead of twenty-four, and by twenty-four the base weight has annealed further, so the
    # ceiling used to cost more than it earned. The coefficient's ceiling is 0.128 at full
    # progress (0.004 x 32) and 0.32 at the start of a run (0.01 x 32), where an open-ended job
    # holds progress; 0.128 is about 13% of the advantage term, 0.32 about a third of it, and
    # the term itself is bounded by TARGET_ENTROPY so it cannot run away.
    #
    # The fall is symmetric with the rise - halved per batch above the target, so a recovered
    # policy releases the boost in five batches rather than thirty-three. At 0.9 the rise was
    # fast and the release slow, which left a policy that had once collapsed over-exploring
    # long after it no longer was.
    TARGET_ENTROPY = 0.45
    ENTROPY_GAIN_UP = 2.0
    ENTROPY_GAIN_DOWN = 0.5

    @classmethod
    def rate_for_run(cls, batches: int, steps_per_batch: int) -> float:
        """The learning rate for a run of `batches`, given how many steps a batch takes.

        A step is one unit tick, so `batches * steps_per_batch` is what the run will do to the
        weights, and the agent's displacement is that multiplied by the rate. Solving for the
        budget instead of guessing per batch is what makes two runs of different lengths
        comparable: 20 batches of 1024 arenas (about 10,000 steps) gets 2e-4, while a short
        run gets the ceiling, 1e-3.
        """
        steps = max(1, int(batches) * max(1, int(steps_per_batch)))
        return min(cls.MAX_RATE, max(cls.MIN_RATE, cls.DISPLACEMENT_BUDGET / steps))

    @classmethod
    def rate_for_job(
        cls,
        batches: int,
        steps_per_batch: int,
        progress: float,
        restored: int = 0,
        batch_index: int = 0,
    ) -> float:
        """The rate for one batch of a job, given how far through it is.

        Planned against the whole run and halved by the end. Planning against what is *left*
        was backwards: the remaining count falls as a run finishes, so the allowance per batch
        rose and the rate climbed exactly when the policy was most refined.

        `restored` is how many tensors came out of a saved state. A run that continues one gets
        the resume cap on its **first batch only**: enough to stop the shock that lost job 94's
        policy, but not enough to matter afterwards.

        The cap used to apply to every batch of a resumed run, and that froze training outright.
        Job 97 restored eight tensors, was pinned at 2.5e-4, and moved its weights by 0.11 of a
        2.0 budget across nine batches: the curve could not move, not because the policy was
        finished but because it was not allowed to try. A cap that protects a converged policy
        and a cap that starves a mediocre one are the same line of code, so it only gets one
        batch to act.
        """
        planned = cls.rate_for_run(batches, steps_per_batch)
        rate = planned * (1.0 - 0.5 * min(1.0, max(0.0, progress)))
        if restored > 0 and batch_index == 0:
            rate = min(rate, cls.RESUME_MAX_RATE)
        return rate

    # Unit ticks between optimiser steps. A unit tick is one pass of the batch loop: every
    # live arena moves once and one gradient covers all of them.
    #
    # Adam moves each weight by roughly the learning rate per step, whatever the size of the
    # gradient. One step per tick therefore did not mean "learn continuously": a server batch
    # runs ~127 unit ticks, so twenty batches applied ~2,500 steps of 3e-3 - a displacement of
    # 0.38 per weight against a 0.018 initial scale. The weights were re-randomised every
    # batch, the policy saturated, and Sprint sat at length 3.3 through 570 server batches
    # while its L1 weight norm grew from 3.1k to 54k.
    #
    # A window of 32 was measured and thrown away: it cost two orders of magnitude of learning
    # per minute for nothing. Twenty batches at 1024 arenas gave 79 optimiser updates in
    # seventeen minutes, and 79 steps cannot shape a 175k-parameter policy whatever the batch or
    # the rate. What made per-tick stepping diverge was never the step count - it was dividing
    # the advantage by the tick's own spread, which is gone. With the advantage back in the
    # program's own units the rate bounds how far one step travels, and the count is free.
    #
    # What accumulates across a window is the *gradient*, never the reward: every tick still
    # contributes its own reward against its own action, so a distance-based program keeps
    # paying or charging the move that earned it.
    UPDATES_EVERY = 1

    def __init__(
        self,
        module: GraphModule,
        *,
        program: dict[str, Any],
        width: int,
        height: int,
        batch: int,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        gamma: float = 0.99,
        bootstrap: bool = False,
        entropy_beta: float | None = None,
        seed: int = 42,
        mode: str = "solo",
        decay_every: int = 50,
        step_cap: int = 4000,
        on_batch: Callable[[BatchStats, int], None] | None = None,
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
        self.gamma = gamma
        # Off by default. The one-step TD advantage charges a death the value it removes, which
        # is the right idea and measured *worse* here: twelve batches from scratch at 128
        # arenas, same seed and program, bootstrapped against not -
        #
        #   no bootstrap    min/avg/max 5 / 13.8 / 31   lives ending at <=5: 606 of 1536
        #   bootstrapped    min/avg/max 3 / 10.0 / 27   lives ending at <=5: 701 of 1536
        #
        # The critic has to be good enough for V(s') to be worth more than the noise it adds,
        # and at this scale it is not. Kept because the arithmetic is right and a longer run
        # against weights that are already competent is where it should be tested; not enabled,
        # because a measured regression does not ship.
        self.bootstrap = bootstrap
        self.entropy_beta: float = self.ENTROPY_START if entropy_beta is None else float(entropy_beta)
        self.seed = seed
        self.mode = mode
        # The other snake in a versus round, or None for solo. Without it snake 1 is handed no
        # direction and walks into the first wall, which is not an opponent.
        self.opponent = opponent
        # Foods per board. 1 everywhere except a versus-with-more-food round.
        self.foods = max(1, int(foods))
        self.decay_every = decay_every
        self.step_cap = step_cap
        self.on_batch = on_batch
        self.on_progress = on_progress
        self.on_log = on_log or (lambda _message: None)
        self.should_stop = should_stop or (lambda: False)

        self.program = ProgramRunner(program)
        self.learning_rate = learning_rate
        self.optimiser = torch.optim.Adam(module.parameters(), lr=learning_rate)
        # The critic is a separate module on purpose: it must never appear in the exported
        # policy, which is the user's graph and its weights. It is also not saved with the
        # state, so a resumed run starts from an untrained baseline - a minute of learning at
        # most, and it cannot carry a stale value estimate into a different policy.
        self.critic = Critic()
        self.critic_optimiser = torch.optim.Adam(self.critic.parameters(), lr=self.CRITIC_RATE)
        # How many times the optimiser has stepped. Reported per batch so a run that is
        # accumulating but never updating is visible rather than inferred.
        self.steps = 0
        # Unit ticks accumulated since the last optimiser step. Reset per batch and flushed at
        # the end of one, so a batch never leaves a gradient half-applied.
        self._pending = 0
        self.episode = 0

        # Running spread of the advantage, and the last batch's diagnostics. The spread is an
        # exponential average rather than the tick's own, because a per-tick spread is what
        # made one food event among a thousand arenas worth +-16: a single sample says
        # nothing about the scale, a few hundred ticks do.
        self.adv_std = 0.1
        self._progress = 0.0
        # Multiplies the entropy weight while the policy is over-committed (see ENTROPY_FLOOR).
        self.entropy_boost = 1.0
        # Per-batch accumulators for the diagnostics in `BatchStats`.
        self._adv_sum = 0.0
        self._entropy_sum = 0.0
        self._value_sum = 0.0
        self._grad_max = 0.0
        self._learning_ticks = 0

        # One arena per slot, respawned when it ends. Keeping them alive across ticks is what
        # makes the batch worth having: a fresh arena per tick would pay the spawn cost 1024
        # times a step.
        self.arenas: list[Arena] = []
        self.last_ate: list[int] = []
        self.rng = random.Random(seed)

    # -- setup -----------------------------------------------------------------------

    def reset(self, seeds: list[int] | None = None) -> None:
        self.arenas = []
        self.last_ate = []
        for slot in range(self.batch):
            self.arenas.append(self._spawn(slot, seeds[slot] if seeds else None))
            self.last_ate.append(0)

    def _spawn(self, slot: int, seed: int | None = None) -> Arena:
        if seed is None:
            seed = (self.seed + self.episode * 104_729 + slot * 7_919) & 0xFFFFFFFF
            self.episode += 1
        if self.mode == "versus":
            # Each versus slot runs two snakes, so the batch holds `batch` snakes in total.
            # Seats alternate so the learner plays from both spawn points.
            return create_versus(
                self.width,
                self.height,
                seed,
                decay_every=self.decay_every,
                step_cap=self.step_cap,
                swap=bool(slot % 2) and self.opponent is not None,
                foods=self.foods,
            )
        return create_solo(
            self.width, self.height, seed, step_cap=self.step_cap, foods=self.foods
        )

    # -- one batch -------------------------------------------------------------------

    def train_batch(self, max_ticks: int = 20_000) -> BatchStats:
        """Play one life per arena to completion, then update once.

        A batch is one episode per arena and ends when they have all died, so `episodes`
        equals the batch size and every point on the curve describes complete lives rather
        than a snapshot of snakes mid-wander.

        It used to take a `tick_limit` so a long batch could be sliced for cancellation, but a
        slice cannot work here: the batch's state is the arenas, their trajectories and the
        accumulated gradient, and re-entering the method resets all three - so slicing made
        the batch restart every 100 ticks and no life ever finished. Cancellation is handled
        inside the loop instead, through `should_stop`, which the job points at a database
        poll.

        `max_ticks` is only a guard: a policy that never dies must not hang the worker, and
        20,000 is fifty crossings of a 20x20 board.
        """
        if not self.arenas:
            self.reset()

        # Gradients accumulate across the ticks of a window (see UPDATES_EVERY), so they are
        # cleared here rather than inside the loop.
        self.optimiser.zero_grad(set_to_none=True)
        self._pending = 0

        stats = BatchStats()
        # Which arenas have finished their life. All of them must, or the batch is partial.
        finished = [False] * self.batch

        # Per-tick records, rebuilt every tick. Per-tick learning needs only this tick's
        # observation and action, so nothing is accumulated across ticks.
        chosen_now: list[int] = [0] * self.batch
        rewards_now: list[float] = [0.0] * self.batch
        # The position each move was made from, for the critic. Read before the tick resolves,
        # so the advantage pairs a state with the reward its own move earned.
        states_now: list[np.ndarray] = [
            state_features(self.arenas[slot], 0, self.last_ate[slot])
            for slot in range(self.batch)
        ]
        # The position each move led to, and whether it ended the life. Rebuilt every tick for
        # the same reason as `states_now`: a tick is scored on its own.
        next_states_now: list[np.ndarray] = list(states_now)
        dones_now: list[float] = [0.0] * self.batch

        steps_before = self.steps
        weights_before = {
            name: tensor.detach().clone() for name, tensor in self.module.state_dict().items()
        }
        stats.played_state = weights_before

        for _step in range(max_ticks):
            # Checked every tick. The job polls the database from this callback, so a stop
            # lands within a second rather than at the end of a batch.
            if self.should_stop():
                break
            if all(finished):
                break

            # Progress for the page. `finished` is already a list of flags, so counting it
            # is a `sum` over a thousand booleans - microseconds against a tick that costs
            # half a second. Reported every PROGRESS_EVERY ticks, which is why it is free.
            if self.on_progress is not None and _step % self.PROGRESS_EVERY == 0:
                done = 0
                for flag in finished:
                    if flag:
                        done += 1
                self.on_progress(
                    {
                        "tick": _step,
                        "finished": done,
                        "alive": self.batch - done,
                        "lengths": [arena.snakes[0].length for arena in self.arenas if arena.snakes[0].alive],
                    }
                )

            observations = [self._observe(slot) for slot in range(self.batch)]
            logits = self._forward(observations)
            distributions = F.softmax(logits, dim=1)
            probs = distributions.detach().numpy()

            directions: list[list[tuple[int, int]]] = []
            # Which arenas contributed a decision this tick: not yet finished when the tick
            # began. A slot that dies during this tick still contributed the move that killed
            # it, and that move is the most valuable one in the batch.
            acting: list[int] = []

            for slot, arena in enumerate(self.arenas):
                if finished[slot]:
                    directions.append([])
                    continue
                # Only the reversal is excluded. A wall or a body is a legal, fatal choice -
                # the model has to be able to make it, the engine kills it, and the reward
                # program sees a real death.
                #
                # This used `legal_directions`, which also filters out walls and bodies. That
                # taught the model nothing about fatal moves while training, then handed it
                # four candidates at inference where the three never-trained logits won
                # arbitrarily - a model that survived 470 ticks per life in training died at
                # tick 11 in the preview. The browser trainer always used this action space;
                # the server was the one that disagreed.
                legal = arena.choosable_directions(0)
                if not legal:
                    arena.done = True
                    arena.result = "trapped"
                    directions.append([])
                    continue

                indices = [_order_index(direction) for direction in legal]
                weights = [float(probs[slot][i]) for i in indices]
                total = sum(weights)
                # A trained policy can drive every legal score low enough that the softmax
                # underflows to all zeros, and `random.choices` raises on a zero total.
                # Falling back to uniform keeps the run alive: the gradient still learns from
                # whichever move is taken, and a policy that cannot express a preference is
                # better off exploring than dying.
                if not (total > 0) or not math.isfinite(total):
                    weights = [1.0 / len(legal)] * len(legal)
                else:
                    weights = [w / total for w in weights]
                pick = self.rng.choices(range(len(legal)), weights=weights, k=1)[0]
                chosen = indices[pick]

                # One row per arena for this tick only. The reward arrives after the move, so
                # the row is filled in below and consumed at the end of the same tick.
                chosen_now[slot] = chosen
                states_now[slot] = state_features(arena, 0, self.last_ate[slot])
                acting.append(slot)
                directions.append([legal[pick]])

            for slot, arena in enumerate(self.arenas):
                if finished[slot]:
                    continue
                before_food = arena.snakes[0].food_eaten
                before_alive = arena.snakes[0].alive
                if len(arena.snakes) > 1:
                    # One direction per living snake, always: the engine indexes them.
                    directions[slot].append(
                        self.opponent.act(arena, 1)
                        if self.opponent is not None
                        else arena.snakes[1].direction
                    )
                resolve_tick(arena, directions[slot])
                snake = arena.snakes[0]
                stats.ticks += 1

                ate = snake.food_eaten > before_food
                died = before_alive and not snake.alive
                won = snake.length >= arena.width * arena.height

                reward, kill, logs = self.program.reward(
                    arena,
                    0,
                    last_ate_tick=self.last_ate[slot],
                    ate=ate,
                    died=died,
                    won=won,
                )
                for message in logs:
                    self.on_log(message)

                rewards_now[slot] = reward
                stats.rewards += reward
                # The position this move led to, and whether it ended the life. Taken before a
                # finished slot is respawned, and zeroed by `done` if it did, so no value is
                # ever bootstrapped across an episode boundary.
                ended = kill or arena.done or died
                next_states_now[slot] = (
                    state_features(arena, 0, self.last_ate[slot]) if not ended else states_now[slot]
                )
                dones_now[slot] = 1.0 if ended else 0.0
                if ate:
                    self.last_ate[slot] = arena.ticks

                if kill or arena.done or died:
                    finished[slot] = True
                    stats.episodes += 1
                    stats.food += snake.food_eaten
                    stats.lengths.append(snake.length)
                    # Respawn now so the next batch starts from a fresh life. The dead arena
                    # is not stepped again this batch, and keeping it alive-but-unused would
                    # mean the next batch began mid-life instead of at the start.
                    self.arenas[slot] = self._spawn(slot)
                    self.last_ate[slot] = 0

            # The gradient for this tick's decisions, applied every UPDATES_EVERY ticks.
            self._learn_tick(
                observations,
                chosen_now,
                rewards_now,
                acting,
                states_now,
                next_states_now,
                dones_now,
            )

        # Learn the tail of the last window, so a batch ends with its own work applied rather
        # than leaving it for the next one.
        if self._pending:
            self._apply_gradient()

        # What the optimiser did with the batch, for the log line and the history.
        stats.steps = self.steps - steps_before
        stats.displacement = stats.steps * self.learning_rate
        stats.grad_norm = self._grad_max
        # The boost the loss actually used this batch, captured before `observe_entropy`
        # adjusts it for the next one, so the printed coefficient is the applied one.
        boost_used = self.entropy_boost
        if self._learning_ticks:
            count = self._learning_ticks
            stats.adv_std = self._adv_sum / count
            stats.entropy = self._entropy_sum / count
            stats.value_loss = self._value_sum / count
            # The entropy weight follows the policy's own entropy, in both directions.
            self.observe_entropy(stats.entropy)
        stats.entropy_boost = boost_used
        stats.entropy_beta = self.entropy_beta
        with torch.no_grad():
            moved = 0.0
            for name, tensor in self.module.state_dict().items():
                before = weights_before.get(name)
                if before is not None and before.shape == tensor.shape:
                    moved += float((tensor.detach() - before).pow(2).sum())
            stats.weight_delta = math.sqrt(moved)
        self._adv_sum = 0.0
        self._entropy_sum = 0.0
        self._value_sum = 0.0
        self._grad_max = 0.0
        self._learning_ticks = 0

        # Whether every arena finished its life, for the caller to know if the batch is done.
        stats.complete = all(finished)

        # Every arena's length, not only the ones that ended. A batch where nothing died is a
        # good batch, and reporting zero because no episode completed made a working run look
        # broken on the chart.
        for slot, arena in enumerate(self.arenas):
            if not finished[slot]:
                stats.lengths.append(arena.snakes[0].length)
        return stats

    # -- the network -----------------------------------------------------------------

    def _observe(self, slot: int) -> list[np.ndarray]:
        """The inputs for one arena, one array per input node.

        Left unbatched: the adapter in `_forward` adds the leading axis, so the same graph
        module serves a single sample and a batch without a second copy of the ops.
        """
        arena = self.arenas[slot]
        built = build_inputs(
            arena, 0, self.width, self.height, fields=self.module.extras_fields
        )
        order = self.module.order or list(self.module.input_nodes)
        # input_nodes maps node id -> input name, which is the direction needed here.
        by_name = dict(self.module.input_nodes)
        arrays: list[np.ndarray] = []
        for node_id in order:
            name = by_name.get(node_id, "")
            data, shape = built.get(name, (np.zeros(1), (1,)))
            arrays.append(np.asarray(data, dtype=np.float32).reshape(shape))
        return arrays

    def _forward(self, observations: list[list[np.ndarray]]) -> torch.Tensor:
        """One call for the whole batch, with the policy's logits kept in a usable range.

        The graph's ops are rank-aware - conv, pool, flatten and concat all accept a leading
        batch axis - so the same module that serves one sample serves the batch.

        The logit range is capped on the way out. REINFORCE pushes one direction up for as
        long as its advantage stays positive and nothing here stops it: model 26 reached logits
        88 apart, which is a hard argmax. At that point the softmax is one-hot, so every
        gradient through it - the policy term and the entropy bonus alike - is zero, and the
        run is frozen while still looking busy. `w x32` could not move an entropy of 0.0000
        for exactly that reason.

        The scale is differentiable and never zero: a policy that wants to be decisive still
        gets 0.98 against 0.01 at the cap, but the gradient that could change its mind never
        disappears. The served ONNX is not clamped - the argmax is the same either way, so
        play is unchanged, and training alone gets the escape route.
        """
        count = len(observations[0]) if observations else 0
        stacked = [
            torch.from_numpy(np.stack([obs[i] for obs in observations]))
            for i in range(count)
        ]
        output = self.module(*stacked)
        return self._bounded_logits(output)

    def _bounded_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale the row's logit range down to `LOGIT_RANGE`, keeping the gradient."""
        return bounded(logits, self.LOGIT_RANGE)

    def _learn_tick(
        self,
        observations: list[list[np.ndarray]],
        chosen: list[int],
        rewards: list[float],
        acting: list[int],
        states: list[np.ndarray],
        next_states: list[np.ndarray],
        dones: list[float],
    ) -> None:
        """One update from this tick's decisions, and step.

        Each move is scored against what its own *position* was worth, not against what the
        other snakes happened to get. The reward at tick T is still the reward at tick T -
        nothing is discounted and no return is estimated - but the thing subtracted is a
        property of the state.

        It used to subtract the mean of the arenas that acted on the same tick, and that is
        what made the curve plateau. Measured with the Early-game program over 300 ticks at
        128 arenas: the reward averaged +0.153 a tick and 72% of it was common to every arena,
        so the peer mean cancelled it and the optimiser only ever saw 0.112. On the first tick
        of every life it saw exactly 0.000, because every snake started identical. The worse
        the policy was the more it learned, and the more alike the snakes behaved the less it
        could learn - a gradual decline with no relation to how far from good the policy was.

        A critic turns that into "what does this position pay whatever I do next", so the
        remaining difference is what the move added, and it does not vanish when the arenas
        start agreeing.

        The reward is still per tick - nothing is discounted into a return - but the critic is
        bootstrapped, so `A = r + gamma * V(s') - V(s)`. That one term is what charges an
        episode-ending move for the future it destroys. Measured with the Early-game program:
        a life is worth 51.5 reward and the death tick pays 1.0, so without the bootstrap the
        optimiser is taught that dying costs 1.9% of what it forgoes. The result is a policy
        that forages well and dies at length 3 in a third of its spawns - deterministically,
        because nothing keeps it exploring those spawns either.

        With V(s') the same death is charged the value it removes, and the value function earns
        that estimate from the same one-step target.
        """
        if not acting:
            return

        rows = [observations[slot] for slot in acting]
        picks = torch.tensor([chosen[slot] for slot in acting], dtype=torch.long)
        values = torch.tensor([rewards[slot] for slot in acting], dtype=torch.float32)
        features = torch.from_numpy(np.stack([states[slot] for slot in acting]))
        ahead = torch.from_numpy(np.stack([next_states[slot] for slot in acting]))
        # Both lists are indexed by slot, so they are narrowed the same way the rewards are.
        finished = torch.tensor([dones[slot] for slot in acting], dtype=torch.float32)

        # One forward for both positions, so the critic costs the same as before: the first
        # half is where the move was made, the second where it ended up.
        both = self.critic(torch.cat([features, ahead]))
        baseline = both[: len(acting)]
        ahead_value = both[len(acting):]

        if self.bootstrap:
            target = _td_target(
                values, baseline.detach(), ahead_value.detach(), finished, self.gamma
            )
        else:
            # A one-step baseline: the critic predicts this tick's reward, nothing more.
            target = values
        critic_loss = F.mse_loss(baseline, target.detach())
        self.critic_optimiser.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimiser.step()

        # The advantage, scaled to a stable spread. `_advantage` keeps its meaning - the move's
        # reward plus what the next position is worth, minus what this one was worth - and the
        # scaling is a property of the step, not of the reward.
        # With the bootstrap, `target` holds this move's reward plus the value it led to, so
        # the advantage is that against the value of the position it started from. Without it,
        # the advantage is the reward against the position's usual reward.
        advantage = self._scaled(target.detach() - baseline.detach())

        logits = self._forward(rows)
        log_probs = F.log_softmax(logits, dim=1)
        picked = log_probs.gather(1, picks.unsqueeze(1)).squeeze(1)
        entropy = -(log_probs.exp() * log_probs).sum(dim=1).mean()
        # Divided by the window so the accumulated gradient is the mean of the ticks in it, not
        # a sum that grows with the window length.
        loss = (
            -(picked * advantage).mean()
            - self.entropy_beta * self.entropy_boost * entropy
        ) / self.UPDATES_EVERY
        loss.backward()

        self._adv_sum += float(self.adv_std)
        self._entropy_sum += float(entropy.detach())
        self._value_sum += float(critic_loss.detach())
        self._learning_ticks += 1

        self._pending += 1
        if self._pending >= self.UPDATES_EVERY:
            self._apply_gradient()

    def _scaled(self, advantage: torch.Tensor) -> torch.Tensor:
        """The advantage, scaled so its spread is about one, and kept there.

        This is not the per-tick standardisation that broke server training. That divided by
        the spread of a *single tick* - a tick where one arena of a thousand ate has a spread
        of ~0.05, so its one sample came out at +-16 and pushed a thousand unrelated moves.

        This is one scale for the whole run, an exponential average over ticks, floored and
        capped. It exists because the peer baseline's signal was the difference between
        snakes, which shrinks as they behave alike: without it, the step size would drift down
        with the policy's own uniformity and the trainer would slow to nothing while still far
        from good. Adam's step is ~rate whatever the gradient's size, so this changes the
        direction the advantage points, not how far the weights travel.
        """
        with torch.no_grad():
            spread = float(advantage.std(unbiased=False)) if advantage.numel() > 1 else 0.0
            if math.isfinite(spread) and spread > 0:
                self.adv_std = 0.98 * self.adv_std + 0.02 * spread
            scale = 1.0 / max(self.adv_std, self.ADV_STD_FLOOR)
            scale = min(self.ADV_SCALE_MAX, max(self.ADV_SCALE_MIN, scale))
        return advantage * scale

    def observe_entropy(self, mean_entropy: float) -> None:
        """Move the entropy weight towards `TARGET_ENTROPY`, one step per batch.

        A target rather than a floor: below it the weight is raised, above it it is released.
        A one-way floor cannot settle - either it over-explores forever, or a fixed bonus that
        nothing adjusts is outgrown by the rest of the loss, which is what a live run did when
        it sat at 0.07 nats for two thousand batches.
        """
        if mean_entropy < self.TARGET_ENTROPY:
            self.entropy_boost = min(
                self.ENTROPY_BOOST_MAX, self.entropy_boost * self.ENTROPY_GAIN_UP
            )
        else:
            self.entropy_boost = max(1.0, self.entropy_boost * self.ENTROPY_GAIN_DOWN)

    def set_progress(self, progress: float) -> None:
        """Move the entropy weight from `ENTROPY_START` to `ENTROPY_MIN_BETA` over the run.

        Held fixed it becomes the only term with a gradient once the advantage is small - and
        maximising entropy pushes the policy back towards uniform, which is the opposite of
        learning. Annealed, it does its job early (stay uncommitted long enough to try things)
        and gets out of the way later - but not out of sight: the anneal ends at
        `ENTROPY_MIN_BETA`, so the boost always has something to multiply. The `max()` below is
        defensive: `_progress` is clamped, so the interpolated value cannot leave the range.
        """
        self._progress = min(1.0, max(0.0, progress))
        annealed = self.ENTROPY_START + (self.ENTROPY_MIN_BETA - self.ENTROPY_START) * self._progress
        self.entropy_beta = max(self.ENTROPY_MIN_BETA, annealed)

    def set_rate(self, rate: float) -> None:
        """Change the learning rate mid-run.

        Adam's step size does not depend on the gradient's magnitude, so a rate set after the
        first batch takes effect immediately and there is no momentum keyed to the old one.
        """
        self.learning_rate = rate
        for group in self.optimiser.param_groups:
            group["lr"] = rate

    def _apply_gradient(self) -> None:
        """Step the optimiser on what the window accumulated.

        Clipped per window rather than per tick: the clip exists to keep one step from being
        enormous, and the step is no longer per tick.
        """
        torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
        # Read after clipping, so a value pinned at the clip says "the step was held back",
        # which is a different story from a gradient that was simply small.
        total = 0.0
        for parameter in self.module.parameters():
            if parameter.grad is not None:
                total += float(parameter.grad.detach().pow(2).sum())
        self._grad_max = max(self._grad_max, math.sqrt(total))
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.steps += 1
        self._pending = 0


def _td_target(
    rewards: torch.Tensor,
    values: torch.Tensor,
    ahead: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """`r + gamma * V(s')` for a continuing life, `r` for a life that ended.

    This is what makes an episode-ending move cost what it destroys. Without it the critic
    answers "what is this position worth" and the advantage can only see the death penalty the
    program pays - 1.0 against a life worth 51.5 on the Early-game program - so dying is
    cheap, and a deterministic policy keeps dying at length 3 in the spawns where it learnt to.
    """
    return rewards + gamma * ahead * (1.0 - dones)


def _advantage(values: torch.Tensor, baseline: torch.Tensor | None = None) -> torch.Tensor:
    """Reward minus a baseline, in the program's own units.

    With no baseline this is the mean reward of the arenas that acted on the same tick: a move
    compared against comparable moves. That is where this started, and it was the plateau -
    the mean is shared by nearly every arena on a dense program, so it cancels the part of the
    reward that every position earns and leaves only the difference between snakes, which
    shrinks as they learn to behave alike.

    With a baseline it is the critic's value for the position the move was made from: what
    this position pays on average, whatever is done next. Subtracting that leaves what the
    move itself added.

    Deliberately not divided by any spread here. Dividing by a tick's own spread turned one
    food event among a thousand arenas into a +-16 push on every unrelated move in the same
    step; the scaling that replaced it belongs to the step (`_scaled`), not to the reward.
    """
    if baseline is None:
        return values - values.mean()
    return values - baseline


def _order_index(direction: tuple[int, int]) -> int:
    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    return (UP, DOWN, LEFT, RIGHT).index(direction)
