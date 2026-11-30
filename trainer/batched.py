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
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from shared.engine.arena import Arena
from shared.engine.rules import resolve_tick
from shared.engine.observe import build_inputs
from shared.engine.spawn import create_solo, create_versus
from trainer.program import ProgramRunner
from trainer.to_torch import GraphModule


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
        cls, batches: int, steps_per_batch: int, progress: float, restored: int = 0
    ) -> float:
        """The rate for one batch of a job, given how far through it is.

        Planned against the whole run and halved by the end. Planning against what is *left*
        was backwards: the remaining count falls as a run finishes, so the allowance per batch
        rose and the rate climbed exactly when the policy was most refined.

        `restored` is how many tensors came out of a saved state. A run that continues one gets
        the resume cap instead, because the rate that shapes a policy from nothing destroys one
        that already works.
        """
        planned = cls.rate_for_run(batches, steps_per_batch)
        rate = planned * (1.0 - 0.5 * min(1.0, max(0.0, progress)))
        if restored > 0:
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
        entropy_beta: float = 0.01,
        seed: int = 42,
        mode: str = "solo",
        decay_every: int = 50,
        step_cap: int = 4000,
        on_batch: Callable[[BatchStats, int], None] | None = None,
        on_progress: Callable[[dict], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.module = module
        self.width = width
        self.height = height
        self.batch = batch
        self.gamma = gamma
        self.entropy_beta = entropy_beta
        self.seed = seed
        self.mode = mode
        self.decay_every = decay_every
        self.step_cap = step_cap
        self.on_batch = on_batch
        self.on_progress = on_progress
        self.on_log = on_log or (lambda _message: None)
        self.should_stop = should_stop or (lambda: False)

        self.program = ProgramRunner(program)
        self.learning_rate = learning_rate
        self.optimiser = torch.optim.Adam(module.parameters(), lr=learning_rate)
        # How many times the optimiser has stepped. Reported per batch so a run that is
        # accumulating but never updating is visible rather than inferred.
        self.steps = 0
        # Unit ticks accumulated since the last optimiser step. Reset per batch and flushed at
        # the end of one, so a batch never leaves a gradient half-applied.
        self._pending = 0
        self.episode = 0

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
            return create_versus(
                self.width,
                self.height,
                seed,
                decay_every=self.decay_every,
                step_cap=self.step_cap,
            )
        return create_solo(self.width, self.height, seed, step_cap=self.step_cap)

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
                acting.append(slot)
                directions.append([legal[pick]])

            for slot, arena in enumerate(self.arenas):
                if finished[slot]:
                    continue
                before_food = arena.snakes[0].food_eaten
                before_alive = arena.snakes[0].alive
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
            self._learn_tick(observations, chosen_now, rewards_now, acting)

        # Learn the tail of the last window, so a batch ends with its own work applied rather
        # than leaving it for the next one.
        if self._pending:
            self._apply_gradient()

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
        built = build_inputs(arena, 0, self.width, self.height)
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
        """One call for the whole batch.

        The graph's ops are rank-aware - conv, pool, flatten and concat all accept a leading
        batch axis - so the same module that serves one sample serves the batch.
        """
        count = len(observations[0]) if observations else 0
        stacked = [
            torch.from_numpy(np.stack([obs[i] for obs in observations]))
            for i in range(count)
        ]
        output = self.module(*stacked)
        return output

    def _learn_tick(
        self,
        observations: list[list[np.ndarray]],
        chosen: list[int],
        rewards: list[float],
        acting: list[int],
    ) -> None:
        """One update from this tick's decisions, and step.

        Each move is scored against the other moves made on the same tick, so the baseline
        answers "was this better than what the other snakes did under the same policy" rather
        than "was this better than the rest of my life".

        That is the point. Discounting a life backwards and comparing against the mean at tick
        zero charged an identical action +0.75 simply for happening near the end of the life,
        because fewer negative ticks remained - a structural pull toward surviving rather than
        toward eating. Here the reward at tick T is the reward at tick T.

        The cost of giving up the return is credit assignment: a wall hit at tick 50 no longer
        reaches the move at tick 45 that caused it. For a dense program like Early-game, which
        pays per cell of progress, the immediate signal is the one that matters; for a sparse
        one that paid only at death, this would learn nothing.
        """
        if not acting:
            return

        rows = [observations[slot] for slot in acting]
        picks = torch.tensor([chosen[slot] for slot in acting], dtype=torch.long)
        values = torch.tensor([rewards[slot] for slot in acting], dtype=torch.float32)

        # The baseline is the mean reward of the arenas that acted on this same tick, not
        # within a life. The differences are then in the program's own units, so a food tick
        # stands out against ordinary movement and a death stands out against both.
        #
        # This used to divide by the tick's spread as well, and that was the defect that made
        # server training a no-op. On a tick where one arena of a thousand ate, the spread is
        # ~0.05, so that single sample came out at +-16 and every other arena's move was
        # pushed by an amount that had nothing to do with its own reward. The program's own
        # numbers stopped meaning anything: a food tick was worth 16 regardless of what the
        # graph said food was worth. Measured at batch 128, that rule grew the weight norm
        # 17x in twelve batches while length stayed at 3.1.
        advantage = _advantage(values)

        logits = self._forward(rows)
        log_probs = F.log_softmax(logits, dim=1)
        picked = log_probs.gather(1, picks.unsqueeze(1)).squeeze(1)
        entropy = -(log_probs.exp() * log_probs).sum(dim=1).mean()
        # Divided by the window so the accumulated gradient is the mean of the ticks in it, not
        # a sum that grows with the window length.
        loss = (
            -(picked * advantage).mean() - self.entropy_beta * entropy
        ) / self.UPDATES_EVERY
        loss.backward()

        self._pending += 1
        if self._pending >= self.UPDATES_EVERY:
            self._apply_gradient()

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
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.steps += 1
        self._pending = 0


def _advantage(values: torch.Tensor) -> torch.Tensor:
    """Reward minus the mean reward of the arenas that acted on the same tick.

    A baseline for the tick, so a move is scored against comparable moves. Deliberately not
    divided by the spread: that turned one food event among a thousand arenas into a +-16
    push on every unrelated move in the same step. Kept as a named function because its scale
    is what broke server training, and it is what a test can pin.
    """
    return values - values.mean()


def _order_index(direction: tuple[int, int]) -> int:
    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    return (UP, DOWN, LEFT, RIGHT).index(direction)
