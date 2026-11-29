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
    LEARN_WINDOW = 128

    # The default learning rate for server training.
    #
    # 3e-4 was chosen for the old objective, which standardised returns within each life and
    # therefore produced near-zero gradient signal - a low rate hid the problem. With the
    # advantage fixed, 3e-4 is simply too slow: measured over 20 batches at batch 128 on
    # Sprint, food intake went 13 -> 24 at 1e-3, 14 -> 46 at 2e-3, and 15 -> 70 at 3e-3.
    # 5e-3 is stable but slower again (20 -> 58), so 3e-3 is the peak.
    DEFAULT_LEARNING_RATE = 3e-3

    # How many finished lives accumulate before the optimiser steps.
    #
    # A batch of 1024 arenas runs ~1100 backward passes but used to apply exactly ONE update:
    # every life in the batch was averaged into a single step. Measured at 1024 arenas, the
    # backward is 6% of a batch (4.9s of 85.5s) and `optimiser.step()` is 1.2ms, so the whole
    # batch was being compressed into an update that cost 0.0014% of it.
    #
    # 128 gives eight updates per batch for about 0.1s of extra work. Below that the gradient
    # per step gets small enough that the clip at 1.0 stops being meaningful; above it there
    # are too few updates to learn from in twenty batches.
    STEP_EVERY_LIVES = 128

    def __init__(
        self,
        module: torch.nn.Module,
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
        self.optimiser = torch.optim.Adam(module.parameters(), lr=learning_rate)
        # How many times the optimiser has stepped. Reported per batch so a run that is
        # accumulating but never updating is visible rather than inferred.
        self.steps = 0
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

        # Gradients accumulate across every life in the batch, so they are cleared once here
        # and applied once at the end.
        self.optimiser.zero_grad(set_to_none=True)

        stats = BatchStats()
        # Per-tick records, kept per arena so returns are discounted along that arena's own
        # trajectory rather than across unrelated ones.
        rows: list[list[tuple[list[np.ndarray], int, float, torch.Tensor]]] = [
            [] for _ in range(self.batch)
        ]
        # Which arenas have finished their life. All of them must, or the batch is partial.
        finished = [False] * self.batch
        # Finished lives, kept until the batch ends. Scoring a life needs a baseline from the
        # other lives in the batch, so nothing can be learned until the batch has them all.
        completed: list[list[tuple[list[np.ndarray], int, float, torch.Tensor]]] = []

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

                rows[slot].append((observations[slot], chosen, 0.0, distributions[slot].detach()))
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

                if rows[slot]:
                    observation, chosen, _old, distribution = rows[slot][-1]
                    rows[slot][-1] = (observation, chosen, reward, distribution)

                # Also learn whenever a window fills, not only when a life ends. A life runs
                # ~500 ticks and the arenas do not die together, so waiting for the end means
                # every still-alive arena is holding a partial trajectory - 512 of them at
                # tick 250 is 0.6 GB, and the peak grows with the longest life in the batch.
                # Learning every LEARN_WINDOW ticks bounds what is held regardless.
                if len(rows[slot]) >= self.LEARN_WINDOW and not (kill or arena.done or died):
                    completed.append(rows[slot])
                    rows[slot] = []

                stats.rewards += reward
                if ate:
                    self.last_ate[slot] = arena.ticks

                if kill or arena.done or died:
                    finished[slot] = True
                    stats.episodes += 1
                    stats.food += snake.food_eaten
                    stats.lengths.append(snake.length)
                    # Hand the life to the batch, and step once enough of them have arrived.
                    # The advantage is normalised against the lives in its own group - see
                    # `_learn_group` and `_baseline`.
                    completed.append(rows[slot])
                    rows[slot] = []
                    if len(completed) >= self.STEP_EVERY_LIVES:
                        self._learn_group(completed)
                        completed = []
                    # Respawn now so the next batch starts from a fresh life. The dead arena
                    # is not stepped again this batch, and keeping it alive-but-unused would
                    # mean the next batch began mid-life instead of at the start.
                    self.arenas[slot] = self._spawn(slot)
                    self.last_ate[slot] = 0

        # Whatever has been played so far is still learned from. A stop mid-batch - a cancel,
        # or the worker shutting down - should leave the weights better than they started,
        # not discard the partial batch.
        for slot in range(self.batch):
            if rows[slot]:
                completed.append(rows[slot])
                rows[slot] = []

        # Anything left over is learned from, then applied.
        self._learn_group(completed)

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

    def _learn_group(
        self, lives: list[list[tuple[list[np.ndarray], int, float, torch.Tensor]]]
    ) -> int:
        """Learn from a group of lives and step the optimiser. Returns the number of lives.

        A group is scored against itself: the baseline is the mean and spread of *these*
        lives' returns, so an outcome is judged against what else happened in the same update
        rather than against a distribution from a policy that has since changed.

        Stepping here rather than once per batch is the whole point. A batch runs ~1100
        backwards; averaging all of them into one update threw away most of the learning
        signal for no saving at all - the step costs 1.2ms against a 4.4ms backward.
        """
        if not lives:
            return 0

        baseline = self._baseline(lives)
        for life in lives:
            self._learn_life(life, baseline)

        torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        self.steps += 1
        return len(lives)

    def _baseline(
        self, lives: list[list[tuple[list[np.ndarray], int, float, torch.Tensor]]]
    ) -> tuple[float, float]:
        """Mean and standard deviation of every discounted return in the batch.

        One number for the whole batch, not one per life. A life's return only means something
        relative to what the other lives achieved - a snake that died has a low return, and
        that is only visible when a snake that ate is in the same comparison.
        """
        # One number per life: its return from the first tick. Appending inside the inner loop
        # collected every discounted prefix instead, which is a far larger and differently
        # shaped distribution - it made the baseline mean -1.86 against a true life mean of
        # -2.25, and every advantage then came out POSITIVE. A policy gradient with uniformly
        # positive advantages reinforces whatever it already does, including dying, which is
        # exactly what the run did: length pinned at 3.1 for twenty batches.
        returns: list[float] = []
        for life in lives:
            running = 0.0
            for _observation, _chosen, reward, _distribution in reversed(life):
                running = reward + self.gamma * running
            returns.append(running)

        values = torch.tensor(returns, dtype=torch.float32)
        if len(values) > 1 and float(values.std()) > 1e-6:
            return float(values.mean()), float(values.std())
        # Every return identical: no signal to normalise against, and dividing by a tiny
        # standard deviation would turn floating-point dust into a large gradient.
        return 0.0, 1.0

    def _learn_life(
        self,
        arena_rows: list[tuple[list[np.ndarray], int, float, torch.Tensor]],
        baseline: tuple[float, float] | None = None,
    ) -> None:
        """Add one life's gradient to the accumulation.

        Discounted along that life's own trajectory, normalised against its own returns, and
        scaled by the life's share of the batch so the summed gradient matches a single pass
        over everything. The optimiser is not stepped here - it steps once per batch, which is
        what keeps a batch one coherent update.
        """
        if not arena_rows:
            return

        returns = []
        running = 0.0
        for _observation, _chosen, reward, _distribution in reversed(arena_rows):
            running = reward + self.gamma * running
            returns.append(running)
        returns.reverse()

        values = torch.tensor(returns, dtype=torch.float32)

        # Normalising within one life divides out the only thing that distinguishes one life
        # from another. A snake that ate, a snake that died and a snake that wandered all end
        # with a different total return, and standardising each trajectory against itself gave
        # all three the SAME advantages - measured: dying, eating and wandering produced
        # bit-identical vectors. The gradient could learn nothing about outcomes, which is why
        # length sat at 3.07 for twenty batches.
        #
        # The baseline is computed once over every life in the batch, so an outcome is scored
        # against the other outcomes rather than against itself.
        if baseline is not None:
            mean, std = baseline
            values = (values - mean) / std

        rows = [
            (row[0], row[1], value) for row, value in zip(arena_rows, values.tolist())
        ]

        # Chunked within the life as well: a long life is still thousands of observations,
        # and one backward over all of them would put the peak back where it was.
        for start in range(0, len(rows), self.LEARN_CHUNK):
            chunk = rows[start : start + self.LEARN_CHUNK]
            observations = [row[0] for row in chunk]
            chosen = torch.tensor([row[1] for row in chunk], dtype=torch.long)
            advantages = torch.tensor([row[2] for row in chunk], dtype=torch.float32)

            logits = self._forward(observations)
            log_probs = F.log_softmax(logits, dim=1)
            picked = log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1)
            entropy = -(log_probs.exp() * log_probs).sum(dim=1).mean()
            # No batch division. `mean()` over the chunk already normalises by rows, and
            # dividing again by the arena count made every life contribute 1/1024th of the
            # gradient - a signal that could not move a learning rate of 3e-4. The chunk sizes
            # differ between lives, so each is weighted by its share of its own life to keep a
            # long life from dominating a short one, and that is all.
            share = len(chunk) / max(1, len(rows))
            loss = (-(picked * advantages).mean() - self.entropy_beta * entropy) * share
            loss.backward()


def _order_index(direction: tuple[int, int]) -> int:
    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    return (UP, DOWN, LEFT, RIGHT).index(direction)
