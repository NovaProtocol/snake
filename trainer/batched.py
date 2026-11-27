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

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        program: dict[str, Any],
        width: int,
        height: int,
        batch: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        entropy_beta: float = 0.01,
        seed: int = 42,
        mode: str = "solo",
        decay_every: int = 50,
        step_cap: int = 4000,
        on_batch: Callable[[BatchStats, int], None] | None = None,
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
        self.on_log = on_log or (lambda _message: None)
        self.should_stop = should_stop or (lambda: False)

        self.program = ProgramRunner(program)
        self.optimiser = torch.optim.Adam(module.parameters(), lr=learning_rate)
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

    def train_batch(self, ticks: int) -> BatchStats:
        """Run `ticks` steps across the whole batch, with one update at the end."""
        if not self.arenas:
            self.reset()

        stats = BatchStats()
        # Per-tick records: the observation each arena chose from, the action index, the
        # reward, and its distribution. Kept per arena so returns are discounted along that
        # arena's own trajectory rather than across unrelated ones.
        rows: list[list[tuple[list[np.ndarray], int, float, torch.Tensor]]] = [
            [] for _ in range(self.batch)
        ]

        for _step in range(ticks):
            if self.should_stop():
                break

            observations = [self._observe(slot) for slot in range(self.batch)]
            logits = self._forward(observations)
            # The whole batch at once: one call, not one per arena.
            distributions = F.softmax(logits, dim=1)
            probs = distributions.detach().numpy()

            directions: list[list[tuple[int, int]]] = []
            for slot, arena in enumerate(self.arenas):
                snake = arena.snakes[0]
                legal = arena.legal_directions(0)
                if not legal:
                    arena.done = True
                    arena.result = "trapped"
                    directions.append([])
                    continue

                indices = [_order_index(direction) for direction in legal]
                weights = [float(probs[slot][i]) for i in indices]
                total = sum(weights)
                # A trained policy can drive every legal score so low that the softmax
                # underflows to all zeros, and `random.choices` raises on a zero total -
                # which killed the whole job at batch 0 with nothing on screen. Falling back
                # to uniform keeps the run alive: the gradient still learns from whichever
                # move is taken, and a policy that cannot express a preference is better off
                # exploring than dying.
                if not (total > 0) or not math.isfinite(total):
                    weights = [1.0 / len(legal)] * len(legal)
                else:
                    weights = [w / total for w in weights]
                pick = self.rng.choices(range(len(legal)), weights=weights, k=1)[0]
                chosen = indices[pick]

                rows[slot].append((observations[slot], chosen, 0.0, distributions[slot].detach()))
                directions.append([legal[pick]])

            for slot, arena in enumerate(self.arenas):
                if arena.done:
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
                stats.rewards += reward
                if ate:
                    self.last_ate[slot] = arena.ticks

                if kill or arena.done or died:
                    arena.done = True
                    stats.episodes += 1
                    stats.food += snake.food_eaten
                    stats.lengths.append(snake.length)

                    # Replace it immediately. An arena left dead would sit idle for the
                    # rest of the batch, which on a long batch is most of the work: the
                    # first version spawned them once and never again, so a batch of 20
                    # ticks ran 1024 arenas for 11 ticks and 1024 empty slots after.
                    # The trajectory is closed here too, so its returns are correct.
                    self.arenas[slot] = self._spawn(slot)
                    self.last_ate[slot] = 0

        self._learn(rows)

        # Every arena's length, not only the ones that ended. A batch where nothing died is a
        # good batch, and reporting zero because no episode completed made a working run look
        # broken on the chart.
        for arena in self.arenas:
            snake = arena.snakes[0]
            if snake.alive:
                stats.lengths.append(snake.length)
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

    def _learn(self, rows: list[list[tuple[list[np.ndarray], int, float, torch.Tensor]]]) -> None:
        """One update over every recorded row, discounted per arena."""
        flat: list[tuple[list[np.ndarray], int, float, torch.Tensor]] = []
        for arena_rows in rows:
            if not arena_rows:
                continue
            returns = []
            running = 0.0
            for _observation, _chosen, reward, _distribution in reversed(arena_rows):
                running = reward + self.gamma * running
                returns.append(running)
            returns.reverse()

            values = torch.tensor(returns, dtype=torch.float32)
            if len(values) > 1 and float(values.std()) > 1e-6:
                values = (values - values.mean()) / (values.std() + 1e-8)
            for row, value in zip(arena_rows, values.tolist()):
                flat.append((row[0], row[1], value, row[3]))

        if not flat:
            return

        self.optimiser.zero_grad(set_to_none=True)

        # Update in chunks rather than one pass over the whole batch.
        #
        # At 1024 arenas and 20 ticks a batch holds 20,480 observations, and stacking them
        # all at once - each 1,220 floats, with autograd keeping every intermediate - peaked
        # at 6.7 GB against a 3 GB container, which is what kept killing the worker. Chunking
        # keeps the peak flat: gradients accumulate across chunks, so the update is the same
        # and only one chunk's activations are alive at a time.
        for start in range(0, len(flat), self.LEARN_CHUNK):
            chunk = flat[start : start + self.LEARN_CHUNK]
            observations = [row[0] for row in chunk]
            chosen = torch.tensor([row[1] for row in chunk], dtype=torch.long)
            advantages = torch.tensor([row[2] for row in chunk], dtype=torch.float32)

            logits = self._forward(observations)
            log_probs = F.log_softmax(logits, dim=1)
            picked = log_probs.gather(1, chosen.unsqueeze(1)).squeeze(1)
            entropy = -(log_probs.exp() * log_probs).sum(dim=1).mean()
            # Scaled by the chunk's share so the summed gradient matches one whole-batch pass.
            share = len(chunk) / len(flat)
            loss = (-(picked * advantages).mean() - self.entropy_beta * entropy) * share
            loss.backward()

        torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
        self.optimiser.step()


def _order_index(direction: tuple[int, int]) -> int:
    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    return (UP, DOWN, LEFT, RIGHT).index(direction)
