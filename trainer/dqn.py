"""Double DQN over the same graph and the same reward program the policy trainer uses.

This is the reference implementation's learning rule (Double DQN, a replay buffer, a soft target
network, epsilon-greedy exploration), rebuilt against this project's two contracts:

* the network is whatever the user built in the graph editor - this file never names a layer;
* the reward is whatever compiled program the user built - this file never names a term.

Three consequences, all deliberate:

1. **Action space.** The reference chooses left / straight / right, so a reversal cannot be
   expressed. Here the graph output is four scores `[up, down, left, right]`, so the reversal is
   masked to `-inf` before the choice and before the target (`trainer.replay.mask_reverse`). Same
   decision problem, same optimal policy, no change to the graph contract or the ONNX export.
2. **States.** A 20x20 observation is 8 KB, so the buffer keeps boards and expands them through
   `shared.engine.observe.build_inputs` (see `trainer/replay.py`).
3. **Batching.** One gradient step every `LEARN_EVERY` ticks from `MINIBATCH` sampled
   transitions, exactly as the reference does, rather than one step per tick.

`BatchStats` is reused so the page, the history chart, the model log and the job console need no
change when a run switches trainers.
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from shared.engine.arena import OUTPUT_ORDER, Arena
from shared.engine.observe import build_inputs
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo, create_versus
from trainer.batched import BatchStats
from trainer.program import ProgramRunner
from trainer.replay import Board, Replay, Transition, mask_reverse, reverse_index
from trainer.to_torch import GraphModule


class DQNTrainer:
    """One batch is one life per arena; the buffer persists across batches."""

    # The reference implementation's numbers, unchanged except the rate. Adam at 1e-3 suits a
    # 645k-parameter net fed 64 states of 6x6; this graph is smaller and sees 128 arenas a tick,
    # so the same rate moves the weights much further per update. 3e-4 is the starting point
    # and is overridable per job.
    GAMMA = 0.99
    EPSILON_START = 1.0
    EPSILON_MIN = 0.01
    EPSILON_DECAY_EPISODES = 50_000
    REPLAY_CAPACITY = 100_000
    MINIBATCH = 64
    LEARN_EVERY = 4
    TARGET_UPDATE = 0.005
    MAX_GRAD_NORM = 10.0
    DEFAULT_LEARNING_RATE = 3e-4
    # Per-tick ceiling on gradient steps. A batch of 128 arenas pushes 128 transitions a tick,
    # which at one step per four transitions would be 32 steps a tick; that is the reference's
    # density and it is affordable on a 6x6 net, not on a 20x20 one.
    MAX_STEPS_PER_TICK = 32

    PROGRESS_EVERY = 200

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
        capacity: int | None = None,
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
        self.learning_rate = learning_rate
        self.seed = seed
        self.mode = mode
        # Accepted for the same reason as the other two trainers: the job passes one shared
        # keyword set. DQN plays a versus round against the opponent too.
        self.opponent = opponent
        self.foods = max(1, int(foods))
        self.decay_every = decay_every
        self.step_cap = step_cap
        self.on_batch = on_batch
        self.on_progress = on_progress
        self.on_log = on_log
        self.should_stop = should_stop or (lambda: False)

        self.program = ProgramRunner(program)
        self.rng = random.Random(seed)

        self.optimiser = torch.optim.Adam(module.parameters(), lr=learning_rate)
        # A frozen copy, soft-updated every gradient step. Never exported, never trained.
        self.target = copy.deepcopy(module)
        self.target.eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)

        self.buffer = Replay(capacity or self.REPLAY_CAPACITY)
        self.arenas: list[Arena] = []
        self.last_ate: list[int] = []
        self.episode = 0          # arenas spawned, used for seeding
        self.episodes_done = 0    # lives completed, drives epsilon
        self.steps = 0            # gradient steps taken
        self.epsilon = self.EPSILON_START
        self._grad_max = 0.0
        # Pushed transitions not yet learned from. Counted in transitions, not in ticks: a tick
        # pushes one transition per live arena, so a tick-based counter learns a hundred times
        # less often than the reference's "one step every four transitions".
        self._pending_pushes = 0
        # slot -> (board the move was made on, chosen action) for the tick in flight
        self._in_flight: dict[int, tuple[Board, int]] = {}

    # -- lifecycle -------------------------------------------------------------------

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
        self.learning_rate = rate
        for group in self.optimiser.param_groups:
            group["lr"] = rate

    def set_progress(self, progress: float) -> None:
        """Kept for interface parity with the policy trainer.

        There is nothing to anneal here: epsilon is the exploration schedule and it decays with
        episodes completed, not with a fraction of a planned run.
        """
        return

    def observe_entropy(self, mean_entropy: float) -> None:
        return None

    # -- tensors ---------------------------------------------------------------------

    def _arrays(self, built: dict[str, Any]) -> list[np.ndarray]:
        """The graph's inputs for one board, in the module's own node order."""
        order = self.module.order or list(self.module.input_nodes)
        by_name = dict(self.module.input_nodes)
        arrays: list[np.ndarray] = []
        for node_id in order:
            name = by_name.get(node_id, "")
            data, shape = built.get(name, (np.zeros(1), (1,)))
            arrays.append(np.asarray(data, dtype=np.float32).reshape(shape))
        return arrays

    def _observe_arena(self, arena: Arena) -> list[np.ndarray]:
        return self._arrays(
            build_inputs(
                arena, 0, self.width, self.height, fields=self.module.extras_fields
            )
        )

    def _observe_board(self, board: Board) -> list[np.ndarray]:
        return self._observe_arena(board.rebuild(self.width, self.height))

    def _forward_with(self, net: torch.nn.Module, observations: list[list[np.ndarray]]) -> torch.Tensor:
        count = len(observations[0]) if observations else 0
        stacked = [
            torch.from_numpy(np.stack([obs[i] for obs in observations]))
            for i in range(count)
        ]
        return net(*stacked)

    def _forward(self, observations: list[list[np.ndarray]]) -> torch.Tensor:
        return self._forward_with(self.module, observations)

    # -- one batch -------------------------------------------------------------------

    def train_batch(self, max_ticks: int = 20_000) -> BatchStats:
        if not self.arenas:
            self.reset()

        stats = BatchStats()
        finished = [False] * self.batch
        weights_before = {
            name: tensor.detach().clone() for name, tensor in self.module.state_dict().items()
        }
        stats.played_state = weights_before
        steps_before = self.steps

        for _step in range(max_ticks):
            if self.should_stop():
                break
            if all(finished):
                break

            if self.on_progress is not None and _step % self.PROGRESS_EVERY == 0:
                done = sum(1 for flag in finished if flag)
                self.on_progress({
                    "tick": _step,
                    "finished": done,
                    "alive": self.batch - done,
                    "lengths": [
                        arena.snakes[0].length
                        for arena in self.arenas
                        if arena.snakes[0].alive
                    ],
                })

            live = [slot for slot in range(self.batch) if not finished[slot]]
            observations = [self._observe_arena(self.arenas[slot]) for slot in live]

            with torch.no_grad():
                scores = self._forward(observations).tolist()

            self._in_flight.clear()
            for position, slot in enumerate(live):
                arena = self.arenas[slot]
                heading = OUTPUT_ORDER.index(arena.snakes[0].direction)
                masked = mask_reverse(scores[position], heading)
                legal = [index for index, value in enumerate(masked) if value != float("-inf")]
                if self.rng.random() < self.epsilon:
                    choice = self.rng.choice(legal)
                else:
                    choice = max(range(len(OUTPUT_ORDER)), key=lambda index: masked[index])
                # The state is captured before the move, so the transition pairs the board the
                # decision was made on with the action taken from it.
                self._in_flight[slot] = (Board.capture(arena, 0), choice)

            for slot in live:
                arena = self.arenas[slot]
                before_food = arena.snakes[0].food_eaten
                before_alive = arena.snakes[0].alive
                state, choice = self._in_flight[slot]
                directions = [OUTPUT_ORDER[choice]]
                if len(arena.snakes) > 1:
                    directions.append(
                        self.opponent.act(arena, 1)
                        if self.opponent is not None
                        else arena.snakes[1].direction
                    )
                resolve_tick(arena, directions)
                stats.ticks += 1

                snake = arena.snakes[0]
                ate = snake.food_eaten > before_food
                died = before_alive and not snake.alive
                won = snake.length >= arena.width * arena.height

                reward, kill, logs = self.program.reward(
                    arena, 0,
                    last_ate_tick=self.last_ate[slot],
                    ate=ate, died=died, won=won,
                )
                for message in logs:
                    if self.on_log is not None:
                        self.on_log(message)
                stats.rewards += reward
                if ate:
                    self.last_ate[slot] = arena.ticks

                ended = bool(kill or arena.done or died)
                self.buffer.push(
                    Transition(
                        state=state,
                        action=choice,
                        reward=float(reward),
                        # No transition ever crosses a life: a terminal row stores its own state
                        # as the next one and carries `done`, so no value leaks through a death.
                        next_state=state if ended else Board.capture(arena, 0),
                        done=ended,
                    )
                )
                self._pending_pushes += 1

                if ended:
                    finished[slot] = True
                    stats.episodes += 1
                    stats.food += snake.food_eaten
                    stats.lengths.append(snake.length)
                    self.arenas[slot] = self._spawn(slot)
                    self.last_ate[slot] = 0

            self._in_flight.clear()

            # One gradient step per `LEARN_EVERY` transitions, from a fresh sample - the
            # reference's schedule, and the reason each experience is worth many updates. The
            # loop drains the backlog a tick creates (one transition per live arena) and is
            # bounded so a wide batch cannot turn one tick into an hour.
            drained = 0
            while (
                self._pending_pushes >= self.LEARN_EVERY
                and len(self.buffer) >= self.MINIBATCH
                and drained < self.MAX_STEPS_PER_TICK
            ):
                self._pending_pushes -= self.LEARN_EVERY
                self._learn()
                drained += 1

        stats.steps = self.steps - steps_before
        stats.displacement = stats.steps * self.learning_rate
        stats.grad_norm = self._grad_max
        self._grad_max = 0.0
        stats.complete = all(finished)

        with torch.no_grad():
            moved = 0.0
            for name, tensor in self.module.state_dict().items():
                before = weights_before.get(name)
                if before is not None and before.shape == tensor.shape:
                    moved += float((tensor.detach() - before).pow(2).sum())
            stats.weight_delta = math.sqrt(moved)

        self.episodes_done += stats.episodes
        self.epsilon = max(
            self.EPSILON_MIN,
            self.EPSILON_START
            - (self.EPSILON_START - self.EPSILON_MIN)
            * min(1.0, self.episodes_done / max(1, self.EPSILON_DECAY_EPISODES)),
        )

        for slot, arena in enumerate(self.arenas):
            if not finished[slot]:
                stats.lengths.append(arena.snakes[0].length)
        return stats

    # -- learning --------------------------------------------------------------------

    def _learn(self) -> None:
        items = self.buffer.sample(self.MINIBATCH, self.rng)
        if not items:
            return

        states = [self._observe_board(item.state) for item in items]
        nexts = [self._observe_board(item.next_state) for item in items]

        q_values = self._forward(states)
        with torch.no_grad():
            online_next = self._forward(nexts)
            target_next = self._forward_with(self.target, nexts)
            keep = torch.ones((len(items), len(OUTPUT_ORDER)), dtype=torch.bool)
            for row, item in enumerate(items):
                keep[row, reverse_index(item.next_state.heading)] = False
            # The reversal is excluded from the target as well as the choice, so its value can
            # never be learned as reachable and can never be maximised into.
            online_next = online_next.masked_fill(~keep, float("-inf"))
            target_next = target_next.masked_fill(~keep, float("-inf"))
            best_actions = online_next.argmax(dim=1, keepdim=True)
            next_values = target_next.gather(1, best_actions).squeeze(1)
            rewards = torch.tensor([item.reward for item in items], dtype=torch.float32)
            dones = torch.tensor([1.0 if item.done else 0.0 for item in items])
            expected = rewards + self.GAMMA * next_values * (1.0 - dones)

        actions = torch.tensor([item.action for item in items], dtype=torch.long)
        taken = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(taken, expected)

        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.MAX_GRAD_NORM)
        self.optimiser.step()
        self._grad_max = max(self._grad_max, float(norm))
        self.steps += 1

        with torch.no_grad():
            for target_parameter, parameter in zip(
                self.target.parameters(), self.module.parameters(), strict=False
            ):
                target_parameter.data.mul_(1.0 - self.TARGET_UPDATE).add_(
                    parameter.data, alpha=self.TARGET_UPDATE
                )
