"""Reference REINFORCE implementation, kept as the tests' oracle.

Training runs in the browser now (`frontend/src/train/browserTrainer.ts`); nothing in the
application imports this module. It stays because it is the reference the client's learner
is checked against: the reward terms, the free-space episode budget and the tail penalty
were all developed and pinned here first, and `tests/test_learning.py` still asserts that
this version actually learns.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from shared.engine.observe import build_inputs, score_direction
from shared.engine.rules import resolve_tick
from shared.engine.spawn import create_solo, create_versus
from shared.graph.schema import OUTPUT
from shared.rewards import Rewards, step_reward, versus_reward
from trainer.to_torch import GraphModule, build


@dataclass
class EpisodeStats:
    ticks: int = 0
    starved: bool = False
    length: int = 0
    food: int = 0
    won: bool = False
    died: bool = False
    result: str = ""
    reward: float = 0.0


@dataclass
class TrainConfig:
    width: int
    height: int
    episodes: int
    mode: str = "solo"
    rewards: Rewards = field(default_factory=Rewards)
    decay_every: int = 50
    step_cap: int = 0
    # Solo ends an episode when the snake goes `free_cells` ticks without food. A fixed cap
    # teaches "get big fast, then flail"; this scales the allowance to the room actually
    # left, so a nearly-full snake has to keep working and a small one is not punished.
    use_free_space_budget: bool = True
    seed: int = 42
    learning_rate: float = 1e-3
    gamma: float = 0.99
    entropy_beta: float = 0.01
    # Called with the arena after every resolved tick. The worker batches these into a
    # live stream, so a watcher sees each move as it is played rather than a snapshot
    # every ten episodes.
    on_frame: object | None = None


class Trainer:
    def __init__(self, definition: dict[str, Any], config: TrainConfig) -> None:
        self.definition = definition
        self.config = config
        torch.manual_seed(config.seed)
        self.module, self.ordered_ids, self.ordered_contract = build(
            definition, config.width, config.height
        )
        self.module.train()
        self.optimizer = torch.optim.Adam(
            self.module.parameters(), lr=config.learning_rate
        )
        # Every episode must see a different food stream, otherwise the policy is being
        # fitted to one fixed layout and cannot generalise at all.
        self.episode = 0

    def rebuild_optimizer(self) -> None:
        """Recreate the optimizer so restored weights are not paired with stale state."""
        self.optimizer = torch.optim.Adam(
            self.module.parameters(), lr=self.config.learning_rate
        )

    # -- inference -----------------------------------------------------

    def scores(self, tensors: dict[str, np.ndarray]) -> torch.Tensor:
        # Feed every wired node in declaration order; a graph using only some of the four
        # contract inputs must not be asked for the rest.
        args = [torch.from_numpy(tensors[node_id]) for node_id in self.ordered_ids]
        return self.module(*args)

    def inputs(self, arena, index: int) -> dict[str, np.ndarray]:
        """Feeds for the nodes this graph actually wires.

        A graph may use any subset of the contract inputs, so only the wired ones are
        built. Requiring all four made a graph that reads only `extras` impossible to
        train even though it compiles and runs.
        """
        built = build_inputs(arena, index, self.config.width, self.config.height)
        wired = {name: node_id for node_id, name in self.module.input_nodes.items()}
        return {
            node_id: np.asarray(built[name][0], dtype=np.float32).reshape(
                built[name][1]
            )
            for name, node_id in wired.items()
            if name in built
        }

    # -- one episode ---------------------------------------------------

    def run_episode(self, opponent: Callable[[Any, int], tuple[int, int]] | None = None) -> EpisodeStats:
        config = self.config
        seed = (config.seed + self.episode * 104_729) & 0xFFFFFFFF
        self.episode += 1
        if config.mode == "versus" and opponent is not None:
            arena = create_versus(
                config.width,
                config.height,
                seed,
                decay_every=config.decay_every,
                step_cap=config.step_cap,
            )
        else:
            arena = create_solo(config.width, config.height, seed, step_cap=config.step_cap)

        learner = 0
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        rewards: list[float] = []
        stats = EpisodeStats()
        since_food = 0

        while not arena.done:
            node_inputs = self.inputs(arena, learner)
            logits = self.scores(node_inputs)
            legal = arena.legal_directions(learner)

            if not legal:
                stats.died = True
                break

            # Score only the legal moves. The gradient must use this same distribution:
            # sampling from a masked softmax but differentiating an unmasked one trains
            # the policy on choices it is never allowed to make.
            indices = [_order_index(direction) for direction in legal]
            legal_logits = logits[indices]
            distribution = torch.softmax(legal_logits, dim=0)

            probs = distribution.detach().numpy().tolist()
            choice = random.choices(range(len(legal)), weights=probs, k=1)[0]
            direction = legal[choice]

            log_prob = torch.log_softmax(legal_logits, dim=0)[choice]
            entropy = -(distribution * torch.log_softmax(legal_logits, dim=0)).sum()
            log_probs.append(log_prob)
            entropies.append(entropy)

            if config.mode == "versus" and opponent is not None:
                enemy_direction = opponent(arena, 1)
                directions = [direction, enemy_direction]
            else:
                directions = [direction]

            before_length = arena.snakes[learner].length
            before_alive = arena.snakes[learner].alive
            before_food = arena.snakes[learner].food_eaten
            opponent_alive = len(arena.snakes) > 1 and arena.snakes[1].alive

            resolve_tick(arena, directions)

            if config.on_frame is not None:
                config.on_frame(arena, config)

            snake = arena.snakes[learner]
            ate = snake.food_eaten > before_food
            died = before_alive and not snake.alive
            if config.mode == "versus" and opponent is not None:
                enemy_died = opponent_alive and not arena.snakes[1].alive
                reward = versus_reward(
                    config.rewards,
                    ate=ate,
                    died=died,
                    opponent_died=enemy_died,
                    tick=arena.ticks,
                    decay_every=config.decay_every,
                )
            else:
                won = snake.length >= arena.cells
                reward = step_reward(
                    config.rewards,
                    ate=ate,
                    died=died,
                    won=won,
                    reachable_ratio=_reachable_ratio(arena, learner),
                    tail_open=arena.tail_reachable(learner) if snake.alive else True,
                )
            rewards.append(reward)
            if died:
                stats.died = True

            # Solo budget: end the episode once the snake has spent more ticks than it has
            # free cells left without eating. The allowance shrinks as the board fills, so
            # a snake that traps itself in a pocket has almost no time before it ends.
            if config.use_free_space_budget and arena.snakes[learner].alive:
                since_food = 0 if ate else since_food + 1
                room = arena.reachable_cells(learner)
                if since_food > room:
                    arena.done = True
                    arena.result = "stalled"
                    stats.starved = True
                    break
            _ = before_length

        stats.ticks = arena.ticks
        stats.length = arena.snakes[learner].length
        stats.food = arena.snakes[learner].food_eaten
        stats.won = arena.snakes[learner].length >= arena.cells
        stats.result = arena.result or "stepcap"
        stats.reward = float(sum(rewards))

        self._learn(log_probs, entropies, rewards)
        return stats

    def _learn(
        self,
        log_probs: list[torch.Tensor],
        entropies: list[torch.Tensor],
        rewards: list[float],
    ) -> None:
        if not log_probs:
            return
        returns: list[float] = []
        running = 0.0
        for reward in reversed(rewards):
            running = reward + self.config.gamma * running
            returns.append(running)
        returns.reverse()

        tensor = torch.tensor(returns, dtype=torch.float32)
        if len(tensor) > 1 and float(tensor.std()) > 1e-6:
            tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-8)

        loss = torch.zeros((), dtype=torch.float32)
        for log_prob, entropy, advantage in zip(log_probs, entropies, tensor):
            loss = loss - log_prob * advantage - self.config.entropy_beta * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
        self.optimizer.step()


def _legal_probs(scores: list[float], legal: list[tuple[int, int]]) -> list[float]:
    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    order = (UP, DOWN, LEFT, RIGHT)
    values = []
    for direction in legal:
        index = order.index(direction)
        values.append(scores[index] if index < len(scores) else 0.0)
    peak = max(values)
    exps = [math.exp(min(50.0, value - peak)) for value in values]
    total = sum(exps) or 1.0
    return [value / total for value in exps]


def _order_index(direction: tuple[int, int]) -> int:
    from shared.engine.arena import DOWN, LEFT, RIGHT, UP

    return (UP, DOWN, LEFT, RIGHT).index(direction)


def _reachable_ratio(arena, index: int) -> float:
    """Fraction of the board reachable from the head — the enclosure signal."""
    snake = arena.snakes[index]
    taken = arena.occupied()
    head = snake.head
    seen = {head}
    stack = [head]
    while stack:
        x, y = stack.pop()
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            cell = (x + dx, y + dy)
            if cell in seen or not arena.in_bounds(cell):
                continue
            holders = taken.get(cell, [])
            if any(holder != index for holder in holders):
                continue
            if holders and cell != snake.tail:
                continue
            seen.add(cell)
            stack.append(cell)
    return len(seen) / arena.cells


def greedy_opponent(path: str, width: int, height: int):
    """Frozen ONNX opponent: the opponent's live model, played deterministically."""
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    declared = {item.name for item in session.get_inputs()}

    def act(arena, index: int) -> tuple[int, int]:
        feeds = {}
        for name, (values, shape) in build_inputs(arena, index).items():
            key = {
                "board.self": "self",
                "board.enemy": "enemy",
                "board.food": "food",
                "extras": "extras",
            }[name]
            if key not in declared:
                continue
            feeds[key] = np.asarray(values, dtype=np.float32).reshape(shape)
        raw = session.run(["scores"], feeds)[0]
        legal = arena.legal_directions(index)
        if not legal:
            return arena.snakes[index].direction
        from shared.engine.observe import choose_direction

        return choose_direction(arena, index, list(np.ravel(raw)))

    return act


__all__ = ["EpisodeStats", "TrainConfig", "Trainer", "greedy_opponent"]
