"""The other snake in a versus run.

A versus arena holds two snakes and one of them is learning. The other one is the opponent,
and it has to actually play: `resolve_tick` keeps a snake going straight when it is handed no
direction, so a versus run with no opponent is a run against a snake that walks into the first
wall. That is what versus was before this module.

Two kinds, both frozen:

- self: a copy of the learner's own weights, refreshed at the end of every batch. The learner
  then plays against the policy it had one batch ago. Paired with alternating spawns (see the
  trainer), the learner spends half of each batch in each seat, so both sides of the matchup
  are trained - which is what "both sides learn" means when there is one set of weights.
- another model: a network built from that model's *public* state and frozen there. Only the
  learner updates; the other model belongs to whoever owns it, and this job has no business
  changing it.

The opponent picks greedily among its *surviving* moves: never a reversal, never a wall, never a
body. The learner is still free to choose a fatal move - that is how it learns what death costs -
but a sparring partner that walks into a wall is a partner that teaches nothing, and it made
versus look like it was training against an opponent when it was training against a suicide.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from shared.engine.arena import OUTPUT_ORDER, Arena
from shared.engine.observe import build_inputs


class FrozenOpponent:
    """A network that plays one seat and never learns."""

    # One side learns. Another model's weights are not this job's to change, so its outcomes
    # stay out of the loss.
    bilateral = False

    def __init__(self, module: torch.nn.Module, width: int, height: int, label: str = "") -> None:
        self.module = module.eval()
        self.width = width
        self.height = height
        self.label = label
        # The feeds this graph actually wires, in the order the module's forward expects.
        self.fields = getattr(module, "extras_fields", None)
        names = {node_id: name for node_id, name in module.input_nodes.items()}  # type: ignore[attr-defined]
        self._feeds = [(node_id, names[node_id]) for node_id in module.order]  # type: ignore[attr-defined]

    # -- inference -----------------------------------------------------

    def scores(self, arena: Arena, index: int) -> torch.Tensor:
        built = build_inputs(arena, index, self.width, self.height, fields=self.fields)
        args = []
        for _node_id, name in self._feeds:
            array, shape = built[name]
            args.append(
                torch.from_numpy(np.asarray(array, dtype=np.float32).reshape(shape))
            )
        with torch.no_grad():
            scores = self.module(*args)
        # A single row in, a single row out - but a graph with one observation can come back
        # as (4,) instead of (1, 4), and indexing that gives a scalar.
        return scores[0] if scores.dim() > 1 else scores

    def act(self, arena: Arena, index: int = 1) -> tuple[int, int]:
        """The surviving move this opponent makes from `index`, or a straight line if trapped."""
        if index >= len(arena.snakes) or not arena.snakes[index].alive:
            return arena.snakes[index].direction
        legal = arena.legal_directions(index)
        if not legal:
            # Nowhere to go. Step straight and let the engine decide; the alternative is a
            # second rule for being trapped that the learner does not have.
            return arena.snakes[index].direction
        scores = self.scores(arena, index).detach().numpy()
        return max(legal, key=lambda direction: float(scores[OUTPUT_ORDER.index(direction)]))

    def __call__(self, arena: Arena, index: int = 1) -> tuple[int, int]:
        return self.act(arena, index)


class SelfOpponent(FrozenOpponent):
    """A copy of the learner's own network, so both sides of the matchup are the same policy."""

    # Both sides learn: with `bilateral` the learner takes the far seat on alternate arenas,
    # and the whole batch trains the one network from both of them.
    bilateral = True

    def __init__(self, module: torch.nn.Module, width: int, height: int) -> None:
        import copy

        clone = copy.deepcopy(module)
        super().__init__(clone, width, height, label="self")

    def refresh(self, module: torch.nn.Module) -> None:
        """Take the learner's current weights. Called between batches, never inside one:
        an opponent that moves mid-rollout makes the advantage of one tick depend on which
        tick it was."""
        with torch.no_grad():
            for name, tensor in module.state_dict().items():
                target = self.module.state_dict().get(name)
                if target is not None and target.shape == tensor.shape:
                    target.copy_(tensor)


def from_state(
    definition: Mapping[str, Any],
    width: int,
    height: int,
    tensors: Mapping[str, Any],
    label: str = "",
) -> FrozenOpponent:
    """Build a frozen opponent from a stored state (encoded tensors) and its graph.

    Weights that do not fit the graph in front of them are dropped rather than resized: an
    opponent is not something to fit, and a half-loaded network plays worse than a small one
    that loaded whole.
    """
    from trainer.to_torch import build

    module, _ids, _names = build(dict(definition), width, height)
    own = module.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    for name, value in tensors.items():
        target = own.get(name)
        if target is None:
            continue
        source = torch.as_tensor(np.asarray(value))
        if source.shape == target.shape:
            loaded[name] = source
    if loaded:
        module.load_state_dict(loaded, strict=False)
    return FrozenOpponent(module, width, height, label=label)


def play(opponent: FrozenOpponent | None, arena: Arena, index: int = 1) -> list[tuple[int, int]]:
    """The opponent's move, as the list `resolve_tick` wants for that seat."""
    if opponent is None or index >= len(arena.snakes) or not arena.snakes[index].alive:
        return []
    return [opponent.act(arena, index)]
