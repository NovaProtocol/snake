"""Keep a policy's logits inside a range where the softmax still has a gradient.

Both learners can drive their scores far enough apart that one move is certain and the
gradient through the softmax is zero. Model 26 reached 88 for exactly that reason and then
could not be moved by any entropy weight; job 140's PPO arm reached it too, dying in six ticks
with the entropy at 0.178 while the weights were still being updated.

The bound is a differentiable scale, not a clamp: a policy at the limit still prefers one move
98% of the time, but the gradient that could change its mind never vanishes.
"""

from __future__ import annotations

import torch

# Four logits at this range give 0.98 for the favourite, so a confident policy is expressible;
# 88 gives 1.0000 and no gradient.
DEFAULT_RANGE = 4.0


def bounded(logits: torch.Tensor, span: float = DEFAULT_RANGE) -> torch.Tensor:
    """Return the logits with each row's range at most `span`, keeping the gradient.

    Recentring on the row's maximum is free: softmax cannot see a constant shift. The scale is
    clamped at 1 so a policy already inside the range is untouched.
    """
    if span <= 0 or logits.numel() == 0:
        return logits
    centred = logits - logits.max(dim=1, keepdim=True).values
    width = centred.max(dim=1, keepdim=True).values - centred.min(dim=1, keepdim=True).values
    scale = torch.clamp(span / width.clamp(min=1e-6), max=1.0)
    return centred * scale
