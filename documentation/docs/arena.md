# Arena

Two modes, one rulebook.

## Solo

One snake on the board. The score is the length reached; a run ends when the snake fills
the board, dies, or reaches the step cap. This is the benchmarking mode.

## Versus

Two snakes on the same board, moving on the same tick.

### Fair ticks

The server controls each tick:

```python
directions = await asyncio.gather(
    policy_a.act(arena, 0),
    policy_b.act(arena, 1),
)
event = resolve_tick(arena, directions)
```

The tick does not advance until **both** models answer, and both answer from the same
pre-tick snapshot. A model never observes its opponent's pending move: `observation()`
exposes the opponent's body and length, never its direction.

The browser runs the same barrier with `Promise.all`, against the same
`resolve_tick` rules.

### Score decay

Versus scores are a survival budget, not a running total:

```
score = decay_every × (1 + food_eaten) − ticks
```

At `score <= 0` the snake is eliminated. This is what stops two optimised snakes from
circling forever: stalling loses ground, and only food buys time.

### Two rounds

Every versus run plays two rounds:

| Round | Participant A | Participant B | Seed |
|---|---|---|---|
| 1 | slot 0 | slot 1 | S |
| 2 | slot 1 | slot 0 | S |

The slots are exact 180-degree rotations of each other, so swapping them cancels spawn
luck, and reusing the seed means the food stream is identical.

### Collisions

| Situation | Result |
|---|---|
| Head leaves the board | that snake dies (`wall`) |
| Both heads enter the same cell | both die (`head-on`) |
| Heads swap cells | both die (`swap`) |
| Head enters a body cell that is not vacating | that snake dies (`body`) |
| Head enters a tail cell that vacates this tick | legal |
| Score reaches zero | eliminated (`decay`) |

A tail vacates only if its owner survives that tick, so following your own tail is legal
but following someone else's is not guaranteed.
