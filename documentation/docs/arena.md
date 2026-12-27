# Arena

Two modes share one rulebook: solo and versus. The same rules run in the browser and in server evaluation.

## Solo

One snake on the board. The run ends when the snake fills the board, dies, or reaches the step cap. In solo mode, with decay disabled, the score is the snake's length.

## Versus

Two snakes move on the same tick.

### Fair ticks

Both snakes answer from the same pre-tick snapshot. The tick resolves only after both answers arrive, so a slow model delays the tick for its opponent instead of being skipped. The browser runs the barrier with `Promise.all`; the server evaluation runs the same engine function with both policies on the same snapshot.

A model never observes its opponent's pending move: observations expose the opponent's body and length, not its direction.

### Score decay

In versus mode the score is a survival budget:

```
score = decay_every * (1 + food_eaten) - ticks
```

At `score <= 0` the snake is eliminated with reason `decay`. The budget starts with one grace period, and each food eaten buys another period. This stops two snakes from circling forever: stalling loses ground, and only food buys time.

### Two rounds

A match plays two rounds with swapped spawn slots and the same food seed:

| Round | Participant A | Participant B | Seed |
|---|---|---|---|
| 1 | slot 0 | slot 1 | S |
| 2 | slot 1 | slot 0 | S |

Spawn slots are 180-degree rotations of each other, so swapping them removes spawn advantage and reusing the seed replays the same food stream.

### Collisions

| Situation | Result |
|---|---|
| Head leaves the board | That snake dies (`wall`) |
| Both heads enter the same cell | Both die (`head-on`) |
| Heads swap cells | Both die (`swap`) |
| Head enters a body cell that is not vacating | That snake dies (`body`) |
| Head enters its own body cell | That snake dies (`self`) |
| Head enters a tail cell that vacates this tick | Legal |
| Score reaches zero | Eliminated (`decay`) |

A tail vacates only if its owner survives that tick. A reverse direction is replaced with the current direction rather than moving backward.

## Where matches run

Matches and tournaments are played in the browser that starts them. The server stores the match row and the reported result; it does not run the arena for a match. Promotion benchmarks run on the server and are serialised through a single-slot lock.

The match engine supports one or more food cells. Versus training can seed one to four foods; a board refills to its configured food count after each food is eaten.

## Step cap and results

Solo ends on death, a full board, or the step cap. Versus ends when one snake remains, both die, or the step cap is reached. Results are `dead`, `full`, `stepcap`, `draw`, `snake0-wins`, or `snake1-wins`.
