# Inference

`/inference` builds one board per network returned by `GET /api/networks`.

## Controls

- **Seed** — fixes the food candidate sequence. Every board uses the same seed;
  same-sized boards therefore see the same food positions.
- **Tick rate** — how many moves happen per second.
- **Working only** — hides networks whose exported evaluation did not fill the
  board on at least 90% of 50 runs.
- **Run all** — starts every visible board in one scheduler.
- **Run / Stop** — one board on its own.

## Lockstep

A tick is a barrier:

1. Every active board computes its next direction in parallel.
2. A board shows a **waiting** badge while the barrier is held.
3. Only after the slowest board finishes does every board commit its move.

The scheduler in `static/js/snake/scheduler.js` is unit tested against fake
runtimes with different decision delays, so a fast board cannot move ahead of a
slow one.

## Legal moves

A direction is scored only when it is not the reverse of the current direction
and the immediate next cell is not a wall or the snake's body. If no direction
is legal, the board is trapped.

## Empty state

With no networks in the directory, the page shows:

> No neural networks have been trained yet.
