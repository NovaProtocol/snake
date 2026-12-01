# Competitive AI Snake

An account-based arena where you build neural networks visually, train them on the
server under your own reward settings, promote the trained state, and race or fight it.

**Stack:** Python 3.14 + FastAPI + Granian · PyTorch (trainer only) · ONNX Runtime
(server) + ONNX Runtime Web (browser) · React 19 + TypeScript + Vite · MySQL 8.4 · Caddy

## How it works

```
frontend/  React SPA, served at /app          (built into static/app)
apps/      FastAPI: auth, models, graphs, training control, matches, admin
trainer/   torch worker: compiles graphs, runs REINFORCE, writes checkpoints
shared/    game engine, graph IR, match protocol, rewards, DB models
```

Inference happens in two places, from one rulebook:

- **Browser** — `/app/play` runs both modes client-side with ONNX Runtime Web. Both
  snakes act on a barrier: a tick resolves only after every model answers.
- **Server** — ranked matches and tournaments use the same `resolve_tick`, with an
  `asyncio.gather` barrier so a slow model delays the tick for everyone.

`shared/engine` and `frontend/src/game` are pinned against the same golden vectors
(`frontend/tests/golden.json`), so the two engines cannot drift.

## Models

Every model owns two states:

| State | Used by |
|---|---|
| `live_model` | public inference, opponents, ranked matches |
| `live_training_state` | mutated by training |

**Promote to Live** copies the training artifact into the live slot and bumps the
version. Training never touches the live slot.

Weights are persisted next to each artifact as `model.state.pt`. Export serialises the
module that was trained, and a new training run resumes from the saved state instead of
restarting — so episodes accumulate. Editing a graph keeps every tensor that still fits:
inserting an activation costs nothing, and resizing a layer copies the overlapping block
and initialises only the new rows or columns. The outcome is reported on the version as
`metrics.weights`.

Training history is cumulative too: `total_episodes`, `total_runs` and `total_seconds` add
up across runs, and the `history` log appends rather than resetting, so you can always see
how long a model has actually been trained.

Compiled artifacts are keyed by `(graph_hash, board_w, board_h)`, because `Flatten →
Dense` bakes the board area into the weight matrix. Changing the board through the admin
panel marks every ready version `recompile_required`.

A model compiled for a **larger** board can play a smaller arena: the arena is placed in
the top-left of the model's own frame and the uncovered cells are padded as walls (`1.5`),
so it sees the layout it was trained for. A model compiled for a **smaller** board cannot
see a larger arena, and that pairing is refused with the sizes named.

## Tensor contract

Inputs, in this order:

| Name | Shape | Meaning |
|---|---|---|
| `self` | `[1, H, W]` | your snake, head = `len`, tail = `1`, divided by length |
| `enemy` | `[1, H, W]` | opponent, same numbering (zeros in solo) |
| `food` | `[1, H, W]` | `1.0` at the food |
| `extras` | `[10]` | facing one-hot, own/enemy length ratio, food Δx/Δy, tick, score |

Output: `scores[4]` in `[up, down, left, right]` order. Illegal directions are masked
before the argmax.

## Graph builder

Nodes: Dense, Conv2D, ReLU, LeakyReLU, GELU, Tanh, Sigmoid, Concatenate, Flatten,
Global Avg Pool, MaxPool2D, plus the four inputs and one output.

There are **no structural restrictions**. A ReLU may sit directly on a board plane, a
Concat may join anything of equal rank, and duplicated branches are preserved by slot
order. Only tensor-shape errors are reported, and they name the node that would fail.

## Game modes

**Solo** — one snake, maximise length in minimum ticks. Score is length.

**Versus** — two snakes, simultaneous ticks. Score starts at one grace period, each food
buys another, and it drains 1 point per `decay_every` ticks. At zero the snake is
eliminated, so circling cannot stall a match.

Every versus run is **two rounds**: round 2 swaps spawn slots and reuses the same food
seed, so neither side wins on spawn luck.

## Training

Two places, sharing one weight format. The browser downloads the model's weights, runs
REINFORCE on jax-js, and uploads the result; the server trains the same weights in batches of
arenas behind a queue, so a run can start in the browser, continue on the server, and go back.
Solo or versus, against its own live model, a chosen live model, or a random one, reading the
owner's reward settings:

| Setting | Meaning |
|---|---|
| `food` | reward per food eaten |
| `death` | penalty on death |
| `step` | per-tick penalty |
| `space` | bonus for keeping reachable space |
| `win` | bonus for filling the board |
| `max_steps_without_food` | episode cap without progress |

### Server training

`POST /api/models/{id}/queue` puts a run in the queue: `batches` of `batch_size` arenas, the
compiled reward program, and a population size. One job per user, two running at a time, in
arrival order; a job can be cancelled at any point without losing the batches already learned.

`batches: 0` means **open-ended**. There is no end date to divide a learning-rate budget by, so
the rate is steered by the curve instead (`trainer/controller.py`): food a life is smoothed
against its own batch-to-batch noise, the rate is raised while batches keep beating the best,
halved when a batch falls past that noise, and the best weights are reloaded after two drops in
a row. Every decision and the number behind it go to the log.

### Learners

Three, selected per job by `trainer` on `POST /api/models/{id}/queue`. The graph and the reward
program are the same three; only the estimator changes.

| `trainer` | Estimator | Batch is |
|---|---|---|
| `policy` (default) | REINFORCE on `r_t - V(s_t)`, one tick at a time | one tick across every arena |
| `ppo` | clipped policy gradient on 128-tick rollouts, GAE `lambda .95`, `gamma .99` | one 128-tick rollout |
| `dqn` | Double DQN, replay 100k, target net `0.005`, epsilon 1 -> 0.01 | one step per four transitions |

`policy` learns from the reward of a single move against the value of the position it was made
from. Nothing that pays off twenty ticks later carries a gradient through it, and on a 20x20
board almost everything does; that is why its curve flattens at length 10-14 and stays there.
`ppo` keeps the return, so a death fifty ticks later charges the opening that caused it.

A batch is cut into **512-sample minibatches, between four and thirty-two of them**, rather than
a fixed four. Both numbers were measured: at 20x20 and 512 arenas a fixed four made the minibatch
grow to a size whose activations peaked at 3.5 GB - more than the container's limit - and the same
change learns faster (6x6 at 25 batches: length 4.55 with four, 5.91 with thirty-two).

`ppo` also owns two things the legacy trainer tuned by hand: a **critic over the observation**
(a small convolution, not the 17 hand-built features) and a **KL controller** on the rate. Its
entropy coefficient is a target, not a weight: it moves both ways, with a floor, towards
`fraction * ln 3` - entropy over the three legal moves, because the 180-degree move is masked to
`-inf` before the softmax and was never available. Both are logged per batch as `ev` (explained
variance - near zero means the baseline is noise) and `kl`/`clip`.

Policy and critic step through separate optimisers with separate gradient clips. A single shared
optimiser let a critic regressing a -100 death produce a gradient large enough to eat the clip,
and the policy stopped moving while the value loss fell.

Each batch reports what the optimiser did, not only what the policy scored - `adv` (advantage
spread), `ent` (entropy), `w` (the effective entropy coefficient, beta x boost, so the line says
how hard the loss is charging a committed policy), `|dw|` (how far the weights moved), `disp`
(steps x rate, the run's accumulated displacement). A flat curve with `adv` near zero is a
signal problem; a flat curve with `disp` near zero is a rate problem; the two look identical on
a chart of length alone.

Every batch also appends a line to the **model's permanent log** (`model_logs`), which survives
jobs and is cleared only when the weights are reset. `GET /api/models/{id}/log?after=<id>`
pages it oldest first; the Train page shows it under the server panel.

### Reward programs

The fixed reward terms can be replaced with a **typed block graph** that computes the
training reward. Each model can have its own, saved as private (only the owner sees it) or
public (anyone can read it).

Ports carry a type — number, position, true/false, or a list of areas — so a position
cannot be wired into a multiplier and silently read as zero. Sources read the snake (length,
head, tail, neck, food eaten, score, alive), the board (food position, size, tick, open
areas) and the game (ticks since food, reachable cells, whether the tail is still reachable).
Operators cover arithmetic, comparison, boolean logic, if/then/else, distance (Euclidean or
Manhattan, and only the chosen one is computed), path finding, and counting open areas.
Exactly one Reward block is allowed, and it is what the model is trained against.

`neck` and "last move" are derived from the body — the cell behind the head — so nothing
needs saving and it stays correct across a reset. A length-1 snake has no second cell, and
that case falls back to the head rather than reading out of bounds.

The editor shows the range your program actually produces on a live arena, and says that a
reward is normally between -1 and 1. Nothing is capped: a program that returns 1000 still
trains, it just drowns out every other term.

Two presets ship: **Default** (progress toward food, plus a small per-tick cost) and
**Early game** (pays for closing the distance to the food, measured against the previous
cell, which teaches approach before survival).

### One runtime: jax-js

Everything the browser does with a model runs on **jax-js**: training, arena play, matches
and tournaments. A model is fetched as its graph plus named tensors, so there is no ONNX
file and no WASM runtime in the client path — ONNX Runtime Web is not a dependency.

The single exception is the **promotion benchmark**. Publishing a model runs twenty episodes
on the server so the public metric is measured on fixed hardware and stays comparable
between models. It is the only place the server executes a model, and it is serialised
through `apps/bench_queue.py`: two promotions at once queue instead of spiking the box.

Matches and tournaments are played by whichever browser starts them, and the result is
posted back. The server stores the outcome and never runs the arena, which is what keeps
its load flat as users are added.

### Watching a run, and the episode curve

"Follow the run" streams one frame per tick and **records the moves, not the board**: each
tick stores a single direction index per snake, so a 3,800-tick episode is about 30 kB
instead of roughly 5.7 MB of snapshots. Scrubbing replays from the spawn state, which is
exact because the engine is deterministic.

Recordings live in the tab that made them and are never uploaded. Reloading discards them.

Under the run statistics there is a per-episode curve, saved to the server:
- **solo** plots length, because surviving longer is what is being learned;
- **versus** plots win rate, because length says nothing about beating an opponent.

Autosave is checked when an episode finishes: if more than 30 seconds have passed since the
last successful save, the accumulated points are sent. A resend overwrites by episode number
rather than duplicating, so a failed save is safe to retry.

Episodes can also run "until stopped", which disables the episode count and lets the run
end when you press Stop.

### Training in the browser

The training page also trains on your own machine. The browser downloads the model's
current weights, runs REINFORCE there on jax-js, and uploads the result; the server never
executes the optimization loop. That keeps server load flat as users are added, at the cost
of trusting the client with the arithmetic.

The upload lands in the same `.state.pt` the server-side trainer writes, so there is still
one artifact, one compile step, and one promotion gate. Uploading is merged into the stored
state rather than replacing it, and the graph hash is checked, so weights trained against a
different graph are refused.

`jax-js` is loaded on demand — its chunk is fetched only when someone starts training, so
it costs nothing on any other page.

## Account types

- **user** — owns models, graphs, reward settings, and training runs.
- **admin** — plus: board size, decay interval, match step cap, user management,
  model listing, tournaments, and server/training status.

The admin account is seeded from `ADMIN_USER` / `ADMIN_PASS` and reconciled on every
boot.

## API

Everything JSON lives under `/api`. Highlights:

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/auth/register` · `/api/auth/login` · `/api/auth/logout` | session cookie |
| GET/POST | `/api/models` | list / create |
| GET/PUT | `/api/models/{id}/graph` | graph definition |
| POST | `/api/models/{id}/graph/validate` | shape check, returns the failing node |
| POST | `/api/models/{id}/compile` | queue a compile |
| POST | `/api/models/{id}/promote` | copy training state to live |
| GET/PUT | `/api/models/{id}/rewards` | reward settings |
| POST | `/api/training/jobs` | start training |
| POST | `/api/training/jobs/{id}/{pause,resume,stop}` | control a run |
| GET | `/api/training/jobs/{id}/events` | SSE progress |
| POST | `/api/matches` | start a two-round match |
| GET | `/api/matches/{id}/events` | SSE tick stream |
| POST | `/api/tournaments` | admin: every-pair tournament |
| GET/PATCH | `/api/admin/settings` | admin: board, decay, step cap |
| GET | `/api/public/models` | models with a ready live version |
| GET | `/health` | liveness |

Live views use **SSE**, not WebSockets: the gate does not proxy upgrades.

## Ports

| Service | Port |
|---|---|
| Caddy | `7090` (host loopback) |
| App | `7091` (internal) |
| Documentation | `8005` (internal) |
| MySQL | internal only |

## Quick start

```bash
cd snake
export DEPLOYMENT_TYPE=debug
export SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
export MYSQL_PASS=dev-password
export ADMIN_USER=admin
export ADMIN_PASS=change-me
export DATABASE_URL=sqlite+aiosqlite:///./dev.db

cd frontend && npm install --include=dev && npm run build && cd ..
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

`SECRET_KEY`, `MYSQL_PASS`, `ADMIN_USER` and `ADMIN_PASS` have no defaults: the app
refuses to boot without them.

Open `http://127.0.0.1:7091/app`. The trainer runs separately:

```bash
python -m trainer.worker
```

## Tests

```bash
pytest                      # backend: auth, engine, graph, matches, training, SPA
cd frontend && npm test     # TS↔Python engine parity
cd frontend && npm run build
```
