# Competitive AI Snake

An account-based arena where you build neural networks visually, train them on the
server under your own reward settings, promote the trained state, and race or fight it.

**Stack:** Python 3.14 + FastAPI + Granian · PyTorch (trainer only) · ONNX Runtime
(server) + ONNX Runtime Web (browser) · React 19 + TypeScript + Vite · MySQL 8.4 · Caddy

## How it works

```
frontend/  React SPA, served at /app          (built into static/app)
apps/      FastAPI: auth, models, graphs, training control, matches, admin
trainer/   torch worker: compiles graphs, trains (policy / PPO / DQN), writes ONNX
shared/    game engine, graph IR, match protocol, rewards, DB models
```

Inference happens in two places, from one rulebook:

- **Browser** — `/app/play` runs both modes client-side on the compiled ONNX. Both
  snakes act on a barrier: a tick resolves only after every model answers.
- **Server** — ranked matches and tournaments use the same `resolve_tick`, with an
  `asyncio.gather` barrier so a slow model delays the tick for everyone.

`shared/engine` and `frontend/src/game` are pinned against the same golden vectors
(`frontend/tests/golden.json`), so the two engines cannot drift.

## Models

Every model owns two states, and they are separate rows with their own graph, weights,
ONNX artifact and hash:

| State | Written by | Used by |
|---|---|---|
| `private` | training, every batch | the graph editor, the next run, the preview |
| `public` | only `publish_copy` | public inference, opponents, ranked matches |

Nothing else writes the public row, so a training run cannot change what a published model
plays. `private` reports `fit: false` when its tensors were trained on a different graph than
the editor now holds — that is a reported state, not an error, and the next run re-syncs it.

Weights and the compiled artifact live in the state row itself (tensors base64-encoded), so a
graph and its weights always travel together. Editing a graph keeps every tensor that still
fits: inserting an activation costs nothing, and resizing a layer copies the overlapping
block and initialises only the new rows or columns.

Training history is cumulative: `total_episodes`, `total_runs` and `total_seconds` add up
across runs, and the `history` log appends rather than resetting.

Compiled artifacts are keyed by `(graph_hash, board_w, board_h)`, because `Flatten →
Dense` bakes the board area into the weight matrix. Changing the board through the admin
panel marks every ready version `recompile_required`.

A model compiled for a **larger** board can play a smaller arena: the arena is placed in
the top-left of the model's own frame and the uncovered cells are padded as walls (`1.5`),
so it sees the layout it was trained for. A model compiled for a **smaller** board cannot
see a larger arena, and that pairing is refused with the sizes named.

### Copy and settings

**Settings** on a model row renames it, publishes or unpublishes it, and deletes it. Delete
lives in that dialog rather than on the row so it is never one stray click away.

**Copy** makes a new model of yours from the network you are looking at: the graph always,
the trained weights only if you tick the box (off by default, because the usual copy is "same
architecture, fresh start" for an A/B). Nothing else comes along — no versions, logs, reward
config or jobs.

Any model you may *see* can be copied: your own, or somebody's public one. The weights you
may copy follow the same rule the state endpoints enforce — your own private state, or a
public model's published state. A private model's weights are unreachable this way, and
neither is a public model's unpublished training run. A copy always starts **private**, so
copying someone's model never republishes it under your name as a side effect.


## Tensor contract

Inputs, in this order:

| Name | Shape | Meaning |
|---|---|---|
| `self` | `[1, H, W]` | your snake, head = `len`, tail = `1`, divided by length |
| `enemy` | `[1, H, W]` | opponent, same numbering (zeros in solo) |
| `food` | `[1, H, W]` | `1.0` at the food |
| `head` | `[1, H, W]` | `1.0` on the head cell only |
| `walls` | `[1, H, W]` | `1.0` on the border a move cannot enter |
| `trail` | `[1, H, W]` | where my own body recently was, fading with age |
| `extras` | `[N]` | one number per ticked field, in catalogue order (see below) |

Every plane is opt-in per graph: whatever the graph wires becomes an input, and a plane it
does not wire does not exist in that model's ONNX, so wiring a new one changes nothing for
the models that ignore it. `GET /api/models/{id}/tensor-spec` reads the list back off the
graph - it used to be a fourth copy of the contract written out in `tensor_spec()`, which is
why a graph with `trail` wired compiled and then described itself as three planes.

`trail` is the only input that carries time. The `self` plane says where the snake *is*, so a
snake that has been circling for ten ticks and one that has just arrived draw the same picture;
`trail` reads `1.0` for a cell the body gave up one tick ago and fades towards `0` for older
visits, over the `HISTORY` frames the arena keeps (16). A cell the body occupies right now
reads `0` - it is already in `self`. That window is the whole point: a revisit inside sixteen
ticks is visible, a slow orbit is not. It is information only; a model that ignores it circles
exactly as before.

Output: `scores[4]` in `[up, down, left, right]` order. Illegal directions are masked
before the argmax.

### The extras input

`extras` is not a fixed ten any more: the input node names the fields it reads, and `N` is how
many it names. A graph that names none means the legacy ten, which is what every model built
before this compiled to, so nothing older changed shape.

The catalogue (`shared/extras.py`) is one list of ids, labels and help text, served to the
editor by `GET /api/public/spec` and sized into the graph by `shape_graph`. Fields ship in
groups:

| Group | Fields |
|---|---|
| Danger | `fatal_up`, `fatal_down`, `fatal_left`, `fatal_right`, `free_neighbours` |
| Navigation | `tail_dx`, `tail_dy`, `enemy_dx`, `enemy_dy`, `food_dx`, `food_dy` |
| Status | `facing_*`, `self_length_ratio`, `enemy_length_ratio`, `ticks_since_food`, `tick_ratio`, `score_ratio` |
| Loop | `revisit_up`, `revisit_down`, `revisit_left`, `revisit_right` |

`revisit_*` is the `trail` plane read at the four cells a move can enter: how recently my own
body was there, 1 for the tail cell that just moved off it, 0 when it was never mine, is
occupied now, or is off the board. Where `fatal_*` says a move ends the episode, this says it
would be circling. Four numbers instead of four hundred, for a graph that wants the cheap
version — the plane sees the shape of the loop, these see only the next step.

`food_dx`/`food_dy` are the **nearest** food, by Manhattan distance, with ties broken by
position so both engines choose the same cell. There is one food today; the rule is written
that way so a second one does not change what the numbers mean. The `food` plane still carries
every food cell, so a model that needs to weigh a target the enemy can reach first reads the
plane, and the two numbers stay the cheap summary.

`fatal_*` is the engine's own rule, judged from the pre-tick snapshot: off the board, my body,
or the enemy is fatal; **my own tail is not**, because it moves away on the same tick; a reverse
always reads fatal even though it is never offered. Two cases cannot be known from one snapshot
- a head-on collision and a swap, both of which depend on the other snake's choice - so they
are not encoded.

The order of the numbers is the **catalogue's**, never the order boxes were ticked: a graph is
hashed over its config, so click order would otherwise produce two different networks for the
same set of ticks. New models start with the ten plus the four danger bits.

`frontend/tests/extras-golden.json` pins the browser's copy of these numbers to the server's;
`tests/test_extras.py` regenerates it and `frontend/tests/extras.test.ts` checks the browser
agrees, so neither side can drift alone.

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

One place: the server. A run is queued, trains on batches of arenas behind the queue, and
writes the compiled result back to the model's own state as it goes. The browser does not
train - it plays. Solo or versus, against its own live model, a chosen live model, or a random
one, reading the owner's reward settings:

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

One preset ships: **Default**, owned by the `system` account and public. The system account
is what makes it a reference rather than somebody's working copy; an admin may still edit
it, because a starter nobody can fix is worse than no starter. It is installed **once**, by
a marker in `global_settings` — the earlier seeder matched by name on every start, so a
program you deleted came back with a new id on the next deploy. Programs that were once
shipped here (Early game, Route, Route-endgame) are ordinary library entries now: keep them
or delete them, the server no longer installs them.

Votes and favourites are per user, one mark per program and per person; a vote of 0
withdraws it.

### Two states: private and public

A model owns exactly two networks, and they are stored, served and written separately.

| State | Who writes it | Who plays it |
|---|---|---|
| `private` | the trainer, every batch, and the graph editor when it saves | the owner's preview |
| `public` | only a publish, copying the private state whole | the arena, matches, tournaments |

Each row carries its own graph, its own weights (base64 float32) and its own compiled ONNX
(base64 text, because `aiomysql` 0.3 cannot bind a `bytes` parameter: it still calls
`pymysql`'s `escape_bytes_prefixed`, which that library replaced with a placeholder string).
Nothing compares the two rows, so a widened private graph and a narrower public one coexist
without any code having to know which is which.

`GET /api/models/{id}/private` and `/public` return the metadata of each side, including
`fit`: whether the stored tensors have the shapes that graph needs. `fit: false` is a normal
state - it means someone edited a graph after the last training run - and the endpoints say so
instead of failing.

This replaced a single row holding both graphs and one weight file on disk. Every reader had
to guess which pair belonged together, and the browser guessed by copying tensors **by
length**: a `[128,1200]` weight into a `[512,1200]` slot left the rest at its random init and
produced a structurally valid network that played as noise, while the trainer reported the
model was fine.

### One runtime: ONNX

The trainer compiles a finished ONNX graph - the same artifact the promotion benchmark
scores - and stores it in the state row. The browser loads those bytes through ONNX Runtime
Web and runs them. It does not know the architecture, cannot assemble a network of its own,
and cannot be handed weights that do not belong to the graph: the artifact and the tensors
were produced by one process from one graph and escaped together.

The WASM runtime is served from this deployment (`/static/app/assets/ort-wasm-*`), not from a
CDN, so playing a model never depends on a third party.

The single other place the server executes a model is the **promotion benchmark**: publishing
runs twenty episodes so the public metric is measured on fixed hardware and stays comparable
between models. It is serialised through `apps/bench_queue.py`: two promotions at once queue
instead of spiking the box.

Matches and tournaments are played by whichever browser starts them, and the result is posted
back. The server stores the outcome and never runs the arena, which is what keeps its load
flat as users are added.

### Watching a run, and the episode curve

The trainer writes one point per batch - mean, min and max length over the arenas in it -
plus a line to the model log. Both are read back from the database, so a curve survives a
reload, a restart and a different browser.

- **solo** plots length, because surviving longer is what is being learned;
- **versus** plots win rate, because length says nothing about beating an opponent.

`batches: 0` runs open-ended: the job keeps training and the rate controller steers it by the
curve, so a run has no fixed budget to finish.

The **inference preview** plays nine episodes from the compiled private state, a different
food position on each, and can auto-refresh every 20 seconds while the page is visible - a run
writes a new artifact every batch, so a preview left open goes stale within minutes.

Four rules make it readable, all in `frontend/src/train/timeline.ts`:

- **the timeline covers the whole episode.** It used to hold 400 frames and then grow its stride
  by one per tick, so a 2,000-tick game ended at frame 401 and the label - a frame index - read
  "tick 402". That is where the boards appeared to stop. The buffer now keeps a 200-frame opening
  at every tick and samples the rest with a stride that doubles when its budget fills, so the
  last tick of the game is always in the timeline;
- **each board says why it stopped, and when** (`dead · 469`), because holding a last frame with
  no explanation is indistinguishable from a snake that lost interest, and a board that freezes
  mid-board reads as an impossible death unless its own end tick is beside it;
- **the outcome is the engine's own fact.** The engine writes `dead: wall`, so counting
  `result === "dead"` counted nothing and nine deaths read as `died 0 of 9` while the boards
  were red. The count now comes from the snake's `alive` flag, the same one the border uses;
- **the frame a run ends on is always kept.** Sampling skips ticks; when the skipped one was the
  death, the board froze on a live snake with no border. `finish()` appends the end of the run.

### Why the browser no longer trains

It did, on jax-js, writing the same weights the server wrote. It was removed for three
reasons, in order of how much they cost:

- **Throughput.** A tab ran at a few percent of one server worker, and the server worker runs
  at 1024 arenas a batch.
- **A second writer.** Two trainers writing one model meant the last one to finish won, and
  neither knew about the other. That is the kind of bug that only appears when both are busy.
- **A second network.** The browser rebuilt the model from a JSON tensor mirror. A mirror can
  disagree with the tensors next to it, and when it did, nobody could see it.

`@jax-js/jax` remains for the graph editor's shape and cost arithmetic, which is arithmetic on
the graph and needs no weights.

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
| PATCH | `/api/models/{id}` | rename, publish or unpublish |
| POST | `/api/models/{id}/copy` | copy the network into a new model of yours |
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

Dependencies are pinned where upstream breaks each other. `pymysql<1.1.2` is not caution: 1.1.2
replaced `escape_bytes_prefixed` with the string `"DO NOT IMPORT THIS!!!"` and aiomysql 0.3 still
calls it, so every bytes parameter raised `TypeError: 'str' object is not callable` in the driver
and a publish died inside `publish_copy` after a successful compile. Pin the pair, not just one.

The editor's cost estimate and the server's must agree on the same graph, and they did not:
the browser's shape pass ignored a Conv2D's stride, so a 64×10×10 plane was charged as 64×20×20
and `experimental-general-purpose` read 1465 MB / 8.28M parameters in the editor against the
server's 776.9 MB / 2.14M, which refused a save the server would accept. Both now resolve
convolution shapes with the same arithmetic, and `frontend/tests/graph-cost.test.ts` pins the
browser to the server's numbers for that graph. Measured against a real forward and backward at
batch 1024: 426 MB of peak RSS, against 430 MB estimated.

A graph is refused for what it would cost, not for how many weights it has. There is no
parameter cap: weights are four floats each in training, so the owner's 2.14M-parameter graph is
34 MB and ~3 minutes a batch, while the memory estimate (`shared/graph/cost.py`, mirrored in
`frontend/src/train/graphCost.ts`) refuses anything that would take the worker down and the
MAC estimate refuses anything that would hold the queue for hours.

The editor reports what the shape pass would refuse while the wire is being drawn: a 2D grid
into Dense says to add a Flatten block, a grid joined as a flat list says to switch the
Concatenate mode to Stack board layers, and two learned layers with no activation between them
are called out as one layer. Concatenate's axis is a mode dropdown, and a fresh Concatenate
defaults to the axis its first input implies.

The graph's inputs are `board.self`, `board.enemy`, `board.food`, `board.walls`,
`board.trail` and `extras`. There is no `board.head` input: the head is already the brightest
cell of `board.self`, and a second plane for it taught nothing that plane did not already say.
It was removed from the contract, not just the palette, so no graph can be built that needs it.

Every palette entry can be dragged, inputs included. An input drag carries which input it is in
`config.input`, since one kind covers six nodes, and its ghost is the input's own block rather
than a generic one.

A publish request survives a restart. `publish_requested` rides in the version's metrics and
used to be honoured only by the worker pass that compiled it, so a deploy landing in the gap
left a model compiled, unpromoted and stuck on "Queued. Compiling and benchmarking…" (model 26,
`promoted_at: null`, flag still set). The compile claim now also looks at `ready` versions with
the flag, publishes what is there instead of recompiling, and records `publish_error` on the row
if it cannot.

A batch's numbers describe the policy that *played*, so the checkpoint is taken from those
weights. It used to be taken from the module after the optimiser step, which meant a run saved a
network it had never measured while crediting it with the batch's score: job 149 logged
`length avg 12.3` for batch 1 and exported an artifact beside it that played 3.5. `BatchStats`
now carries `played_state`, captured before the update, and the best checkpoint, the rollback
and the published artifact all come from it.

That also explains the one place the panel and the console can differ: the console reports the
batch's own play, which is sampled from the policy, while the preview plays the best checkpoint
greedily. Same weights, two ways of choosing a move.

The rate is not a second controller's business. `apply_rollback` used to halve it under PPO,
which steers its own rate by KL; three live runs stalled with KL at 0 to 2e-5 for a dozen
batches and the length flat at 3.2 (jobs 140, 142, 144). Rollback now restores the weights and
leaves a self-steering rate alone, and the KL controller climbs at 1.5 a batch while KL is
below a tenth of its target instead of 1.02.

Both learners bound their logits to a `LOGIT_RANGE` of 4.0 with a differentiable scale
(`trainer/logits.py`). At a range of 88 the softmax is one-hot and every gradient through it
is zero; a bound keeps the escape route open while still allowing a 0.98 preference. The
served ONNX is not clamped - the argmax is the same, so play is unchanged.

Measured with the bound in place, `ppo`, conv graph, 40 batches of 256, 20x20:

| reward | length | food per life |
|---|---|---|
| `food +10, death -5, -0.01 a tick` | 3.04 | 0.04 |
| the same plus `0.25 x (distance last tick - distance now)` | **13.04** | **10.04** |

That is the difference between a task that cannot be learned in a session and one that can.
Food at 20x20 arrives 0.13 times a life under a near-random policy, so a reward with no
distance term gives the optimiser almost nothing to improve; paying for the *change* in path
distance is dense, and unlike paying for distance itself it cannot be gamed by camping - the
potential form is policy-invariant. The reward editor can build it: a `path` block with the
`distance` port, a `history` read at `nthTick` 1 for the previous position, `subtract`, then
`multiply` by the weight and add it to the rest.

A policy must not be able to freeze itself. Model 26 answered one move to sixty different
boards: its four scores were 88 apart, which is a hard argmax, so every gradient through the
softmax - the policy term and the entropy bonus alike - was zero. The entropy weight was
raised 32x and the entropy stayed at 0.0000. The legacy learner now scales the score range to
`LOGIT_RANGE` (4.0) with a differentiable factor, so a confident policy still has a way back.
The served ONNX is not clamped; the argmax is the same, so play is unchanged.
`tests/test_policy_saturation.py` holds the guard.

`pytest` includes `tests/test_features_e2e.py`: one run that goes through the whole path -
benchmark gate, save, compile, play the artifact in onnxruntime, one real training batch,
copy with and without weights, rename, votes, seeding. It runs the real trainer, so it costs
about half a minute; it exists because the smaller tests each passed while the editor was
hiding a whole group of fields.

Against a deployed instance there is `tests/live_check.py`, which does the same over HTTP and
deletes what it creates:

```bash
SNAKE_URL=https://snake.projectnova.download SNAKE_USER=admin SNAKE_PASS=password \
    python tests/live_check.py            # copy, settings and votes even mid-job; saves wait
    python tests/live_check.py --mutating  # also save, compile, copy, rename
```
