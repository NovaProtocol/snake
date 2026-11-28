# API

All JSON. Session auth uses an `HttpOnly` cookie (`snake_token`, `SameSite=Lax`).

## Auth

| Method | Path | Body | Notes |
|---|---|---|---|
| POST | `/api/auth/register` | `{username, password}` | 201, sets the cookie |
| POST | `/api/auth/login` | `{username, password}` | 200, sets the cookie |
| POST | `/api/auth/logout` | — | clears the cookie |
| GET | `/api/auth/me` | — | 401 when signed out |

## Models

| Method | Path | Notes |
|---|---|---|
| GET | `/api/models` | owned models, admins see all |
| POST | `/api/models` | `{name, preset}` |
| GET/PATCH/DELETE | `/api/models/{id}` | patch `name` / `is_public` |
| GET/PUT | `/api/models/{id}/graph` | graph definition; PUT returns `cost` and refuses an unaffordable graph with 422 |
| POST | `/api/models/{id}/graph/validate` | `{ok, error, shapes}` — never refuses a structure |
| GET | `/api/models/{id}/tensor-spec` | shapes and orders for the current board |
| GET/PUT | `/api/models/{id}/rewards` | legacy reward config; the loss now comes from a reward program |
| POST | `/api/models/{id}/publish` | compile, benchmark and promote in one call; waits for the worker and returns the report |
| POST | `/api/training/models/{id}/benchmark` | 202 `{id}` — times 3 real learning ticks on the trainer container; poll for the result |
| GET | `/api/training/benchmarks/{id}` | `{status, error, result}` — `failed` carries the reason, never a zero |
| GET | `/api/training/models/{id}/benchmark` | `{benchmarked, result}` for the stored wiring — `benchmarked: false` is a normal state |
| POST | `/api/models/{id}/compile` | queue a compile only; does not affect the public model |
| POST | `/api/models/{id}/promote` | promote an already-compiled state |
| GET | `/api/models/{id}/training-weights` | current training weights as JSON, for client training |
| POST | `/api/models/{id}/weights` | accept browser-trained weights and queue a compile |
| POST | `/api/matches/{id}/result` | store a match the browser played |
| POST | `/api/tournaments/{id}/entries/{entry}/result` | store one pairing's outcome |
| GET | `/api/public/models/{id}/weights` | graph + tensors for client inference |
| GET | `/api/models/{id}/series` | `{solo, versus}` — per-episode curves |
| POST | `/api/models/{id}/series` | append episodes to a curve; keyed by episode so a resend does not duplicate |
| POST | `/api/models/{id}/promote` | training → live, bumps the version |
| GET | `/api/models/{id}/versions` | |

## Graph limits

A graph is checked when it is **saved**, not only when training is queued. The builder shows the
same estimate live, but a browser check is not a control — `PUT /api/models/{id}/graph` is a
public endpoint and can be called directly.

| Limit | Value | Why |
|---|---|---|
| parameters | 2,000,000 | Refused on a cheap path first, before shaping: one Dense of 500,000 units passes the shape pass and costs 600M. |
| multiply-adds per snake | 40M | A graph costing hours per batch does not crash anything — it holds the only queue slot and starves everyone. |
| training memory at batch 1024 | 1,000 MB | Exceeding it kills the worker, which affects every user on the box. |
| blocks | 400 | Count is its own cost; 25× the largest preset. |

The check shapes **partially**, so an unwired block is fine — dropping a node and saving before
wiring it is normal. Only what reaches the output is charged for, matching the trainer, which
never evaluates a disconnected branch.

## Reward programs are independent of models

A program is a standalone library entry. It is not attached to a model, no model owns one, and
the API exposes no `/models/{id}/reward-program` route — the two are combined when a run is
started and never stored together.

`reward_programs.model_id` is nullable and unused; older rows keep whatever value they had.

## Releasing a model

`POST /api/models/{id}/publish` copies the training **graph and weights together** onto the
public model, in one step. They used to be published separately, which let the live slot hold
weights trained on one architecture while public play loaded another.

There is no `/graph/publish` route.

## Graph benchmark

A graph must be **measured before it can be saved**. One run holds the only queue slot for its
whole duration, so a graph that takes hours per batch stops everyone else training — the harm is
starvation, not a crash, which is why the gate is a measured batch time rather than an arithmetic
cap on parameters.

| Method | Path | Notes |
|---|---|---|
| POST | `/api/models/{id}/benchmark` | 202 `{id}` — `{definition}`, no reward program needed |
| GET | `/api/models/{id}/benchmark/{bench_id}` | `{status, error, result}`; `failed` always carries a reason |

The gate is on `PUT /api/models/{id}/graph`: it returns **409** unless a `done` benchmark exists
whose `graph_hash` matches the submitted definition and whose result has `within_limit: true`.
Per wiring, not per model — editing the graph invalidates the measurement — and a failed or
timed-out benchmark never satisfies it, or the graphs worth refusing would be the ones that pass.

`MAX_SECONDS_PER_BATCH = 500`. Both shipped models are far inside it (champion ~271 s, sprint
~102 s), and a 666k-parameter conv stack that passes every arithmetic cap measures ~11,900 s and
is refused.

The measurement uses a **neutral reward program** when none is supplied: a save happens before
anyone has chosen an objective, and the cost of a step does not depend on which one is used.

## Training

| Method | Path | Notes |
|---|---|---|
| POST | `/api/training/jobs` | `{model_id, mode, episodes, opponent_kind?, opponent_model_id?}` |
| GET | `/api/training/jobs` | own jobs |
| GET | `/api/training/jobs/{id}` | |
| POST | `/api/training/jobs/{id}/{pause,resume,stop}` | |
| GET | `/api/training/jobs/{id}/events` | SSE: history frames, then status |
| GET | `/api/training/jobs/{id}/snapshot.onnx` | the current training state |

## Matches and tournaments

| Method | Path | Notes |
|---|---|---|
| POST | `/api/matches` | `{model_a_id, model_b_id, seed?, decay_every?}` |
| GET | `/api/matches` · `/api/matches/{id}` | |
| GET | `/api/matches/{id}/events` | SSE tick stream |
| POST | `/api/tournaments` | admin; every pair, aggregated leaderboard |
| GET | `/api/tournaments` · `/api/tournaments/{id}` | standings included |

## Admin

| Method | Path | Notes |
|---|---|---|
| GET/PATCH | `/api/admin/settings` | board, decay_every, match_step_cap |
| GET | `/api/admin/users` · PATCH `/api/admin/users/{id}` | |
| GET | `/api/admin/models` | every model with version status |
| GET | `/api/admin/status` | queue depth, sessions, data dir |

## Public

| Method | Path | Notes |
|---|---|---|
| GET | `/api/public/spec` | board, tensor spec, decay, step cap |
| GET | `/api/public/models` | models with a ready live version |
| GET | `/api/public/models/{id}/model.onnx` | the live bytes |
| GET | `/health` | `{"status": "ok"}` |

## Errors

`{"error": "message"}` with a matching status. A shape failure returns
`{"error": {"node_id": "...", "message": "..."}}` from the validate route.
