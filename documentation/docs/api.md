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

## Benchmarks

A benchmark answers "how long would this take" before anyone spends twenty batches finding out.
It runs in the trainer container because that is where torch is, and the web process
deliberately does not ship it — a boundary test enforces that.

```json
{ "status": "done", "error": null, "result": {
  "ok": true,
  "forward_ms": 132.4, "backward_ms": 510.1, "observe_ms": 67.0, "reward_ms": 267.3,
  "total_ms": 976.8, "tps_per_instance": 1.02, "estimated_seconds_per_batch": 371,
  "params": 40292, "batch": 1024, "ticks": 3, "notes": ["..."]
}}
```

Every millisecond figure is per tick across the whole batch. `estimated_seconds_per_batch`
assumes ~380 ticks per life; measured against a real 511 s batch it came out at 371 s, so treat
it as a warning rather than a schedule.

A benchmark never takes a queue slot and never touches stored weights — it builds a throwaway
trainer and measures that. Hard limits (10 s forward, 20 s backward, 90 s total) mean a
pathological graph returns `failed` with a reason instead of occupying the worker.

**Training refuses to start without one.** `POST /api/training/models/{id}/queue` returns 409
until a `done` benchmark exists whose `graph_hash` matches the graph as it is stored now. Editing
the wiring invalidates the measurement, and a `failed` benchmark never satisfies the gate — an
aborted measurement that unlocked training would defeat the limit it exists to enforce.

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
