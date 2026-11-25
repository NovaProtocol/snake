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
| GET/PUT | `/api/models/{id}/graph` | graph definition |
| POST | `/api/models/{id}/graph/validate` | `{ok, error, shapes}` — never refuses a structure |
| GET | `/api/models/{id}/tensor-spec` | shapes and orders for the current board |
| GET/PUT | `/api/models/{id}/rewards` | legacy reward config; the loss now comes from a reward program |
| POST | `/api/models/{id}/publish` | compile, benchmark and promote in one call; waits for the worker and returns the report |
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
