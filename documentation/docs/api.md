# API

All API responses are JSON except ONNX artifact responses. Errors use `{"error": "message"}` with a matching status code. Session auth uses an `HttpOnly` cookie named `snake_token` with `SameSite=Lax`.

Routes marked **Public** work without an account. Routes marked **Account** return 401 when signed out. Routes marked **Admin** require the admin role and return 403 for other accounts.

## Auth

| Method | Path | Body | Access | Notes |
|---|---|---|---|---|
| POST | `/api/auth/register` | `{username, password}` | Public | 201, creates a user and sets the cookie |
| POST | `/api/auth/login` | `{username, password}` | Public | Sets the cookie |
| POST | `/api/auth/logout` | none | Public | Clears the cookie |
| GET | `/api/auth/me` | none | Account | Returns the current user |

## Public discovery

| Method | Path | Access | Notes |
|---|---|---|---|
| GET | `/api/public/spec` | Public | Board size, tensor spec, extras catalogue, decay interval and match step cap |
| GET | `/api/public/models` | Public | Public models with a ready live version |
| GET | `/api/public/leaderboard` | Public | Public live benchmarks; query `board` and `sort` |
| GET | `/api/public/models/{id}/model.onnx` | Public | Live ONNX artifact from the live version path |
| GET | `/api/public/models/{id}/weights` | Public | Graph and named tensors for client inference |
| GET | `/api/public/models/{id}/state` | Public | Published state metadata, no weights |
| GET | `/api/public/models/{id}/onnx` | Public | Published ONNX bytes from the state row |
| GET | `/api/public/landing` | Public | Best public live model for the front page |
| GET | `/health` | Public | `{"status": "ok"}` |

## Models

All routes in this section require an account. Ownership rules apply: only the owner or an admin may change a model, and private models are visible only to their owner and admins.

| Method | Path | Body or query | Notes |
|---|---|---|---|
| GET | `/api/models` | none | Own models, or every model for an admin |
| POST | `/api/models` | `{name, preset}` | Creates a model, graph, reward config and training version |
| GET | `/api/models/{id}` | none | Model summary with `live` and `training` versions |
| PATCH | `/api/models/{id}` | `{name?, is_public?}` | Rename or change visibility |
| POST | `/api/models/{id}/copy` | `{name?, with_weights?}` | Copy a visible model into a new private model |
| DELETE | `/api/models/{id}` | none | Deletes the model, rows and artifacts |
| GET | `/api/models/{id}/graph` | none | Graph definition and board |
| PUT | `/api/models/{id}/graph` | `{definition}` | Requires a passed benchmark for the exact graph |
| POST | `/api/models/{id}/graph/validate` | `{definition}` | Shape check, returns errors and warnings |
| GET | `/api/models/{id}/tensor-spec` | none | Tensor spec for the model's graph and board |
| GET | `/api/models/{id}/rewards` | none | Legacy reward config |
| PUT | `/api/models/{id}/rewards` | reward fields | Update the legacy reward config |
| POST | `/api/models/{id}/benchmark` | `{definition}` | 202, queues a benchmark in the trainer |
| GET | `/api/models/{id}/benchmark/{bench_id}` | none | Benchmark status, result or error |
| POST | `/api/models/{id}/compile` | none | Queue a compile of the training state |
| POST | `/api/models/{id}/evaluate` | query `kind`, `opponent_model_id?` | Run the evaluation benchmark for a version |
| GET | `/api/models/{id}/versions` | none | Version summaries |
| POST | `/api/models/{id}/publish` | `{force?}` | Queue compile, benchmark and publish through the worker |
| POST | `/api/models/{id}/promote` | none | Benchmark and promote an already compiled training state |
| GET | `/api/models/{id}/log` | query `after`, `limit` | Owner or admin training log, oldest first |

## Model states

| Method | Path | Access | Notes |
|---|---|---|---|
| GET | `/api/models/{id}/private` | Owner or admin | Private state metadata including `fit` |
| GET | `/api/models/{id}/public` | Owner or admin | Public state metadata including `fit` |
| GET | `/api/models/{id}/private/weights` | Owner or admin | Private tensors and graph |
| GET | `/api/models/{id}/private/onnx` | Owner or admin | Private ONNX bytes |
| POST | `/api/models/{id}/publish-state` | Owner or admin | Copy the private state onto the public state |
| GET | `/api/public/models/{id}/state` | Public | Public state metadata |
| GET | `/api/public/models/{id}/onnx` | Public | Public ONNX bytes |

## Training

Training runs on the server queue through the trainer container. Every route requires an account. `PUT /api/training/campaign` also requires the admin role.

| Method | Path | Body or query | Notes |
|---|---|---|---|
| GET | `/api/training/jobs` | none | Recent jobs; admins see all |
| GET | `/api/training/jobs/{id}` | none | Job progress; owner or admin |
| POST | `/api/training/models/{id}/queue` | `TrainSubmit` | Queue a training run for a model you own |
| GET | `/api/training/queue` | none | Queue counts, the caller's job and its place |
| GET | `/api/training/models/{id}/history` | none | Cumulative metrics and episode series |
| POST | `/api/training/jobs/{id}/cancel` | none | Leave the queue or stop after the current batch |
| POST | `/api/training/jobs/{id}/force-stop` | none | Stop immediately, keeping batches already saved |
| GET | `/api/training/campaign` | none | Seed campaign configuration |
| PUT | `/api/training/campaign` | partial campaign fields | Admin only |

`TrainSubmit` fields include `program`, `batches`, `batch_size`, `mode`, `opponent`, `food_count`, `warmup`, `learning_rate`, `population` and `trainer` (`policy`, `ppo` or `dqn`). Empty programs are rejected. Only one queued or running job per user is allowed, and `MAX_CONCURRENT` is 1.

## Matches and tournaments

| Method | Path | Body | Access | Notes |
|---|---|---|---|---|
| GET | `/api/matches` | none | Public | Recent matches |
| GET | `/api/matches/{id}` | none | Public | Match detail, rounds and aggregate |
| POST | `/api/matches` | `{model_a_id, model_b_id, seed?, decay_every?}` | Public | Both models must have a ready live version; anonymous callers may only use public models |
| POST | `/api/matches/{id}/result` | `{rounds, aggregate}` | Public for anonymous matches; owner or admin for account matches | Stores the browser-played result |
| GET | `/api/matches/{id}/events` | none | Public | SSE tick stream |
| POST | `/api/tournaments` | `{name, model_ids, seed?}` | Admin | Creates one entry per pair |
| GET | `/api/tournaments` | none | Account | Recent tournaments |
| GET | `/api/tournaments/{id}` | none | Account | Entries and standings |
| POST | `/api/tournaments/{id}/entries/{entry_id}/result` | `{match_id?, result}` | Account | Store one pairing result and finish the tournament when complete |

An anonymous visitor can browse matches and play a public model match without signing in. A match created with a session is owned by that account and only its owner or an admin may submit its result.

## Weights and series

These routes require an account and model ownership.

| Method | Path | Body | Notes |
|---|---|---|---|
| POST | `/api/models/{id}/weights` | `{tensors, graph_hash?, episodes?, optimizer?}` | Store browser-trained weights and queue a compile |
| GET | `/api/models/{id}/training-weights` | none | Training weights as JSON |
| DELETE | `/api/models/{id}/weights` | none | Reset weights and clear stale state |
| GET | `/api/models/{id}/series` | none | `{solo, versus}` episode curves |
| POST | `/api/models/{id}/series` | `{mode, points, source?}` | Append points, keyed by episode |
| DELETE | `/api/models/{id}/series` | query `mode` | Clear one curve or both |

## Reward programs

Every route requires an account. Public programs are readable and copyable by other accounts; private programs are visible to their owner and admins. Only the owner or an admin may edit or delete a program.

| Method | Path | Body | Notes |
|---|---|---|---|
| GET | `/api/reward-programs` | none | Public programs plus the caller's own |
| GET | `/api/reward-programs/browse` | query `sort`, `search`, `mine_only` | Program library sorted and filtered with vote totals |
| GET | `/api/reward-programs/check-name` | query `name` | Check whether the caller already uses a name |
| GET | `/api/reward-programs/{id}` | none | Full program |
| POST | `/api/reward-programs` | `{program}` | Create a standalone program |
| PUT | `/api/reward-programs/{id}` | `{program}` | Edit a program in place |
| DELETE | `/api/reward-programs/{id}` | none | Delete a program |
| POST | `/api/reward-programs/{id}/vote` | `{vote}` | Vote -1, 0 or 1 |
| POST | `/api/reward-programs/{id}/favourite` | `{favourite}` | Set favourite state |

Program validation rejects unknown block kinds, duplicate block ids, missing or duplicate Reward blocks, and edges pointing at missing blocks.

## Admin

All routes require the admin role.

| Method | Path | Body | Notes |
|---|---|---|---|
| GET | `/api/admin/settings` | none | Board, decay and step caps |
| PATCH | `/api/admin/settings` | partial settings | Resizing the board marks affected versions `recompile_required` |
| GET | `/api/admin/users` | none | Users with model counts |
| PATCH | `/api/admin/users/{id}` | `{is_active?, role?}` | Cannot demote the calling admin |
| GET | `/api/admin/models` | none | Every model with version statuses |
| POST | `/api/admin/reset` | query `keep_seed` | Delete all models and artifacts, optionally seed one |
| GET | `/api/admin/status` | none | User, model, job and match counts |

## Static and app routes

| Path | Notes |
|---|---|
| `/` | Front page shell |
| `/app` and `/app/{path}` | React SPA shell |
| `/static/*` | Client bundle and vendored stylesheet |
