# Snake

Snake is an arena where you build a neural network on a canvas, train it through a server queue, publish its trained state, and race it against other public models.

## Pages

The React app is served at `/app`. The front page at `/` plays the best public model.

| Path | What it does | Access |
|---|---|---|
| `/` | Front page, playing the best public model | Public |
| `/app` | Home and arena rules | Public |
| `/app/play` | Solo and versus play in the browser | Public |
| `/app/matches` | Match history, start a match, watch it run | Public |
| `/app/leaderboard` | Public benchmarks grouped by board size | Public |
| `/app/login` | Log in or register | Public |
| `/app/models` | Your models, create, rename, publish, delete | Account |
| `/app/models/{id}` | Model detail, preview and publish | Account |
| `/app/models/{id}/graph` | Graph builder | Account |
| `/app/models/{id}/train` | Training queue and inference preview | Account |
| `/app/reward-programs` | Reward program library | Account |
| `/app/reward-program/{id}` | Reward program editor | Account |
| `/app/admin` | Board settings, users, status, tournaments | Admin |

## Authentication

Visitors without an account can browse the front page, play public models in the arena, list and start matches, submit match results, and read the leaderboard. The match API allows anonymous access and only accepts public models for anonymous matches.

Creating a model, editing graphs, training, reward programs, private model state, and tournaments require a session cookie from `/api/auth/login` or `/api/auth/register`. The admin routes also require the `admin` role.

## Services

| Container | Role |
|---|---|
| `snake_caddy` | Entry point on `127.0.0.1:7090`; proxies `/api/*`, `/static/*`, `/app*` and `/` to the app |
| `snake_main` | FastAPI app on internal port `7091`: auth, models, graph validation, training queue, matches, admin, SPA shell |
| `snake_trainer` | Python worker: measures graph benchmarks, compiles models, runs queued training jobs |
| `snake_db` | MySQL 8.4, internal only |

Documentation is not served by the deployment. The MkDocs sources live in `documentation/`, and `.github/workflows/docs.yml` builds and deploys them to GitHub Pages when the repository is public.

## Runtime

The browser runs compiled ONNX artifacts with ONNX Runtime Web. The server runs the same artifacts for promotion benchmarks and validation. The engine rules live in `shared/engine` for the server and `frontend/src/game` for the browser, and the two are pinned by shared golden vectors.
