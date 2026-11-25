# Competitive AI Snake

Build a neural network on a canvas, train it on the server under your own reward
settings, promote the trained state, and race or fight it.

## Pages

The client is a single React app at **/app**. Every route below is client-side.

| Route | What it is |
|---|---|
| `/app` | Overview and the rules of the arena |
| `/app/models` | Your models, create from a preset |
| `/app/models/{id}` | Live vs training state, update the public model |
| `/app/models/{id}/graph` | The no-code graph builder |
| `/app/models/{id}/train` | Train in the browser, pick a reward program, save and publish |
| `/app/play` | Solo and versus, inferred in your browser |
| `/app/matches` | Server-run two-round matches and a live tick stream |
| `/app/admin` | Board size, accounts, tournaments, status |

## Pieces

| Container | Role |
|---|---|
| `snake_caddy` | Entry point on `:7090`; path fan-out, no `forward_auth` |
| `snake_main` | FastAPI: auth, models, graphs, matches, admin, the SPA shell and the front page |
| `snake_trainer` | Torch worker: compiles uploaded weights, exports ONNX, scores the result |
| `snake_db` | MySQL 8.4, internal only |
| `snake_documentation` | MkDocs at `/documentation/` |

GateKeeper routes the hostname here and records the request. Accounts are the app's own;
the gate is not used for authorization.
