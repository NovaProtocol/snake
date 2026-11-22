# Snake Arena

Neural networks play snake in the browser. Every move is decided client-side
with ONNX Runtime Web (WASM); the server only serves pages, metadata, and model
bytes.

**Stack:** Python 3.14 + FastAPI + Granian · Caddy · ONNX Runtime Web · MkDocs
**Design language:** brutalism/dark

## Pages

| Path | What it is |
|---|---|
| `/` | Landing page |
| `/inference` | Seeded boards, one per network; run one or run all |
| `/comparison` | Average length, success rate, steps, time to max |
| `/info/<id>` | Metadata and a single runnable board |
| `/documentation/` | This documentation site |

## How it works

`caddy` (`:7090`) is the entry point and fans out by path to `snake_main`
(`:7091`) and `snake_documentation` (`:8005`). Gating is a GateKeeper routing
decision; the local Caddyfile carries zero `forward_auth`.

`GET /api/networks` rescans the networks directory on every call, so a new pair
of files appears immediately. The browser loads each `.onnx` model, builds the
24-float feature vector for every legal direction, and takes the highest score.

## Model contract

A network is a pair of files in `NETWORKS_DIR`:

```
<id>.onnx
<id>.json
```

The sidecar declares the board, feature spec, architecture, model metadata,
and the 50-run evaluation:

```json
{
  "format": "snake-network/1",
  "board": { "width": 10, "height": 10 },
  "feature_spec": "snake-rel-v1",
  "input_dim": 24,
  "output_dim": 1,
  "output_mode": "score",
  "stats": { "runs": 50, "success_rate": 0.96, "working": true }
}
```

The ONNX graph takes `float32[batch, 24]` named `features` and returns
`float32[batch, 1]` named `score`. Board size, architecture, and loss are read
from the sidecar — nothing about the model is hardcoded in the frontend.

The feature order is fixed in `static/js/snake/features.js` and mirrored in
`training/snake_env.py`:

```
0-3   candidate direction one-hot (up, right, down, left)
4-7   current direction one-hot
8     wall distance along the candidate direction
9-11  blocked straight / left / right after the move
12    reachable free cells after the move
13    BFS distance to food
14    Manhattan distance to food
15-16 food delta x, y
17    snake length / board area
18    free cells / board area
19-20 head x, y
21    Manhattan distance to the tail
22    candidate cell is the previous tail
23    1 / sqrt(board area)
```

Only non-reverse, non-immediately-fatal directions are scored. A seed fixes the
food candidate sequence for every board, so same-sized networks play the same
food positions.

Working means the network fills the board on at least 90% of its 50 evaluation
runs. Score is snake length; the maximum is width × height.

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/networks` | `{networks: [...], count}` |
| GET | `/api/networks/<id>` | one sidecar |
| GET | `/api/networks/<id>/model` | the ONNX bytes (ETag) |
| GET | `/health` | `{"status": "ok"}` |

## Ports

| Service | Port |
|---|---|
| Caddy | `7090` (host loopback) |
| App | `7091` (internal) |
| Documentation | `8005` (internal) |

## Quick start

```bash
cd snake
export DEPLOYMENT_TYPE=debug

npm install
npm run build

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python run.py
```

There is no `.env` file. Values come from the shell or compose interpolation
(`${VAR:?}` in `compose.yaml`); `.env.example` documents them.

## Tests

```bash
pytest
npm test
```

The Python and Node suites pin the same RNG, food-spawn, and feature-vector
snapshots, so the browser and the trainer cannot drift.
