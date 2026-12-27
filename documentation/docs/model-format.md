# Model format

A model owns a graph definition, two state rows, and two version slots.

## Graph

A graph is a JSON definition:

```json
{
  "version": 1,
  "board_w": 20,
  "board_h": 20,
  "nodes": [
    { "id": "self", "kind": "input", "input": "board.self" },
    { "id": "act", "kind": "relu", "config": {} },
    { "id": "head", "kind": "linear", "config": { "units": 4 } },
    { "id": "scores", "kind": "output", "config": {} }
  ],
  "edges": [
    { "from": "self", "to": "act", "slot": 0 },
    { "from": "act", "to": "head", "slot": 0 },
    { "from": "head", "to": "scores", "slot": 0 }
  ]
}
```

`slot` orders multiple edges into the same target. Input nodes use `kind: "input"` and name one of `board.self`, `board.enemy`, `board.food`, `board.walls`, `board.trail` or `extras`. The node catalogue in `shared/graph/schema.py` provides `linear` (Dense), `conv2d`, `relu`, `leaky_relu`, `gelu`, `tanh`, `sigmoid`, `concat`, `flatten`, `global_avg_pool`, `max_pool2d` and `output`. The output node accepts up to four inputs.

Validation has two stages:

1. Static shape checking runs in the web process and reports the node id and a message naming the fix.
2. Dynamic checking runs in the trainer when the graph compiles to ONNX. Errors are stored on the version row.

Structural oddities that still build are reported as warnings. Only rank or channel mismatches fail.

## Tensor contract

Every board plane is opt-in per graph: only the planes the graph wires become inputs. The output is `scores[4]` in `[up, down, left, right]` order.

| Input | Shape | Meaning |
|---|---|---|
| `board.self` | `[1, H, W]` | Own snake, head = `len`, tail = `1`, divided by length |
| `board.enemy` | `[1, H, W]` | Opponent, same numbering; zeros in solo |
| `board.food` | `[1, H, W]` | `1.0` at each food cell |
| `board.walls` | `[1, H, W]` | `1.0` on the border cells a move cannot enter |
| `board.trail` | `[1, H, W]` | Recently visited cells, fading with age over the history window |
| `extras` | `[N]` | Selected fields in catalogue order |

`extras` is selectable. A graph that names no fields receives the legacy ten fields in their original order. The catalogue lives in `shared/extras.py` and is served to the editor by `GET /api/public/spec`.

| Group | Fields |
|---|---|
| Danger | `fatal_up`, `fatal_down`, `fatal_left`, `fatal_right`, `free_neighbours` |
| Navigation | `tail_dx`, `tail_dy`, `enemy_dx`, `enemy_dy`, `food_dx`, `food_dy` |
| Status | `facing_up`, `facing_right`, `facing_down`, `facing_left`, `self_length_ratio`, `enemy_length_ratio`, `ticks_since_food`, `tick_ratio`, `score_ratio` |
| Loop | `revisit_up`, `revisit_down`, `revisit_left`, `revisit_right` |

The order of values is always catalogue order, not the order fields were selected. New models start with the legacy ten plus the four `fatal_*` fields. `revisit_*` reads the `board.trail` value at each of the four cells a move can enter.

The reverse direction is removed from the candidate directions before the argmax. Moves that end the episode stay in the candidate set, matching the rule used during training.

## States

`model_states` holds two rows per model, keyed by `kind`:

| State | Written by | Read by |
|---|---|---|
| `private` | Graph saves, trainer output, weight reset | Owner preview and the owner's model routes |
| `public` | `POST /api/models/{id}/publish-state` and a successful promotion | Public play, matches, leaderboard |

Each state stores its own graph definition, graph hash, board size, tensors, and compiled ONNX artifact. The ONNX artifact is base64 text in the database because the MySQL driver cannot bind a raw bytes parameter. Serving and playback use the ONNX bytes; weights are kept for state inspection and resets.

A promotion benchmarks the training state, copies the training artifact to the live version, and copies the private state onto the public state. A publish that scores below the model's best is rejected unless the request sets `force` or the caller has already requested a forced publish.

## Versions

`model_versions` holds the `training` and `live` slots. Each row carries a version number, graph hash, board size, status, metrics and optional artifact paths. Board sizes and graphs are fixed per compiled artifact, so a graph edit or board resize marks affected versions `recompile_required`.

## Graph limits

Saving a graph requires a passed benchmark for the exact wiring hash. The cost check in `shared/graph/cost.py` bounds training memory at 1000 MB and arithmetic at 40,000,000 MACs per sample at batch 1024, with at most 400 nodes. There is no separate parameter cap; the limits describe execution cost.

## Presets

The model creation API accepts four presets: `two_branch` (default), `simple_hidden`, `training` and `sprint`. Presets are stamped with the server's current board size when a model is created.
