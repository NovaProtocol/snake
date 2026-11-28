# Model contract

A model is a graph plus two states plus reward settings.

## Graph

```json
{
  "version": 1,
  "board_w": 20,
  "board_h": 20,
  "nodes": [
    { "id": "self", "kind": "input", "input": "board.self" },
    { "id": "act", "kind": "relu", "config": {} },
    { "id": "conv", "kind": "conv2d", "config": { "filters": 16, "kernel": 3, "padding": 1 } }
  ],
  "edges": [{ "from": "self", "to": "act", "slot": 0 }]
}
```

`slot` orders multiple edges into the same target, so a Concatenate keeps a stable
input order.

## Tensors

| Name | Shape | Notes |
|---|---|---|
| `self` | `[1, H, W]` | head = `len`, next `len-1`, … tail = `1`, divided by length |
| `enemy` | `[1, H, W]` | same numbering; all zeros in solo |
| `food` | `[1, H, W]` | `1.0` at the food cell |
| `extras` | `[10]` | see below |

Extras, in order: `facing_up`, `facing_right`, `facing_down`, `facing_left`,
`self_length_ratio`, `enemy_length_ratio`, `food_dx`, `food_dy`, `tick_ratio`,
`score_ratio`.

Output is `scores[4]`: `[up, down, left, right]`.

## Validation

Two stages, on purpose:

1. **Static** (`shared/graph/shapes.py`) runs in the web process. It walks the DAG and
   propagates `(rank, dims)`. A `Dense` fed a 3-D tensor fails here with the node id and
   a message naming the fix.
2. **Dynamic** (`trainer/`) builds the real module and exports ONNX. Anything the static
   pass could not know is reported on the version row as an `error`.

Nothing rejects a *structure*. Only a rank or channel mismatch fails.

## Two states

| State | Column | Used by |
|---|---|---|
| `live_model` | `model_versions.kind = 'live'` | public play, opponents, ranked matches |
| `live_training_state` | `model_versions.kind = 'training'` | mutated by training |

Promotion copies the training artifact into the live slot and increments `version`;
`promoted_at` and the training metrics are carried across.

## Board size

Compiled artifacts are keyed by `(graph_hash, board_w, board_h)`. `Flatten → Dense`
depends on the board area, and a Conv2D chain depends on its dimensions, so a board
change marks every ready version `recompile_required` rather than serving a silently
wrong tensor.

### Playing on a smaller board

A model compiled for a larger board can play a smaller arena without recompiling. The
arena is placed at the top-left of the model's own frame and every uncovered cell is filled
with `1.5` on all three board planes, so the network reads the extra area as solid wall.

```
model compiled 20x20, arena 10x10
┌────────────────────┐
│ arena    │  wall   │
│ 10x10    │ (padded)│
└────────────────────┘
```

The snake is still driven by the real arena, so a padded wall costs a move without ending
the game — only the network's view changes.

The reverse is refused: a model compiled for 10x10 cannot see a 20x20 arena, and cropping
the world would be worse than an error. Asking for that pairing returns
`409` with the sizes named, and the browser runs the same check so both agree.

## Files

```
/data/models/<model_id>/live/v<n>/model.onnx
/data/models/<model_id>/live/v<n>/model.state.pt
/data/models/<model_id>/training/model.onnx
/data/models/<model_id>/training/model.state.pt
/data/models/<model_id>/training/snapshot.onnx    # periodic, for the training view
```

## Weights

`model.state.pt` is the authoritative trained state. Two rules follow from it:

- **Export ships the trained module.** The ONNX bytes are serialised from the module that
  finished training, not rebuilt from the graph definition.
- **Training continues.** A new run loads the existing state before its first episode, so
  episodes accumulate instead of restarting from a random initialisation. Only a model with
  no saved state begins fresh.

### Presets, and what they cost

`training` is the default: two convolution layers over the full grid, 40,292 parameters. `sprint`
is the dense-only alternative — the three planes are stacked and flattened to `3 x width x
height` (1,200 at 20x20) and fed straight to a Dense layer, 175,204 parameters.

Measured on the deployment hardware, in the real training loop, 256 arenas:

| | params | ticks/snake | one batch |
|---|---|---|---|
| `training` | 40,292 | 2.07 | ~511 s |
| `sprint` | 175,204 | 5.14 | ~206 s |

The gap is kernel efficiency, not arithmetic: dense matmul reaches ~24 GFLOP/s on this CPU where
3x3 convolutions at 32 channels reach ~2.4. It is not free — a convolution shares nine weights
across the whole board, and flattening throws that away, so every one of the 1,200 inputs needs
its own weights and the model has to learn from data that nearby cells matter more.

### Editing a graph after training

The saved state is keyed by node id, so an edit is judged by whether the tensors still fit:

| Edit | Effect on weights |
|---|---|
| Add, move, or remove an activation | Every tensor is kept |
| Add a layer on a branch | Existing tensors kept, the new layer starts initialised |
| Resize a layer (`units`, `filters`, `kernel`) | The overlapping block is copied, the new rows or columns stay initialised |

The outcome is recorded on the version as `metrics.weights`: `restored`, `resized`,
`missing`, and `unexpected` counts. A resize is a partial carry-over, never a silent reset.

## Training history

Because runs continue the same weights, the version also carries cumulative counters that
survive new runs and restarts:

| Key | Meaning |
|---|---|
| `total_episodes` | every episode this model has ever trained |
| `total_runs` | how many jobs have contributed |
| `total_seconds` | wall-clock training time, summed |
| `history` | per-episode rows, up to 500, each carrying `episode`, `lifetime_episode`, `length`, `food`, `reward`, `result` |

`episode` is the position within the job that produced the row; `lifetime_episode` is the
model's running count. History is appended across runs rather than replaced, so a run that
trains 3 episodes after a run of 2 leaves five rows numbered 1 to 5.

Starting a fresh model therefore reads `total_episodes: 0`, and every subsequent run adds to
it. Promoting copies the counters onto the live version with the rest of the metrics.

Changing the board or the graph still marks compiled versions `recompile_required`, because
the exported file is tied to those dimensions. What changed is that recompiling now restores
the weights instead of producing a new random network.
