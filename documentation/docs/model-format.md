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

## Files

```
/data/models/<model_id>/live/v<n>/model.onnx
/data/models/<model_id>/training/model.onnx
/data/models/<model_id>/training/snapshot.onnx    # periodic, for the training view
```
