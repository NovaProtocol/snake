# Model format

A network is a pair of files in `NETWORKS_DIR`:

```
<id>.onnx
<id>.json
```

`<id>` must match `[a-z0-9][a-z0-9._-]*` and may not contain `..`. Files without
a sidecar, or with an unsupported contract, are skipped.

## ONNX graph

| | Name | Shape | Type |
|---|---|---|---|
| Input | `features` | `[batch, 24]` | `float32` |
| Output | `score` | `[batch, 1]` | `float32` |

The batch axis is dynamic. The arena runs one forward pass per legal direction
and takes the highest score.

## Sidecar

```json
{
  "format": "snake-network/1",
  "id": "snake-mlp",
  "name": "Snake MLP",
  "created_at": "2026-11-22T00:00:00+00:00",
  "board": { "width": 10, "height": 10 },
  "feature_spec": "snake-rel-v1",
  "input_dim": 24,
  "output_dim": 1,
  "output_mode": "score",
  "max_score": 100,
  "architecture": {
    "summary": "MLP 24 -> 64 -> 64 -> 1",
    "layers": [24, 64, 64, 1],
    "activation": "relu",
    "parameters": 5921
  },
  "training": {
    "algorithm": "imitation",
    "loss": "bce_with_logits",
    "seed": 42
  },
  "stats": {
    "runs": 50,
    "successes": 48,
    "success_rate": 0.96,
    "working": true,
    "working_threshold": 0.9,
    "avg_length": 92.5,
    "avg_steps": 640.2,
    "avg_time_to_max_score_s": 1.25,
    "avg_step_ms": 2.1,
    "max_score": 100,
    "eval_seed": 12345
  },
  "notes": "",
  "source": "optional source text shown on the info page"
}
```

- **Boards** are 5×5 up to 200×200. The game works for any rectangular size.
- **Score** is snake length; **max score** is width × height.
- **Working** means `successes / runs >= 0.9`, where a success fills the board
  before the step cap.
- **Stats** are written by the exporting process; the API reads them verbatim.
- `stats.working` is what the Working only filter uses.

## Feature order

The 24 floats, in order:

1. Candidate direction one-hot (up, right, down, left)
2. Current direction one-hot
3. Wall distance along the candidate direction
4. Blocked straight after the move
5. Blocked left after the move
6. Blocked right after the move
7. Reachable free cells after the move, divided by board area
8. BFS distance from the new head to food, divided by board area
9. Manhattan distance from the new head to food
10. Food delta x, divided by width
11. Food delta y, divided by height
12. Snake length divided by board area
13. Free cells divided by board area
14. Head x divided by `width - 1`
15. Head y divided by `height - 1`
16. Manhattan distance from the new head to the tail
17. Candidate cell equals the previous tail
18. `1 / sqrt(board area)`
