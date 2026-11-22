# API

## `GET /api/networks`

Rescans `NETWORKS_DIR` on every request — never cached.

```json
{
  "networks": [
    {
      "id": "snake-mlp",
      "name": "Snake MLP",
      "board": { "width": 10, "height": 10 },
      "feature_spec": "snake-rel-v1",
      "input_dim": 24,
      "output_dim": 1,
      "output_mode": "score",
      "max_score": 100,
      "model_url": "/api/networks/snake-mlp/model",
      "architecture": { "summary": "MLP 24 -> 64 -> 1", "parameters": 1741 },
      "training": { "algorithm": "imitation" },
      "stats": { "runs": 50, "success_rate": 0.96, "working": true }
    }
  ],
  "count": 1
}
```

`Cache-Control: no-store`.

## `GET /api/networks/<id>`

The same object for one network, including `notes` and `source`.

## `GET /api/networks/<id>/model`

The raw ONNX bytes as `application/octet-stream`, with a strong `ETag`.
`If-None-Match` returns `304`. The response is `Cache-Control: no-cache`, so a
retrained model is picked up on the next load.

## `GET /health`

```json
{ "status": "ok" }
```

## Errors

Unknown or invalid ids return `404` with `{"error": "..."}`. Page routes return
the styled 404 page instead.
