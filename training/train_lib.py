from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from snake_env import (
    FEATURE_DIM,
    FEATURE_SPEC,
    SnakeGame,
    extract_features,
    teacher_direction,
)

FORMAT = "snake-network/1"
WORKING_THRESHOLD = 0.9


class ScoringMLP(nn.Module):
    """One score per candidate direction; highest score wins."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def collect_examples(
    games: int,
    width: int,
    height: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for episode in range(games):
        game = SnakeGame(width, height, seed + episode)
        while not game.done:
            options = game.legal_directions()
            if not options:
                game.dead = True
                game.done = True
                break
            best = teacher_direction(game)
            for direction in options:
                features.append(extract_features(game, direction))
                labels.append(1.0 if direction == best else 0.0)
            game.step(best)
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.float32),
    )


def train_model(
    features: np.ndarray,
    labels: np.ndarray,
    hidden: int = 64,
    epochs: int = 20,
    seed: int = 42,
    batch_size: int = 512,
) -> tuple[ScoringMLP, dict[str, Any]]:
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(features))
    split = max(1, int(len(features) * 0.9))
    train_index = torch.from_numpy(order[:split].copy())
    val_index = torch.from_numpy(order[split:].copy()) if split < len(order) else train_index

    model = ScoringMLP(hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    inputs = torch.from_numpy(features)
    targets = torch.from_numpy(labels).view(-1, 1)

    history: dict[str, Any] = {"train_loss": [], "val_accuracy": 0.0}
    for _ in range(epochs):
        model.train()
        shuffled = train_index[torch.randperm(len(train_index))]
        total = 0.0
        seen = 0
        for start in range(0, len(shuffled), batch_size):
            batch_index = shuffled[start : start + batch_size]
            batch_features = inputs[batch_index]
            batch_labels = targets[batch_index]
            optimizer.zero_grad()
            loss = loss_fn(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch_index)
            seen += len(batch_index)
        history["train_loss"].append(total / max(1, seen))

    model.eval()
    with torch.no_grad():
        predictions = (torch.sigmoid(model(inputs[val_index])) >= 0.5).float()
        history["val_accuracy"] = float((predictions == targets[val_index]).float().mean().item())
    return model, history


def choose_direction(model: ScoringMLP, game: SnakeGame) -> tuple[int, int] | None:
    options = game.legal_directions()
    if not options:
        return None
    rows = [extract_features(game, direction) for direction in options]
    with torch.no_grad():
        scores = model(torch.tensor(rows, dtype=torch.float32)).view(-1).tolist()
    return options[int(np.argmax(scores))]


def evaluate(
    model: ScoringMLP,
    runs: int,
    width: int,
    height: int,
    seed: int = 12345,
) -> dict[str, Any]:
    model.eval()
    lengths: list[int] = []
    steps: list[int] = []
    durations: list[float] = []
    won_flags: list[bool] = []

    for run in range(runs):
        game = SnakeGame(width, height, seed + run)
        started = time.perf_counter()
        while not game.done:
            direction = choose_direction(model, game)
            if direction is None:
                game.dead = True
                game.done = True
                break
            game.step(direction)
        durations.append(time.perf_counter() - started)
        lengths.append(len(game.snake))
        steps.append(game.steps)
        won_flags.append(game.won)

    successes = sum(1 for flag in won_flags if flag)
    won_durations = [duration for duration, flag in zip(durations, won_flags) if flag]
    success_rate = successes / runs if runs else 0.0
    total_steps = sum(steps)
    return {
        "runs": runs,
        "successes": successes,
        "success_rate": round(success_rate, 4),
        "working": success_rate >= WORKING_THRESHOLD,
        "working_threshold": WORKING_THRESHOLD,
        "avg_length": round(sum(lengths) / runs, 2) if runs else 0.0,
        "avg_steps": round(sum(steps) / runs, 2) if runs else 0.0,
        "avg_time_to_max_score_s": (
            round(sum(won_durations) / len(won_durations), 4) if won_durations else None
        ),
        "avg_step_ms": round((sum(durations) / total_steps) * 1000, 4) if total_steps else 0.0,
        "max_score": width * height,
        "eval_seed": seed,
    }


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug:
        slug = "network"
    if not slug[0].isalnum():
        slug = f"network-{slug}"
    return slug[:96]


def export_model(
    model: ScoringMLP,
    out_dir: Path,
    *,
    name: str,
    width: int,
    height: int,
    stats: dict[str, Any],
    training: dict[str, Any],
    notes: str = "",
) -> tuple[Path, Path, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify(name)
    onnx_path = out_dir / f"{slug}.onnx"
    json_path = out_dir / f"{slug}.json"
    temporary = out_dir / f".{slug}.onnx.tmp"

    model.eval()
    dummy = torch.zeros(1, FEATURE_DIM, dtype=torch.float32)
    try:
        torch.onnx.export(
            model,
            dummy,
            temporary,
            input_names=["features"],
            output_names=["score"],
            dynamic_axes={"features": {0: "batch"}, "score": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            dummy,
            temporary,
            input_names=["features"],
            output_names=["score"],
            dynamic_axes={"features": {0: "batch"}, "score": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
        )

    import onnx

    onnx.checker.check_model(str(temporary))
    os.replace(temporary, onnx_path)

    metadata = {
        "format": FORMAT,
        "id": slug,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "board": {"width": width, "height": height},
        "feature_spec": FEATURE_SPEC,
        "input_dim": FEATURE_DIM,
        "output_dim": 1,
        "output_mode": "score",
        "max_score": width * height,
        "architecture": {
            "summary": f"MLP {FEATURE_DIM} -> {training.get('hidden', '?')} -> 1",
            "layers": [FEATURE_DIM, training.get("hidden", 0), 1],
            "activation": "relu",
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        },
        "training": training,
        "stats": stats,
        "notes": notes,
        "source": inspect_module_source(),
    }

    temporary_json = out_dir / f".{slug}.json.tmp"
    temporary_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_json, json_path)
    return onnx_path, json_path, metadata


def inspect_module_source() -> str:
    return (
        "class ScoringMLP(nn.Module):\n"
        "    def __init__(self, hidden=64):\n"
        "        super().__init__()\n"
        "        self.layers = nn.Sequential(\n"
        "            nn.Linear(24, hidden), nn.ReLU(),\n"
        "            nn.Linear(hidden, hidden), nn.ReLU(),\n"
        "            nn.Linear(hidden, 1),\n"
        "        )\n"
        "    def forward(self, features):\n"
        "        return self.layers(features)\n"
    )


def train_and_export(
    *,
    name: str,
    width: int,
    height: int,
    hidden: int = 64,
    games: int = 200,
    epochs: int = 20,
    seed: int = 42,
    eval_seed: int = 12345,
    eval_runs: int = 50,
    out_dir: Path | None = None,
    notes: str = "",
) -> dict[str, Any]:
    features, labels = collect_examples(games, width, height, seed)
    model, history = train_model(features, labels, hidden=hidden, epochs=epochs, seed=seed)
    stats = evaluate(model, eval_runs, width, height, eval_seed)
    training = {
        "algorithm": "imitation",
        "teacher": "breadth-first food path with flood-fill safety",
        "loss": "bce_with_logits",
        "hidden": hidden,
        "games": games,
        "epochs": epochs,
        "seed": seed,
        "val_accuracy": round(history["val_accuracy"], 4),
        "final_loss": round(history["train_loss"][-1], 6) if history["train_loss"] else None,
        "notes": notes,
    }
    target = out_dir or Path(os.environ.get("NETWORKS_DIR", "/data/networks"))
    _, _, metadata = export_model(
        model,
        target,
        name=name,
        width=width,
        height=height,
        stats=stats,
        training=training,
        notes=notes,
    )
    return metadata
