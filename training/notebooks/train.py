import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
# Snake network trainer

Build a scoring network, train it against a path-finding teacher, evaluate
it over 50 seeded games, and export the ONNX file this site serves.

The exported pair lands in the shared networks directory, so the public
API sees it on its next request. No restart is needed.
"""
    )
    return


@app.cell
def _(mo):
    board_width = mo.ui.number(start=5, stop=50, value=10, label="Board width")
    board_height = mo.ui.number(start=5, stop=50, value=10, label="Board height")
    hidden = mo.ui.number(start=8, stop=512, value=64, label="Hidden width")
    games = mo.ui.number(start=10, stop=5000, value=200, label="Teacher games")
    epochs = mo.ui.number(start=1, stop=200, value=20, label="Epochs")
    seed = mo.ui.number(start=0, stop=4294967295, value=42, label="Training seed")
    eval_runs = mo.ui.number(start=10, stop=500, value=50, label="Evaluation runs")
    eval_seed = mo.ui.number(start=0, stop=4294967295, value=12345, label="Evaluation seed")
    name = mo.ui.text(value="snake-mlp", label="Network name")
    notes = mo.ui.text(value="", label="Notes", full_width=True)

    mo.vstack(
        [
            mo.hstack([board_width, board_height, hidden], justify="start"),
            mo.hstack([games, epochs, seed], justify="start"),
            mo.hstack([eval_runs, eval_seed], justify="start"),
            name,
            notes,
        ]
    )
    return (
        board_height,
        board_width,
        eval_runs,
        eval_seed,
        epochs,
        games,
        hidden,
        name,
        notes,
        seed,
    )


@app.cell
def _(mo):
    import train_lib

    train_button = mo.ui.run_button(label="Train the network")
    train_button
    return train_button, train_lib


@app.cell
def _(
    board_height,
    board_width,
    epochs,
    games,
    hidden,
    mo,
    seed,
    train_button,
    train_lib,
):
    mo.stop(not train_button.value, mo.md("Press **Train the network** to start."))

    features, labels = train_lib.collect_examples(
        games.value, board_width.value, board_height.value, seed.value
    )
    model, history = train_lib.train_model(
        features,
        labels,
        hidden=hidden.value,
        epochs=epochs.value,
        seed=seed.value,
    )
    training_config = {
        "algorithm": "imitation",
        "teacher": "breadth-first food path with flood-fill safety",
        "loss": "bce_with_logits",
        "hidden": hidden.value,
        "games": games.value,
        "epochs": epochs.value,
        "seed": seed.value,
        "val_accuracy": round(history["val_accuracy"], 4),
        "final_loss": round(history["train_loss"][-1], 6) if history["train_loss"] else None,
    }
    mo.vstack(
        [
            mo.md(
                f"Trained on **{len(features):,}** direction examples. "
                f"Validation accuracy **{training_config['val_accuracy']:.2%}**."
            ),
            mo.md(f"Final loss: `{training_config['final_loss']}`"),
        ]
    )
    return model, training_config


@app.cell
def _(
    board_height,
    board_width,
    eval_runs,
    eval_seed,
    mo,
    name,
    notes,
    train_button,
    train_lib,
    model,
    training_config,
):
    export_button = mo.ui.run_button(
        label=f"Evaluate {eval_runs.value} runs and export ONNX"
    )
    export_button
    return (export_button,)


@app.cell
def _(
    board_height,
    board_width,
    eval_runs,
    eval_seed,
    export_button,
    mo,
    name,
    notes,
    train_lib,
    model,
    training_config,
):
    mo.stop(not export_button.value, mo.md("Train first, then export."))

    import os
    from pathlib import Path

    out_dir = Path(os.environ.get("NETWORKS_DIR", "/data/networks"))
    stats = train_lib.evaluate(
        model,
        eval_runs.value,
        board_width.value,
        board_height.value,
        eval_seed.value,
    )
    onnx_path, json_path, metadata = train_lib.export_model(
        model,
        out_dir,
        name=name.value,
        width=board_width.value,
        height=board_height.value,
        stats=stats,
        training=training_config,
        notes=notes.value,
    )
    mo.vstack(
        [
            mo.md(
                f"Exported `{onnx_path.name}` and `{json_path.name}` to `{out_dir}`."
            ),
            mo.md(
                f"Success rate **{stats['success_rate']:.0%}** "
                f"({stats['successes']}/{stats['runs']}), "
                f"average length **{stats['avg_length']}**, "
                f"working **{stats['working']}**."
            ),
            mo.json(metadata, label="Metadata"),
        ]
    )
    return (metadata,)


@app.cell
def _(mo):
    mo.md(
        """
### Notes

The model consumes the 24-float `snake-rel-v1` feature vector for one
candidate direction at a time and returns a single score. The arena runs
every legal direction through the same model and takes the highest.

Editing these cells is expected: change the network, the teacher, the
loss, or the training loop. Keep the input/output contract and the export
step intact so the public pages can run the result.
"""
    )
    return


if __name__ == "__main__":
    app.run()
