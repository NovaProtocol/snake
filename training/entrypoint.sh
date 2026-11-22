#!/bin/sh
set -eu

: "${TRAINING_PASSWORD:?TRAINING_PASSWORD is required}"

NOTEBOOKS_DIR="${NOTEBOOKS_DIR:-/data/notebooks}"
NETWORKS_DIR="${NETWORKS_DIR:-/data/networks}"
MARIMO_PORT="${MARIMO_PORT:-7092}"

mkdir -p "$NOTEBOOKS_DIR" "$NETWORKS_DIR"

if [ ! -f "$NOTEBOOKS_DIR/train.py" ]; then
    cp /app/notebooks/train.py "$NOTEBOOKS_DIR/train.py"
fi

cd "$NOTEBOOKS_DIR"
exec marimo -q edit "$NOTEBOOKS_DIR/train.py" \
    --host 0.0.0.0 \
    --port "$MARIMO_PORT" \
    --base-url /training \
    --token-password "$TRAINING_PASSWORD" \
    --headless \
    --no-sandbox
