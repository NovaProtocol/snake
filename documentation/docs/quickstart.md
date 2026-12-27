# Quickstart

## Requirements

- Python 3.14
- Node 22
- MySQL 8.4 for the full stack, or SQLite for a local run
- The native build dependencies PyTorch needs if you train locally

## Install

Build the client first. Vite writes its output to `static/app`, which is ignored by git.

```bash
cd frontend
npm ci --include=dev
npm run build
cd ..
```

Install the Python dependencies in a virtual environment.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Run locally with SQLite

`SECRET_KEY`, `MYSQL_PASS`, `ADMIN_USER` and `ADMIN_PASS` are required by the web process even when SQLite is used for the database.

```bash
export DEPLOYMENT_TYPE=debug
export SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
export MYSQL_PASS=dev-password
export ADMIN_USER=admin
export ADMIN_PASS=change-me
export DATABASE_URL=sqlite+aiosqlite:///./dev.db
python run.py
```

Open `http://127.0.0.1:7091/`. The server serves the front page at `/` and the React app at `/app`.

Start the trainer worker in a second shell with the same environment. The worker measures graph benchmarks, compiles models and runs queued training jobs.

```bash
python -m trainer.worker
```

The seeded admin account is reconciled from `ADMIN_USER` and `ADMIN_PASS` on every boot. The seeded `Starter Snake` model starts as `pending` until the worker compiles it.

## Run with containers

The compose stack reads its environment from the shell. There is no `.env` file.

```bash
export DEPLOYMENT_TYPE=production
export SECRET_KEY=...
export MYSQL_PASS=...
export ADMIN_USER=admin
export ADMIN_PASS=...
docker compose up --build
```

See [Configuration](configuration.md) for the full environment table and service layout.

## Tests

```bash
pytest
cd frontend && npm test
```

`pytest` runs the backend suite. It includes slow training tests marked `slow`; use `pytest -m "not slow"` to skip them. `npm test` runs the TypeScript tests for the shared engine, graph cost and reward programs.

## Documentation build

```bash
pip install -r documentation/requirements.txt
mkdocs build --strict -f documentation/mkdocs.yml
```

The built site is written to `documentation/site` and is ignored by git.
