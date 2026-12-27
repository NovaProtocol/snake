# Configuration

Configuration comes from environment variables. The web app and the trainer worker share `shared/config.py`. Compose interpolates values from the shell with `${VAR:?}`; the repositories do not use a `.env` file.

## Environment variables

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `DEPLOYMENT_TYPE` | `debug` | Web, trainer | `debug` enables debug mode and SQLite/development use; `production` is the deployment setting |
| `SECRET_KEY` | none | Web | Session token signing key, at least 32 characters. Required for the web process |
| `MYSQL_USER` | `snake` | Web, trainer | MySQL user |
| `MYSQL_PASS` | none | Web, trainer | MySQL password. Required for both processes |
| `MYSQL_HOST` | `mysql-db` | Web, trainer | MySQL host |
| `MYSQL_PORT` | `3306` | Web, trainer | MySQL port |
| `MYSQL_DATABASE` | `snake` | Web, trainer | MySQL database name |
| `DATABASE_URL` | none | Web, trainer | Full SQLAlchemy URL. Overrides the `MYSQL_*` fields; tests use `sqlite+aiosqlite` |
| `COOKIE_SECURE` | `false` in Settings, `true` in compose | Web | Adds `Secure` to the session cookie. Set `false` for plain HTTP |
| `SESSION_DAYS` | `30` | Web | Session cookie and token lifetime in days |
| `ADMIN_USER` | none | Web | Seeded admin username. Required for the web process |
| `ADMIN_PASS` | none | Web | Seeded admin password, reconciled on every boot. Required for the web process |
| `DATA_DIR` | `<project>/data` | Web, trainer | Model artifact directory; `/data` in compose |
| `MIN_BOARD` | `5` | Settings | Declared in `Settings`; admin board validation uses the default 5 |
| `MAX_BOARD` | `30` | Settings | Declared in `Settings`; admin board validation uses the default 30 |
| `DEFAULT_BOARD` | `20` | Settings | Declared in `Settings`; not read by current code |
| `INTERNAL_URL` | none | Trainer | Set by compose to `http://snake_main:7091`; not read by the current worker code |

The worker does not receive `SECRET_KEY`, `ADMIN_USER` or `ADMIN_PASS` in compose. The web process calls `require_web_secrets()` before startup and fails closed when those values are missing.

## Compose services

| Service | Container | Port | Notes |
|---|---|---|---|
| `app` | `snake_main` | `7091` internal | FastAPI app, serves the API, `/static` and the SPA shell |
| `trainer` | `snake_trainer` | none | Worker started with `python -m trainer.worker` |
| `mysql-db` | `snake_db` | internal | MySQL 8.4; binary logging is disabled with `--skip-log-bin` |
| `caddy` | `snake_caddy` | `127.0.0.1:7090` host loopback | Proxies `/health`, `/api/*`, `/static/*`, `/app*` and `/` to `snake_main:7091` |

Volumes are `mysql_data` for MySQL and `models_data` for `/data/models`. The app and trainer mount the models volume together. Caddy is also attached to the external `gatekeeper` network.

## Documentation hosting

The app deployment no longer serves documentation. `compose.yaml`, the app `Dockerfile` and the Caddyfile contain no documentation service, build stage or `/documentation` route. The MkDocs sources stay in `documentation/`.

`.github/workflows/docs.yml` builds the MkDocs site and deploys it to GitHub Pages. Both jobs carry `if: github.event.repository.private == false`, so the workflow does not run on the private repository. It has no secret or personal access token.

## Database

The default schema is created and upgraded with `Base.metadata.create_all` plus the small additive migration routines in `apps/bootstrap.py`. There is no separate migration framework. Local tests use SQLite with `sqlite+aiosqlite`; production runs against MySQL.
