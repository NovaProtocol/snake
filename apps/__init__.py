from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from apps.bootstrap import seed
from apps.config import PROJECT_ROOT, get_config
from apps.routes import (
    admin,
    auth,
    matches,
    models,
    public,
    reward_programs,
    series,
    states,
    training,
    weights,
)

_STATIC_DIR = PROJECT_ROOT / "static"

API_PREFIXES = ("/api/", "/health")


def create_app() -> FastAPI:
    config = get_config()
    # The web process mints sessions and seeds the admin account, so it must have
    # those values. The training worker shares this file but is never given them.
    config.require_web_secrets()

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await seed()
        yield
        from shared import db

        await db.dispose()

    app = FastAPI(title="Competitive AI Snake", debug=config.debug, lifespan=lifespan)

    _STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    app.include_router(auth.router)
    app.include_router(models.router)
    app.include_router(states.router)
    app.include_router(states.public_router)
    app.include_router(weights.router)
    app.include_router(series.router)
    app.include_router(reward_programs.router)
    app.include_router(training.router)
    app.include_router(matches.router)
    app.include_router(admin.router)
    app.include_router(public.router)
    app.include_router(public.root_router)

    from apps.spa import router as spa_router

    app.include_router(spa_router)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app
