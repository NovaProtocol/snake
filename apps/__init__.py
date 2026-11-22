from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from apps.config import PROJECT_ROOT, get_config
from apps.routes import not_found, router

_STATIC_DIR = PROJECT_ROOT / "static"


def create_app() -> FastAPI:
    """Build the application once for granian and once per test."""
    config = get_config()

    app = FastAPI(title="Snake Arena", debug=config.debug)

    _STATIC_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    app.include_router(router)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404 and not request.url.path.startswith("/api/"):
            return not_found(request)  # type: ignore[return-value]
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app
