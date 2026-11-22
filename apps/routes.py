from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.templating import Jinja2Templates

from apps import networks as network_store
from apps.config import PROJECT_ROOT, get_config

router = APIRouter()
_TEMPLATES = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))
_NO_STORE = {"Cache-Control": "no-store"}


def _render(
    request: Request,
    name: str,
    context: dict[str, Any],
    status_code: int = 200,
) -> HTMLResponse:
    return _TEMPLATES.TemplateResponse(
        request,
        name,
        context,
        status_code=status_code,
        headers=_NO_STORE,
    )


def not_found(request: Request) -> HTMLResponse:
    """Render the site's 404 page from the app's exception handler."""
    return _render(request, "404.html", {"active": ""}, status_code=404)


def _networks() -> list[dict[str, Any]]:
    return network_store.list_networks(Path(get_config().NETWORKS_DIR))


def _network(network_id: str) -> dict[str, Any] | None:
    return network_store.get_network(Path(get_config().NETWORKS_DIR), network_id)


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe, the one route every service answers."""
    return {"status": "ok"}


@router.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return _render(request, "index.html", {"count": len(_networks()), "active": "home"})


@router.get("/inference", response_class=HTMLResponse)
async def inference(request: Request) -> HTMLResponse:
    return _render(
        request,
        "inference.html",
        {"count": len(_networks()), "active": "inference"},
    )


@router.get("/comparison", response_class=HTMLResponse)
async def comparison(request: Request) -> HTMLResponse:
    return _render(
        request,
        "comparison.html",
        {"networks": _networks(), "active": "comparison"},
    )


@router.get("/info/{network_id}", response_class=HTMLResponse)
async def network_detail(request: Request, network_id: str) -> HTMLResponse:
    network = _network(network_id)
    if network is None:
        raise HTTPException(status_code=404, detail="network not found")
    return _render(
        request,
        "network.html",
        {"network": network, "active": "comparison"},
    )


@router.get("/api/networks")
async def api_networks() -> JSONResponse:
    """List every network currently on disk, rescanned on each request."""
    items = _networks()
    return JSONResponse(
        {"networks": items, "count": len(items)},
        headers=_NO_STORE,
    )


@router.get("/api/networks/{network_id}")
async def api_network(network_id: str) -> JSONResponse:
    network = _network(network_id)
    if network is None:
        raise HTTPException(status_code=404, detail="network not found")
    return JSONResponse(network, headers=_NO_STORE)


@router.get("/api/networks/{network_id}/model")
async def api_network_model(network_id: str, request: Request) -> Response:
    path = network_store.model_file(Path(get_config().NETWORKS_DIR), network_id)
    if path is None:
        raise HTTPException(status_code=404, detail="model not found")
    tag = network_store.etag(path)
    headers = {
        "Cache-Control": "no-cache",
        "ETag": tag,
        "Content-Disposition": f'inline; filename="{network_id}.onnx"',
    }
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304, headers=headers)
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers=headers,
    )
