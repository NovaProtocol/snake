"""Serve the built React app.

Vite writes a manifest into `static/app/.vite/manifest.json`; this module resolves the
entry script, its imported chunks, and its stylesheet from it, so the shell carries
hashed filenames and no client-side route ever 404s. Rebuilt assets are picked up on
the next request.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse

from apps.config import PROJECT_ROOT

router = APIRouter()

APP_DIR = PROJECT_ROOT / "static" / "app"
MANIFEST = APP_DIR / ".vite" / "manifest.json"

_SHELL = """<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Competitive AI Snake</title>
<meta name="description" content="Build a neural network, train it, and race it.">
<link rel="stylesheet" href="https://cdn.projectnova.download/brutalism/dark/theme.css?v=6">
{styles}
</head>
<body>
<div id="root"></div>
<script type="module" src="{entry}"></script>
</body>
</html>
"""


def _manifest() -> dict:
    if not MANIFEST.is_file():
        return {}
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _assets() -> tuple[str, str]:
    """The entry module and its CSS. Imports are loaded by the browser as ES modules."""
    manifest = _manifest()
    entry_key = None
    for key, value in manifest.items():
        if value.get("isEntry"):
            entry_key = key
            break
    if entry_key is None:
        raise HTTPException(status_code=503, detail="The client bundle is not built")

    entry = manifest[entry_key]
    styles = "\n".join(
        f'<link rel="stylesheet" href="/static/app/{css}">' for css in entry.get("css", [])
    )
    return f"/static/app/{entry['file']}", styles


@router.get("/app", response_class=HTMLResponse)
@router.get("/app/{path:path}", response_class=HTMLResponse)
async def spa(path: str = "") -> HTMLResponse:
    """One shell for every client route; the SPA owns routing under /app."""
    entry, styles = _assets()
    return HTMLResponse(_SHELL.format(entry=entry, styles=styles))


@router.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/app", status_code=307)
