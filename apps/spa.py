"""Serve the built React app.

Vite writes a manifest into `static/app/.vite/manifest.json`; this module resolves the
entry script, its imported chunks, and its stylesheet from it, so the shell carries
hashed filenames and no client-side route ever 404s. Rebuilt assets are picked up on
the next request.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from apps.config import PROJECT_ROOT

router = APIRouter()

APP_DIR = PROJECT_ROOT / "static" / "app"
MANIFEST = APP_DIR / ".vite" / "manifest.json"

_SHELL = """<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description}">
<link rel="stylesheet" href="https://cdn.projectnova.download/brutalism/dark/theme.css?v=6">
{styles}
</head>
<body>
<div id="root"></div>
<script type="module" src="{entry}"></script>
</body>
</html>
"""


_PAGES = {
    "landing.html": (
        "Snake — a neural network learns to play",
        "A snake game with a neural network for a player. Build the network, write the "
        "reward, and watch it learn in your browser.",
    ),
    "index.html": (
        "Competitive AI Snake",
        "Build a neural network, train it, and race it.",
    ),
}


def _manifest() -> dict:
    if not MANIFEST.is_file():
        return {}
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _assets(entry_name: str = "index.html") -> tuple[str, str]:
    """The entry module and its CSS. Imports are loaded by the browser as ES modules."""
    manifest = _manifest()
    entry = manifest.get(entry_name)
    if entry is None or not entry.get("isEntry"):
        # Fall back to whatever the build marked as an entry, so a renamed file does not
        # take the page down.
        entry = None
        for value in manifest.values():
            if value.get("isEntry"):
                entry = value
                break
    entry_key = entry_name if entry is not None else None
    if entry_key is None:
        raise HTTPException(status_code=503, detail="The client bundle is not built")

    # Both entries import the same stylesheet, and Vite assigns a shared stylesheet to
    # whichever entry it processes first. Falling back to every entry's CSS means the
    # landing page still gets the theme when its own entry lists none.
    sheets = list(entry.get("css", []))
    if not sheets:
        for other in manifest.values():
            sheets.extend(other.get("css", []))
    styles = "\n".join(
        f'<link rel="stylesheet" href="/static/app/{css}">' for css in dict.fromkeys(sheets)
    )
    return f"/static/app/{entry['file']}", styles


@router.get("/app", response_class=HTMLResponse)
@router.get("/app/{path:path}", response_class=HTMLResponse)
async def spa(path: str = "") -> HTMLResponse:
    """One shell for every client route; the SPA owns routing under /app."""
    entry, styles = _assets("index.html")
    title, description = _PAGES["index.html"]
    return HTMLResponse(
        _SHELL.format(entry=entry, styles=styles, title=title, description=description)
    )


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root() -> HTMLResponse:
    """The front page.

    Its own entry, not the app shell: it carries no router and no editor, so the page that
    shows the best model playing does not download the graph builder to do it.
    """
    entry, styles = _assets("landing.html")
    title, description = _PAGES["landing.html"]
    return HTMLResponse(
        _SHELL.format(entry=entry, styles=styles, title=title, description=description)
    )
