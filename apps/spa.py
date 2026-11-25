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


def _styles_for(entry_key: str, manifest: dict) -> list[str]:
    """Every stylesheet a page needs, following the entry's imports.

    Vite does not always attach shared CSS to the entry itself: when two entries import the
    same stylesheet it lands on a shared chunk, and the entry only lists that chunk under
    `imports`. Reading `entry["css"]` alone therefore yields nothing and the page renders
    unstyled - the app looked like plain text because its entire stylesheet was in a chunk
    it imported but never linked. The walk is transitive for the same reason.
    """
    collected: list[str] = []
    seen: set[str] = set()

    def visit(key: str, depth: int = 0) -> None:
        if key in seen or depth > 8:
            return
        seen.add(key)
        record = manifest.get(key)
        if not isinstance(record, dict):
            return
        for sheet in record.get("css") or []:
            if sheet not in collected:
                collected.append(sheet)
        for child in record.get("imports") or []:
            visit(child, depth + 1)

    visit(entry_key)
    return collected


def _assets(entry_name: str = "index.html") -> tuple[str, str]:
    """The entry module and its CSS. Imports are loaded by the browser as ES modules."""
    manifest = _manifest()
    entry_key = entry_name
    if not isinstance(manifest.get(entry_key), dict):
        # Fall back to whatever the build marked as an entry, so a renamed file does not
        # take the page down.
        entry_key = next(
            (key for key, value in manifest.items() if value.get("isEntry")), ""
        )
    if not entry_key:
        raise HTTPException(status_code=503, detail="The client bundle is not built")

    entry = manifest[entry_key]
    styles = "\n".join(
        f'<link rel="stylesheet" href="/static/app/{css}">'
        for css in _styles_for(entry_key, manifest)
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
