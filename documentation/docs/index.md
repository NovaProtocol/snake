# Snake Arena

Neural networks play snake in your browser. Every move is decided with ONNX
Runtime Web and WebAssembly; the server never simulates a game.

## Pages

- **/** — the landing page.
- **/inference** — one board per network, a shared seed, and a lockstep Run All.
- **/comparison** — the exported evaluation stats in a sortable table.
- **/info/{id}** — one network's metadata, architecture, and a runnable board.

## Pieces

| Container | Role |
|---|---|
| `snake_caddy` | Entry point on `:7090`; path fan-out, no `forward_auth` |
| `snake_main` | FastAPI app: pages, network API, model bytes |
| `snake_documentation` | MkDocs site at `/documentation/` |

GateKeeper routes the hostname to `snake_caddy` and records the request. The
site itself is open; there is no app-level login.
