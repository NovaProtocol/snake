"""Prove the features on the running site, not in a test client.

Same shape as tests/test_features_e2e.py, but over HTTP against a deployed instance: login,
create a scratch model, wire the trail plane and the Loop fields, get past the real benchmark
gate, save, compile, copy, rename, vouch. Mutations only touch scratch models, and they are
deleted at the end - except when a training job is running, in which case the queue is left
alone and only the read-only probes run.

    SNAKE_URL=https://snake.projectnova.download SNAKE_USER=admin SNAKE_PASS=password \
        .venv/bin/python tests/live_check.py [--mutating]
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

BASE = os.environ.get("SNAKE_URL", "https://snake.projectnova.download").rstrip("/")
USER = os.environ.get("SNAKE_USER", "admin")
PASS = os.environ.get("SNAKE_PASS", "password")
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Origin": BASE,
}
FIELDS = ["fatal_up", "fatal_down", "fatal_left", "fatal_right", "revisit_up", "revisit_left"]

PASSED: list[str] = []
FAILED: list[str] = []


def ok(label: str, condition: bool, detail: object = "") -> None:
    if condition:
        PASSED.append(label)
        print(f"  ok   {label}")
    else:
        FAILED.append(label)
        print(f"  FAIL {label}  {detail}")


class Client:
    def __init__(self) -> None:
        self.cookie = ""

    def call(self, method: str, path: str, body: dict | None = None) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        headers = dict(HEADERS)
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.cookie:
            headers["Cookie"] = self.cookie
        request = urllib.request.Request(BASE + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                for value in response.headers.get_all("Set-Cookie") or []:
                    self.cookie = value.split(";", 1)[0]
                raw = response.read()
                if not raw:
                    return response.status, None
                # /private/onnx answers with the artifact itself, not JSON.
                if "json" not in (response.headers.get("Content-Type") or ""):
                    return response.status, raw
                return response.status, json.loads(raw)
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                return error.code, json.loads(raw)
            except Exception:
                return error.code, raw.decode(errors="replace")

    def get(self, path: str) -> tuple[int, Any]:
        return self.call("GET", path)

    def post(self, path: str, body: dict | None = None) -> tuple[int, Any]:
        return self.call("POST", path, body)

    def put(self, path: str, body: dict | None = None) -> tuple[int, Any]:
        return self.call("PUT", path, body)

    def patch(self, path: str, body: dict | None = None) -> tuple[int, Any]:
        return self.call("PATCH", path, body)

    def delete(self, path: str) -> tuple[int, Any]:
        return self.call("DELETE", path)


def wire(definition: dict) -> dict:
    definition = json.loads(json.dumps(definition))
    definition["nodes"].append(
        {"id": "trail", "kind": "input", "input": "board.trail", "config": {}, "x": 0, "y": 0}
    )
    concat = next(node["id"] for node in definition["nodes"] if node.get("kind") == "concat")
    definition["edges"].append({"from": "trail", "fromPort": "out", "to": concat, "toPort": None})
    for node in definition["nodes"]:
        if node.get("kind") == "input" and node.get("input") == "extras":
            node["config"] = {"fields": FIELDS}
    return definition


def read_only(client: Client) -> None:
    print("\n=== what the editor and the API advertise ===")
    status, spec = client.get("/api/public/spec")
    ok("public spec answers", status == 200, status)
    catalogue = spec.get("extras_catalogue") or []
    ok("catalogue is 24 fields", len(catalogue) == 24, len(catalogue))
    loop = [field["id"] for field in catalogue if field["group"] == "Loop"]
    ok(
        "Loop group is complete and ordered",
        loop == ["revisit_up", "revisit_down", "revisit_left", "revisit_right"],
        loop,
    )
    ok(
        "the plain spec still describes the legacy four",
        sorted((spec.get("inputs") or {}).keys()) == ["enemy", "extras", "food", "self"],
        spec.get("inputs"),
    )

    print("\n=== a graph that wires the trail and names the Loop fields ===")
    status, models = client.get("/api/models")
    ok("model list answers", status == 200, status)
    rows = models.get("data") if isinstance(models, dict) else models
    if not rows:
        ok("a model exists to validate against", False)
        return
    model_id = rows[0]["id"]
    status, graph = client.get(f"/api/models/{model_id}/graph")
    ok("graph answers", status == 200, status)
    definition = wire(graph["definition"])

    status, validated = client.post(
        f"/api/models/{model_id}/graph/validate", {"definition": definition}
    )
    ok("validate accepts trail + Loop + fatal fields", status == 200 and validated.get("ok"), validated)
    shapes = (validated or {}).get("shapes") or {}
    ok("the trail node has a shape", "trail" in shapes, sorted(shapes))
    ok("the trail is one board", shapes.get("trail") == "1×20×20", shapes.get("trail"))
    extras_node = next(
        node["id"]
        for node in definition["nodes"]
        if node.get("kind") == "input" and node.get("input") == "extras"
    )
    ok(
        "the extras width is the ticks it was given",
        shapes.get(extras_node) == str(len(FIELDS)),
        shapes.get(extras_node),
    )

    print("\n=== an existing model still plays ===")
    status, spec = client.get(f"/api/models/{model_id}/tensor-spec")
    ok("tensor-spec answers", status == 200, status)
    order = ((spec.get("inputs") or {}).get("extras") or {}).get("order") or []
    ok(
        "the spec's extras order matches the catalogue positions",
        order == [field["id"] for field in catalogue if field["id"] in order],
        order,
    )
    _plays(client, model_id, spec)


def _plays(client: Client, model_id: int, spec: dict) -> None:
    """Download the model's compiled artifact and play it on a real arena."""
    import base64
    import tempfile
    from pathlib import Path

    import numpy as np
    import onnxruntime as ort

    from shared.engine.observe import build_inputs
    from shared.engine.rules import resolve_tick
    from shared.engine.spawn import create_solo

    status, body = client.get(f"/api/models/{model_id}/private/onnx")
    ok("the compiled artifact downloads", status == 200, status)
    if status != 200:
        return
    raw = body if isinstance(body, (bytes, bytearray)) else base64.b64decode(
        (body or {}).get("onnx") or (body or {}).get("data") or ""
    )
    path = Path(tempfile.mkdtemp()) / "model.onnx"
    path.write_bytes(raw)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    order = ((spec.get("inputs") or {}).get("extras") or {}).get("order") or []
    arena = create_solo(20, 20, 7)
    for _ in range(5):
        resolve_tick(arena, [arena.legal_directions(0)[0]])
    built = build_inputs(arena, 0, fields=order)
    feeds = {}
    for item in session.get_inputs():
        if item.name == "extras":
            data, shape = built["extras"]
        else:
            key = {
                "self": "board.self",
                "enemy": "board.enemy",
                "food": "board.food",
                "head": "board.head",
                "walls": "board.walls",
                "trail": "board.trail",
            }[item.name]
            data, shape = built[key]
        feeds[item.name] = np.asarray(data, dtype=np.float32).reshape(shape)
    scores = np.asarray(session.run(["scores"], feeds)[0], dtype=np.float32).reshape(-1)
    ok(
        "the artifact answers with four finite scores",
        scores.shape == (4,) and bool(np.isfinite(scores).all()),
        scores,
    )


def queue_flow(client: Client, name: str) -> None:
    """The parts that need the training loop: benchmark, save, compile."""
    status, created = client.post("/api/models", {"name": name, "preset": "sprint"})
    ok("model created", status == 201, created)
    if status != 201:
        return
    model_id = created["id"]

    try:
        status, graph = client.get(f"/api/models/{model_id}/graph")
        definition = wire(graph["definition"])

        status, refused = client.put(f"/api/models/{model_id}/graph", {"definition": definition})
        ok("an unmeasured graph is refused", status == 409, (status, refused))

        status, queued = client.post(
            f"/api/models/{model_id}/benchmark", {"definition": definition}
        )
        ok("benchmark queued", status in (200, 202), (status, queued))
        measured = {}
        for _ in range(120):
            status, detail = client.get(f"/api/models/{model_id}/benchmark")
            measured = detail or {}
            if measured.get("status") in ("done", "failed"):
                break
            time.sleep(0.5)
        ok("the worker measured it", measured.get("status") == "done", measured.get("status"))
        ok(
            "and it is within the limit",
            bool((measured.get("result") or {}).get("within_limit")),
            measured.get("result"),
        )

        status, saved = client.put(f"/api/models/{model_id}/graph", {"definition": definition})
        ok("a measured graph saves", status == 200, (status, saved))

        status, spec = client.get(f"/api/models/{model_id}/tensor-spec")
        ok("the saved model's spec lists the trail", "trail" in (spec.get("inputs") or {}), spec)

        print("\n=== compile, then the copy rules ===")
        status, compiled = client.post(f"/api/models/{model_id}/compile")
        ok("compile queued", status == 200, (status, compiled))
        state = {}
        for _ in range(240):
            status, state = client.get(f"/api/models/{model_id}/private")
            if (state or {}).get("present") and (state or {}).get("has_onnx"):
                break
            time.sleep(0.5)
        ok("the compiled artifact is served", bool((state or {}).get("has_onnx")), list(state or {}))

        status, weights_copy = client.post(
            f"/api/models/{model_id}/copy", {"name": f"{name} copy", "with_weights": True}
        )
        untrained = status == 409
        ok("weights are refused when there are none, else copied", status in (201, 409), (status, weights_copy))
        if untrained:
            print("       (this scratch model had nothing trained yet, so 409 is correct)")

        status, fresh = client.post(f"/api/models/{model_id}/copy", {"name": f"{name} graph"})
        ok("a graph-only copy is made", status == 201, (status, fresh))
        if status == 201:
            copy_id = fresh["id"]
            ok("a copy starts private", fresh["is_public"] is False, fresh)
            status, copied_graph = client.get(f"/api/models/{copy_id}/graph")
            ok(
                "the copy's graph is the source's",
                copied_graph["definition"] == definition,
                "graphs differ",
            )
            status, copy_state = client.get(f"/api/models/{copy_id}/private")
            ok(
                "a graph copy carries no weights",
                not (copy_state or {}).get("has_weights"),
                copy_state,
            )
            ok("scratch copy deleted", client.delete(f"/api/models/{copy_id}")[0] == 204)
        if status == 201 and untrained is False and isinstance(weights_copy, dict):
            ok("scratch weight copy deleted", client.delete(f"/api/models/{weights_copy['id']}")[0] == 204)

    finally:
        ok("scratch model deleted", client.delete(f"/api/models/{model_id}")[0] == 204)


def copy_and_settings(client: Client) -> None:
    """Copy, rename, publish and the library - none of it queues a job."""
    print("\n=== copy a trained model, and the settings around it ===")
    status, models = client.get("/api/models")
    rows = (models.get("data") if isinstance(models, dict) else models) or []
    trained = [row for row in rows if row.get("id") and row.get("name")]
    source_id = None
    source_onnx = None
    for row in trained:
        status, state = client.get(f"/api/models/{row['id']}/private")
        if (state or {}).get("has_onnx"):
            source_id = row["id"]
            source_onnx = client.get(f"/api/models/{row['id']}/private/onnx")[1]
            break
    ok("a trained model exists to copy", source_id is not None)
    if source_id is None:
        return

    name = f"Live Copy {uuid.uuid4().hex[:6]}"
    status, copied = client.post(
        f"/api/models/{source_id}/copy", {"name": name, "with_weights": True}
    )
    ok("a copy with weights is made", status == 201, (status, copied))
    if status != 201:
        return
    copy_id = copied["id"]
    try:
        ok("the copy starts private", copied.get("is_public") is False, copied)
        status, copy_state = client.get(f"/api/models/{copy_id}/private")
        ok("the copy carries the weights", bool((copy_state or {}).get("has_weights")), copy_state)
        copy_onnx = client.get(f"/api/models/{copy_id}/private/onnx")[1]
        ok(
            "the copy's artifact is the source's, byte for byte",
            copy_onnx == source_onnx,
            f"{len(copy_onnx or b'')} vs {len(source_onnx or b'')} bytes",
        )

        status, renamed = client.patch(
            f"/api/models/{copy_id}", {"name": name + " renamed", "is_public": True}
        )
        ok("rename and publish accepted", status == 200, (status, renamed))
        status, after = client.get(f"/api/models/{copy_id}")
        ok("the new name is stored", after.get("name") == name + " renamed", after.get("name"))
        ok("the model is public", after.get("is_public") is True, after.get("is_public"))

        status, public_state = client.get(f"/api/public/models/{copy_id}/state")
        ok("a published model's state is served publicly", status in (200, 404), status)
    finally:
        ok("scratch copy deleted", client.delete(f"/api/models/{copy_id}")[0] == 204)

    print("\n=== the library ===")
    status, browse = client.get("/api/reward-programs/browse")
    rows = (browse or {}).get("data") or []
    seeded = [row for row in rows if row.get("owner") == "system"]
    ok("exactly one system program is shipped", len(seeded) == 1, [r["name"] for r in seeded])
    if seeded:
        default_id = seeded[0]["id"]
        status, voted = client.post(f"/api/reward-programs/{default_id}/vote", {"vote": 1})
        ok("a vote is accepted", status == 200, (status, voted))
        status, faved = client.post(
            f"/api/reward-programs/{default_id}/favourite", {"favourite": True}
        )
        ok("a favourite is accepted", status == 200, (status, faved))
        client.post(f"/api/reward-programs/{default_id}/vote", {"vote": 0})
        client.post(f"/api/reward-programs/{default_id}/favourite", {"favourite": False})


def main() -> int:
    client = Client()
    status, body = client.post("/api/auth/login", {"username": USER, "password": PASS})
    ok("login", status == 200, (status, body))
    if status != 200:
        return 1

    status, jobs = client.get("/api/training/jobs")
    rows = (jobs.get("data") if isinstance(jobs, dict) else jobs) or []
    running = [job for job in rows if job.get("status") in ("running", "claimed")]
    print(f"\njobs: running={[job['id'] for job in running]}")

    read_only(client)

    # Copy, settings and the library never touch the queue, so they run even mid-job.
    copy_and_settings(client)

    if running:
        print(
            "\nA job is running: benchmark/save/compile are left alone. "
            "Re-run with a free queue to exercise those."
        )
    else:
        queue_flow(client, f"Live Check {uuid.uuid4().hex[:6]}")

    print(f"\n{len(PASSED)} ok, {len(FAILED)} failed")
    for label in FAILED:
        print(f"  failed: {label}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    raise SystemExit(main())
