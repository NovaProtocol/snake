"""End-to-end integration check across every product flow.

Runs the app and the worker in-process against a scratch SQLite database and exercises:
account, model creation, graph edit/validate, compile, solo training, training
continuation, promotion, public serving, versus training, server matches, tournaments,
and admin settings.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCRATCH = Path("/tmp/snake-e2e")
shutil.rmtree(SCRATCH, ignore_errors=True)
SCRATCH.mkdir(parents=True)

os.environ.update(
    {
        "SECRET_KEY": "e2e-secret-key-that-is-at-least-32-characters",
        "MYSQL_PASS": "unused",
        "ADMIN_USER": "admin",
        "ADMIN_PASS": "password",
        "DATA_DIR": str(SCRATCH / "data"),
        "DATABASE_URL": f"sqlite+aiosqlite:///{SCRATCH}/e2e.db",
        "DEPLOYMENT_TYPE": "debug",
        "COOKIE_SECURE": "false",
    }
)

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import select  # noqa: E402

from apps import create_app  # noqa: E402
from shared.db import session_factory  # noqa: E402
from shared.models import (  # noqa: E402
    GlobalSetting,
    Model,
    ModelVersion,
    TrainingJob,
)
from trainer.worker import compile_training_version, run_job  # noqa: E402

PASS: list[str] = []
FAIL: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        PASS.append(label)
        print(f"  ok   {label}")
    else:
        FAIL.append(f"{label} {detail}")
        print(f"  FAIL {label} {detail}")


def run(coro):
    return asyncio.run(coro)


def board(width: int = 12, height: int = 12) -> None:
    async def _set():
        async with session_factory()() as db:
            row = await db.get(GlobalSetting, "board")
            row.value = {"width": width, "height": height}
            await db.commit()

    run(_set())


def queue_job(model_id: int, episodes: int, mode: str = "solo", opponent: str | None = None) -> int:
    async def _q():
        async with session_factory()() as db:
            job = TrainingJob(
                model_id=model_id,
                owner_id=1,
                mode=mode,
                episodes=episodes,
                status="queued",
                opponent_kind=opponent,
            )
            db.add(job)
            await db.commit()
            await db.refresh(job)
            return job.id

    return run(_q())


def version(model_id: int, kind: str):
    async def _v():
        async with session_factory()() as db:
            return (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id, ModelVersion.kind == kind
                    )
                )
            ).scalar_one_or_none()

    return run(_v())


def compile_model(model_id: int) -> None:
    async def _c():
        async with session_factory()() as db:
            await compile_training_version(db, await db.get(Model, model_id))

    run(_c())


def wait_match(client, match_id: int, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    detail = {}
    while time.time() < deadline:
        detail = client.get(f"/api/matches/{match_id}").json()
        if detail.get("status") in ("finished", "failed"):
            return detail
        time.sleep(0.2)
    return detail


def main() -> None:
    app = create_app()
    with TestClient(app) as client:
        print("\n=== account and seeding ===")
        login = client.post(
            "/api/auth/login", json={"username": "admin", "password": "password"}
        )
        check("admin login", login.status_code == 200, login.text[:80])
        check("admin role", login.json().get("role") == "admin")

        unauthed = TestClient(app)
        check("unauthenticated model list refused", unauthed.get("/api/models").status_code == 401)

        registered = client.post(
            "/api/auth/register", json={"username": "player", "password": "playerpass"}
        )
        check("register works", registered.status_code == 201, registered.text[:80])
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "admin", "password": "password"})

        board()

        print("\n=== new model ===")
        created = client.post(
            "/api/models", json={"name": "E2E Net", "preset": "two_branch"}
        )
        check("create model", created.status_code == 201, created.text[:120])
        model_id = created.json()["id"]
        check("new model starts with a training version", created.json()["training"] is not None)
        check("new model has no live version", created.json()["live"] is None)

        graph = client.get(f"/api/models/{model_id}/graph").json()["definition"]
        check("graph persisted with the preset", len(graph["nodes"]) > 5)

        print("\n=== graph editing and validation ===")
        weird = json.loads(json.dumps(graph))
        weird["nodes"].append({"id": "board_relu", "kind": "relu", "config": {}})
        weird["edges"].append({"from": "self", "to": "board_relu"})
        weird["edges"].append({"from": "board_relu", "to": "stack", "slot": 3})
        validated = client.post(
            f"/api/models/{model_id}/graph/validate", json={"definition": weird}
        )
        check(
            "activation wired straight onto the board is accepted",
            validated.status_code == 200 and validated.json()["ok"],
            validated.text[:120],
        )

        bad = json.loads(json.dumps(graph))
        # Feed the board grid straight into a final Dense, replacing the real head.
        bad["nodes"].append({"id": "sneaky_dense", "kind": "linear", "config": {"units": 4}})
        bad["edges"] = [e for e in bad["edges"] if not (e["from"] == "head" and e["to"] == "scores")]
        bad["edges"].append({"from": "self", "to": "sneaky_dense"})
        bad["edges"].append({"from": "sneaky_dense", "to": "scores"})
        rejected = client.post(
            f"/api/models/{model_id}/graph/validate", json={"definition": bad}
        ).json()
        check("a Dense on a grid is rejected", rejected["ok"] is False)
        check(
            "the rejection names the node",
            (rejected.get("error") or {}).get("node_id") == "sneaky_dense",
            str(rejected.get("error")),
        )

        print("\n=== compile and train ===")
        queued = client.post(f"/api/models/{model_id}/compile")
        check("compile queued", queued.status_code == 200, queued.text[:100])

        job1 = queue_job(model_id, 2)
        run(run_job(job1))
        trained = version(model_id, "training")
        check("training run finished ready", trained.status == "ready", trained.status)
        check("training wrote an artifact", bool(trained.onnx_path and Path(trained.onnx_path).is_file()))
        check("training wrote a weight state", bool(trained.state_path and Path(trained.state_path).is_file()))
        check("episodes recorded", trained.metrics.get("history") is not None)

        first_state = trained.state_path
        weights_after_first = trained.metrics.get("weights", {})
        check(
            "a run records what it restored",
            "restored" in weights_after_first,
            str(weights_after_first),
        )

        job2 = queue_job(model_id, 2)
        run(run_job(job2))
        trained2 = version(model_id, "training")
        restored = (trained2.metrics or {}).get("weights", {}).get("restored", 0)
        check("a later run continues from saved weights", restored > 0, str(restored))

        print("\n=== exported artifact ===")
        session = ort.InferenceSession(trained2.onnx_path)
        inputs = sorted(item.name for item in session.get_inputs())
        check("onnx exposes the contract inputs", inputs == ["enemy", "extras", "food", "self"], str(inputs))
        out = session.run(
            None,
            {
                "self": np.zeros((1, 12, 12), np.float32),
                "enemy": np.zeros((1, 12, 12), np.float32),
                "food": np.zeros((1, 12, 12), np.float32),
                "extras": np.zeros((10,), np.float32),
            },
        )[0]
        check("onnx runs and returns four scores", out.shape == (4,), str(out.shape))

        torch_weights = __import__("torch").load(first_state, weights_only=False)["state_dict"]
        biased = any(float(v.abs().sum()) > 0 for v in torch_weights.values())
        check("weights are populated, not all zero", biased)

        print("\n=== promotion and public serving ===")
        promoted = client.post(f"/api/models/{model_id}/promote")
        check("promote succeeds", promoted.status_code == 200, promoted.text[:100])
        live = version(model_id, "live")
        check("live version is ready", live.status == "ready", live.status)
        check("live version carries weights", bool(live.state_path and Path(live.state_path).is_file()))

        listing = client.get("/api/public/models").json()["data"]
        entry = next((item for item in listing if item["id"] == model_id), None)
        check("model appears in the public listing", entry is not None)
        if entry:
            served = client.get(entry["model_url"])
            check("public model bytes are served", served.status_code == 200 and len(served.content) > 1000)
            spec = client.get("/api/public/spec").json()
            check("public spec reports the board", spec["board"] == {"width": 12, "height": 12}, str(spec["board"]))

        print("\n=== versus training ===")
        job3 = queue_job(model_id, 1, mode="versus", opponent="self_live")
        run(run_job(job3))
        versus_job = None
        for row in client.get("/api/training/jobs").json()["data"]:
            if row["id"] == job3:
                versus_job = row
        check("versus run reached a terminal state", versus_job["status"] in ("finished", "failed", "stopped"), str(versus_job))
        check("versus run completed", versus_job["status"] == "finished", str(versus_job.get("error")))

        print("\n=== server matches ===")
        match = client.post(
            "/api/matches", json={"model_a_id": model_id, "model_b_id": model_id, "seed": 33}
        )
        check("match accepted", match.status_code == 201, match.text[:100])
        detail = wait_match(client, match.json()["id"])
        check("match finished", detail.get("status") == "finished", str(detail.get("error"))[:120])
        check("match has two rounds", len(detail.get("rounds", [])) == 2, str(len(detail.get("rounds", []))))
        if detail.get("rounds"):
            check("round 1 gives A slot 0", detail["rounds"][0]["first_is_a"] is True)
            check("round 2 swaps slots", detail["rounds"][1]["first_is_a"] is False)
        check("aggregate present", bool(detail.get("aggregate")))

        print("\n=== tournament ===")
        second = client.post("/api/models", json={"name": "E2E Rival", "preset": "simple_hidden"})
        rival_id = second.json()["id"]
        compile_model(rival_id)
        client.post(f"/api/models/{rival_id}/promote")

        tournament = client.post(
            "/api/tournaments",
            json={"name": "E2E Cup", "model_ids": [model_id, rival_id], "seed": 5},
        )
        check("tournament accepted", tournament.status_code == 201, tournament.text[:100])
        check("tournament created one pairing", tournament.json().get("pairs") == 1)

        deadline = time.time() + 180
        cup = {}
        while time.time() < deadline:
            cup = client.get(f"/api/tournaments/{tournament.json()['id']}").json()
            if cup.get("status") == "finished":
                break
            time.sleep(0.3)
        check("tournament finished", cup.get("status") == "finished", str(cup.get("status")))
        check("tournament has standings", bool(cup.get("standings")), str(cup.get("standings")))

        print("\n=== admin ===")
        settings = client.get("/api/admin/settings").json()
        check("admin reads settings", settings["board"] == {"width": 12, "height": 12}, str(settings["board"]))
        changed = client.patch("/api/admin/settings", json={"board_width": 14, "board_height": 14})
        check("admin changes the board", changed.status_code == 200)
        check("board change invalidates models", changed.json()["invalidated"] >= 1, changed.text[:120])
        client.patch("/api/admin/settings", json={"board_width": 12, "board_height": 12})
        users = client.get("/api/admin/users").json()["data"]
        check("admin lists accounts", any(u["username"] == "admin" for u in users))
        status = client.get("/api/admin/status").json()
        check("admin status reports counts", status["models"] >= 2, str(status["models"]))

        print("\n=== client shell ===")
        shell = client.get("/app")
        check("spa shell served", shell.status_code == 200 and 'id="root"' in shell.text)
        check("deep client route served", client.get("/app/models/1/train").status_code == 200)
        check("health ok", client.get("/health").json() == {"status": "ok"})

    print("\n" + "=" * 60)
    print(f"PASSED {len(PASS)}   FAILED {len(FAIL)}")
    for item in FAIL:
        print("  FAILED:", item)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
