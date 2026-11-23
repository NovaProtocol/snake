from __future__ import annotations

import asyncio

from sqlalchemy import select

from shared.db import session_factory
from shared.graph import simple_hidden
from shared.models import (
    GlobalSetting,
    Model,
    ModelGraph,
    ModelVersion,
    TrainingJob,
    User,
)
from shared.auth import hash_password
from trainer.worker import compile_training_version, run_job


async def _prepare(episodes: int = 2) -> tuple[int, int]:
    import uuid

    async with session_factory()() as db:
        suffix = uuid.uuid4().hex[:8]
        user = User(username=f"worker-{suffix}", password_hash=hash_password("x" * 8))
        db.add(user)
        await db.flush()

        model = Model(owner_id=user.id, name="Worker", slug=f"worker-{suffix}")
        db.add(model)
        await db.flush()

        definition = simple_hidden(12, 12)
        db.add(
            ModelGraph(
                model_id=model.id,
                definition=definition,
                graph_hash="abc",
                board_w=12,
                board_h=12,
            )
        )
        db.add(
            ModelVersion(
                model_id=model.id,
                kind="training",
                version=1,
                graph_hash="abc",
                board_w=12,
                board_h=12,
                status="pending",
            )
        )
        job = TrainingJob(
            model_id=model.id,
            owner_id=user.id,
            mode="solo",
            episodes=episodes,
            status="queued",
        )
        db.add(job)
        await db.commit()

        board = await db.get(GlobalSetting, "board")
        if board:
            board.value = {"width": 12, "height": 12}
            await db.commit()

        return job.id, model.id


def test_compile_writes_a_runnable_onnx(data_dir):
    async def _run():
        async with session_factory()() as db:
            model = Model(owner_id=1, name="C", slug="compile-test-" + __import__("uuid").uuid4().hex[:8])
            db.add(model)
            await db.flush()
            definition = simple_hidden(10, 10)
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=definition,
                    graph_hash="h",
                    board_w=10,
                    board_h=10,
                )
            )
            await db.commit()

            version = await compile_training_version(db, model)
            assert version.status == "ready"
            assert version.onnx_path

            import onnxruntime as ort

            session = ort.InferenceSession(version.onnx_path)
            assert [item.name for item in session.get_inputs()] == [
                "self",
                "enemy",
                "food",
                "extras",
            ]

    asyncio.run(_run())


def test_run_job_trains_and_finishes(data_dir):
    job_id, model_id = asyncio.run(_prepare(episodes=2))
    asyncio.run(run_job(job_id))

    async def _check():
        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            assert job.status == "finished"
            assert job.episodes_done == 2
            assert job.metrics["history"]

            version = (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.kind == "training",
                    )
                )
            ).scalar_one()
            assert version.status == "ready"
            assert version.onnx_path

    asyncio.run(_check())


def test_stop_is_honoured_between_episodes(data_dir):
    async def _run():
        job_id, _ = await _prepare(episodes=500)
        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            job.status = "stopping"
            await db.commit()

        await run_job(job_id)

        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            assert job.status == "stopped"
            assert job.episodes_done < 500

    asyncio.run(_run())


def test_training_totals_accumulate_across_runs(data_dir):
    """Runs must add up: episodes, runs and seconds persist on the training version."""
    import asyncio

    from sqlalchemy import select

    from shared.db import session_factory
    from shared.models import Model, ModelGraph, ModelVersion, TrainingJob, User, utcnow
    from shared.graph import simple_hidden
    from trainer.worker import run_job

    async def _prepare() -> int:
        import uuid

        async with session_factory()() as db:
            suffix = uuid.uuid4().hex[:8]
            user = await db.get(User, 1)
            model = Model(owner_id=user.id, name="Cum", slug=f"cum-{suffix}")
            db.add(model)
            await db.flush()
            definition = simple_hidden(10, 10)
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=definition,
                    graph_hash="h",
                    board_w=10,
                    board_h=10,
                )
            )
            db.add(
                ModelVersion(
                    model_id=model.id,
                    kind="training",
                    version=1,
                    graph_hash="h",
                    board_w=10,
                    board_h=10,
                    status="pending",
                )
            )
            await db.commit()
            return model.id

    async def _queue(model_id: int, episodes: int) -> int:
        async with session_factory()() as db:
            job = TrainingJob(
                model_id=model_id, owner_id=1, mode="solo", episodes=episodes, status="queued"
            )
            db.add(job)
            await db.commit()
            await db.refresh(job)
            return job.id

    async def _metrics(model_id: int) -> dict:
        async with session_factory()() as db:
            row = (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.kind == "training",
                    )
                )
            ).scalar_one()
            return dict(row.metrics or {})

    model_id = asyncio.run(_prepare())

    asyncio.run(run_job(asyncio.run(_queue(model_id, 2))))
    first = asyncio.run(_metrics(model_id))
    assert first["total_episodes"] == 2
    assert first["total_runs"] == 1

    asyncio.run(run_job(asyncio.run(_queue(model_id, 3))))
    second = asyncio.run(_metrics(model_id))
    assert second["total_episodes"] == 5
    assert second["total_runs"] == 2
    # Episodes only: wall-clock is deliberately not tracked, so two machines that ran the
    # same episodes are equal.
    assert "total_seconds" not in second
    assert "elapsed_s" not in second

    lifetime = [item["lifetime_episode"] for item in second["history"]]
    assert lifetime == [1, 2, 3, 4, 5]


def test_training_board_matches_the_compiled_artifact(data_dir):
    """The version row and the ONNX must agree, or inference feeds the wrong shape."""
    import asyncio

    import onnxruntime as ort
    from sqlalchemy import select

    from shared.db import session_factory
    from shared.graph import simple_hidden
    from shared.models import GlobalSetting, Model, ModelGraph, ModelVersion, TrainingJob, User
    from trainer.worker import run_job

    async def _prepare() -> tuple[int, int]:
        import uuid

        async with session_factory()() as db:
            suffix = uuid.uuid4().hex[:8]
            user = await db.get(User, 1)
            model = Model(owner_id=user.id, name="Shape", slug=f"shape-{suffix}")
            db.add(model)
            await db.flush()
            definition = simple_hidden(20, 20)
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=definition,
                    graph_hash="h20",
                    board_w=20,
                    board_h=20,
                )
            )
            db.add(
                ModelVersion(
                    model_id=model.id,
                    kind="training",
                    version=1,
                    graph_hash="h20",
                    board_w=20,
                    board_h=20,
                    status="pending",
                )
            )
            # The arena is deliberately a different size from the model's board.
            board = await db.get(GlobalSetting, "board")
            board.value = {"width": 10, "height": 10}
            job = TrainingJob(
                model_id=model.id, owner_id=1, mode="solo", episodes=1, status="queued"
            )
            db.add(job)
            await db.commit()
            await db.refresh(job)
            return job.id, model.id

    async def _version(model_id: int) -> ModelVersion:
        async with session_factory()() as db:
            return (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.kind == "training",
                    )
                )
            ).scalar_one()

    async def _restore_board() -> None:
        async with session_factory()() as db:
            board = await db.get(GlobalSetting, "board")
            board.value = {"width": 20, "height": 20}
            await db.commit()

    job_id, model_id = asyncio.run(_prepare())
    try:
        asyncio.run(run_job(job_id))
        version = asyncio.run(_version(model_id))
    finally:
        asyncio.run(_restore_board())

    assert (version.board_w, version.board_h) == (20, 20)
    session = ort.InferenceSession(version.onnx_path)
    shape = session.get_inputs()[0].shape
    assert shape[1:] == [20, 20], f"artifact is {shape}, version says 20x20"


def test_compile_request_is_picked_up_without_a_training_job(data_dir):
    """Pressing Compile must do something without starting a run."""
    import asyncio

    from sqlalchemy import select

    from shared.db import session_factory
    from shared.graph import simple_hidden
    from shared.models import Model, ModelGraph, ModelVersion, User
    from trainer.worker import claim_compile

    async def _prepare() -> int:
        import uuid

        async with session_factory()() as db:
            suffix = uuid.uuid4().hex[:8]
            user = await db.get(User, 1)
            model = Model(owner_id=user.id, name="Comp", slug=f"comp-{suffix}")
            db.add(model)
            await db.flush()
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=simple_hidden(10, 10),
                    graph_hash="hc",
                    board_w=10,
                    board_h=10,
                )
            )
            db.add(
                ModelVersion(
                    model_id=model.id,
                    kind="training",
                    version=1,
                    graph_hash="hc",
                    board_w=10,
                    board_h=10,
                    status="pending",
                )
            )
            await db.commit()
            return model.id

    async def _status(model_id: int) -> str:
        async with session_factory()() as db:
            row = (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.kind == "training",
                    )
                )
            ).scalar_one()
            return row.status

    model_id = asyncio.run(_prepare())
    # Other tests may leave pending rows; drain until this model is serviced.
    for _ in range(20):
        asyncio.run(claim_compile(asyncio.Event()))
        if asyncio.run(_status(model_id)) != "pending":
            break
    assert asyncio.run(_status(model_id)) == "ready"


def test_recompile_required_is_not_picked_up_automatically(data_dir):
    """A stale model must wait for the owner, not be silently rebuilt."""
    import asyncio

    from sqlalchemy import select

    from shared.db import session_factory
    from shared.models import Model, ModelVersion, User
    from trainer.worker import claim_compile

    async def _prepare() -> int:
        import uuid

        async with session_factory()() as db:
            suffix = uuid.uuid4().hex[:8]
            user = await db.get(User, 1)
            model = Model(owner_id=user.id, name="Stale", slug=f"stale-{suffix}")
            db.add(model)
            await db.flush()
            db.add(
                ModelVersion(
                    model_id=model.id,
                    kind="training",
                    version=1,
                    status="recompile_required",
                )
            )
            await db.commit()
            return model.id

    async def _status(model_id: int) -> str:
        async with session_factory()() as db:
            row = (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.kind == "training",
                    )
                )
            ).scalar_one()
            return row.status

    model_id = asyncio.run(_prepare())
    for _ in range(5):
        asyncio.run(claim_compile(asyncio.Event()))
    assert asyncio.run(_status(model_id)) == "recompile_required"


def test_stopping_early_publishes_what_was_trained(data_dir):
    """Stop must end the run and leave the work promotable, not stranded."""
    import asyncio

    from sqlalchemy import select

    from shared.db import session_factory
    from shared.graph import simple_hidden
    from shared.models import GlobalSetting, Model, ModelGraph, ModelVersion, TrainingJob, User
    from trainer.worker import run_job

    async def _prepare() -> tuple[int, int]:
        import uuid

        async with session_factory()() as db:
            suffix = uuid.uuid4().hex[:8]
            user = await db.get(User, 1)
            model = Model(owner_id=user.id, name="Stop", slug=f"stop-{suffix}")
            db.add(model)
            await db.flush()
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=simple_hidden(10, 10),
                    graph_hash="hs",
                    board_w=10,
                    board_h=10,
                )
            )
            db.add(
                ModelVersion(
                    model_id=model.id,
                    kind="training",
                    version=1,
                    graph_hash="hs",
                    board_w=10,
                    board_h=10,
                    status="pending",
                )
            )
            board = await db.get(GlobalSetting, "board")
            board.value = {"width": 10, "height": 10}
            job = TrainingJob(
                model_id=model.id, owner_id=1, mode="solo", episodes=400, status="queued"
            )
            db.add(job)
            await db.commit()
            await db.refresh(job)
            return job.id, model.id

    job_id, model_id = asyncio.run(_prepare())

    async def _run() -> tuple[int, str]:
        async def stopper():
            await asyncio.sleep(2.5)
            async with session_factory()() as db:
                row = await db.get(TrainingJob, job_id)
                row.status = "stopping"
                await db.commit()

        task = asyncio.create_task(stopper())
        await run_job(job_id)
        await task

        async with session_factory()() as db:
            job = await db.get(TrainingJob, job_id)
            version = (
                await db.execute(
                    select(ModelVersion).where(
                        ModelVersion.model_id == model_id,
                        ModelVersion.kind == "training",
                    )
                )
            ).scalar_one()
            return job.episodes_done, version.status, dict(version.metrics or {}), bool(
                version.onnx_path
            ), job.status

    episodes, status, metrics, artifact, job_status = asyncio.run(_run())

    assert job_status == "stopped"
    assert episodes < 400, "the stop request did not end the run"
    assert episodes > 0
    assert status == "ready", "a stopped run left nothing promotable"
    assert artifact
    assert metrics.get("stopped_early") is True


def test_every_tick_is_emitted_for_the_live_view(data_dir):
    """The canvas needs a frame per move, not one per episode."""
    import asyncio

    from shared.db import session_factory
    from shared.graph import simple_hidden
    from shared.models import GlobalSetting, Model, ModelGraph, ModelVersion, TrainingJob, User
    from trainer.worker import FrameEmitter, run_job

    collected: list[dict] = []

    def _capture(self) -> None:
        collected.extend(self.pending)
        self.pending = []

    FrameEmitter.flush = _capture

    async def _prepare() -> int:
        import uuid

        async with session_factory()() as db:
            suffix = uuid.uuid4().hex[:8]
            user = await db.get(User, 1)
            model = Model(owner_id=user.id, name="Live", slug=f"live-{suffix}")
            db.add(model)
            await db.flush()
            db.add(
                ModelGraph(
                    model_id=model.id,
                    definition=simple_hidden(10, 10),
                    graph_hash="hl",
                    board_w=10,
                    board_h=10,
                )
            )
            db.add(
                ModelVersion(
                    model_id=model.id,
                    kind="training",
                    version=1,
                    graph_hash="hl",
                    board_w=10,
                    board_h=10,
                    status="pending",
                )
            )
            board = await db.get(GlobalSetting, "board")
            board.value = {"width": 10, "height": 10}
            job = TrainingJob(
                model_id=model.id, owner_id=1, mode="solo", episodes=1, status="queued"
            )
            db.add(job)
            await db.commit()
            await db.refresh(job)
            return job.id

    job_id = asyncio.run(_prepare())
    asyncio.run(run_job(job_id))

    assert collected, "no frames reached the live view"
    ticks = [frame["tick"] for frame in collected]
    # One frame per resolved tick, in order, no gaps.
    assert ticks == list(range(1, len(ticks) + 1)), "frames are missing or out of order"
    assert all(set(frame) >= {"tick", "food", "snakes", "done"} for frame in collected)
    assert collected[0]["snakes"], "a frame carried no snakes"


def test_trainer_can_post_frames_without_a_session(client):
    """The trainer is a service, not a user.

    `/jobs/{id}/{action}` is registered as a catch-all, so `/jobs/1/frames` used to be
    matched by it and demanded a browser cookie. The trainer has none, so every batch was
    rejected with 401 and the live view stayed empty.
    """
    response = client.post(
        "/api/training/jobs/999999/frames",
        json={"frames": [{"tick": 1, "food": None, "done": False, "snakes": []}]},
    )
    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True


def test_action_route_does_not_capture_frames(client):
    """A real action still requires a session, proving the routes are distinct."""
    assert client.post("/api/training/jobs/1/pause").status_code == 401
    assert client.post("/api/training/jobs/1/frames", json={"frames": []}).status_code == 200
